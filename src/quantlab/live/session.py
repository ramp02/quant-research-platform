"""One order-entry session with the exchange, over TCP.

The session only moves bytes. A reader thread decodes the exchange's replies and puts each on a
queue with two stamps taken the moment it was read: the wall clock (to line it up with market
data) and the performance counter (for latency, which the wall clock is too coarse to measure).
The trading thread sends orders and takes the replies off the queue between grid steps, so all
of the trader's state belongs to one thread and needs no locks.
"""

from __future__ import annotations

import queue
import socket
import threading
import time
from dataclasses import dataclass

from . import protocol as p


@dataclass(frozen=True)
class Disconnected:
    """Put on the queue when the connection ends: the exchange has then cancelled every open order."""

    why: str


class OrderSession:
    def __init__(self, host: str, port: int, client_id: int, timeout: float = 5.0):
        self.host, self.port, self.client_id, self.timeout = host, port, client_id, timeout
        self.replies: queue.Queue = queue.Queue()
        self._socket: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()
        self.connected = False

    def connect(self) -> "OrderSession":
        """Opens the connection and logs on; raises ConnectionError if the exchange refuses."""
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(p.encode_logon(self.client_id))
        reader = p.FrameReader()
        bodies: list[bytes] = []
        while not bodies:
            data = sock.recv(4096)
            if not data:
                sock.close()
                raise ConnectionError("the exchange closed the connection during logon")
            bodies = reader.feed(data)
        first = p.decode(bodies[0])
        if isinstance(first, p.LogonRejected):
            sock.close()
            raise ConnectionError(f"logon refused: {p.LOGON_REJECT_REASONS.get(first.reason, first.reason)}")
        if not isinstance(first, p.LogonAck) or first.client_id != self.client_id:
            sock.close()
            raise ConnectionError(f"unexpected reply to logon: {first}")
        for body in bodies[1:]:
            self.replies.put((time.time_ns(), time.perf_counter_ns(), p.decode(body)))
        sock.settimeout(None)
        self._socket = sock
        self.connected = True
        self._reader = threading.Thread(target=self._read, args=(reader,), name="order-session", daemon=True)
        self._reader.start()
        return self

    def send(self, frame: bytes) -> tuple[int, int]:
        """Writes one frame; returns the wall clock and performance counter just before it went."""
        if self._socket is None or not self.connected:
            raise ConnectionError("not connected")
        with self._lock:
            wall, perf = time.time_ns(), time.perf_counter_ns()
            self._socket.sendall(frame)
        return wall, perf

    def poll(self) -> list:
        """Every reply received so far, oldest first: ``(wall ns, perf ns, message)``."""
        out = []
        while True:
            try:
                out.append(self.replies.get_nowait())
            except queue.Empty:
                return out

    def wait(self, timeout: float) -> list:
        """Like :meth:`poll`, but waits up to ``timeout`` seconds for the first reply."""
        try:
            first = self.replies.get(timeout=timeout)
        except queue.Empty:
            return []
        return [first, *self.poll()]

    def close(self) -> None:
        """Closes the session; the exchange cancels every open order of this client."""
        self.connected = False
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._socket.close()
        if self._reader is not None:
            self._reader.join(timeout=2.0)

    def _read(self, reader: p.FrameReader) -> None:
        why = "closed by the exchange"
        try:
            while True:
                data = self._socket.recv(65536)
                if not data:
                    break
                wall, perf = time.time_ns(), time.perf_counter_ns()
                for body in reader.feed(data):
                    self.replies.put((wall, perf, p.decode(body)))
        except (OSError, p.ProtocolError) as error:
            why = f"{type(error).__name__}: {error}"
        finally:
            self.connected = False
            self.replies.put((time.time_ns(), time.perf_counter_ns(), Disconnected(why)))
