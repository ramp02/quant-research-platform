"""Records the exchange's market data feed: every frame exactly as it arrived, with the time it
arrived, append-only and compressed.

Nothing is parsed or cleaned on the way in. The raw files are the record; books, trades and
features are all derived from them, so a parsing bug can be fixed and everything rebuilt, and a
quality check can always look at what really came over the wire.

Layout of one recording (a *session*)::

    <root>/<session>/session.json           where, when, how many frames, every disconnection
    <root>/<session>/raw/frames-000.jsonl.gz
    <root>/<session>/raw/frames-001.jsonl.gz  a new file every ``rotate_seconds``

Each line is ``<receive time, ns since the epoch> <connection number> <frame>``. Every second of
lines is compressed into a gzip member of its own, with its own CRC-32, and checked by
decompressing it before it is written: any gzip reader reads the members as one stream, and
:func:`.store.read_lines` reads them one at a time, so damage on disk costs the second it hit,
not the rest of the file. A file is written under a temporary name and renamed when it is
complete, so a crash costs at most the last second, and a reader can tell a finished file from
one that was cut off.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

SUFFIX = ".jsonl.gz"


def session_name(ns: int) -> str:
    """Sessions are named by their UTC start time, so they sort in time order."""
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime(ns / 1e9))


@dataclass
class Gap:
    """A time with no connection: from the last frame of one connection to the first of the next."""

    connection: int
    lost_ns: int
    back_ns: int | None = None
    reason: str = ""


@dataclass
class SessionInfo:
    session: str
    url: str
    started_ns: int
    ended_ns: int | None = None
    frames: int = 0
    bytes: int = 0
    connections: int = 0
    files: list[str] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    members: int = 0                      # gzip members written: one per second of frames
    recompressed: int = 0                 # members that failed their check in memory and were redone
    recorder: str = "quantlab.lob.recorder/2"

    def save(self, folder: Path) -> None:
        temporary = folder / "session.json.tmp"
        temporary.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        os.replace(temporary, folder / "session.json")

    @classmethod
    def load(cls, folder: Path) -> "SessionInfo":
        data = json.loads((Path(folder) / "session.json").read_text(encoding="utf-8"))
        data["gaps"] = [Gap(**g) for g in data.get("gaps", [])]
        return cls(**data)


LEVELS = (6, 9, 0)                        # then other settings, then stored: a compressor bug can't repeat


def compress(data: bytes) -> tuple[bytes, int]:
    """One gzip member holding ``data``, checked by decompressing it; and how many tries it took
    beyond the first. A member that fails its check is compressed again at another level, and at
    last stored uncompressed, so neither a flipped bit nor a compressor bug that these settings
    trigger reaches the file (zlib before 1.2.12 can write corrupt output for some inputs,
    CVE-2018-25032). Damage after this is caught by the member's CRC-32 when it is read."""
    for retries, level in enumerate(LEVELS):
        member = gzip.compress(data, compresslevel=level, mtime=0)
        try:
            if zlib.decompress(member, 31) == data:
                return member, retries
        except zlib.error:
            pass
        log.error("a gzip member (level %d) did not decompress to what was compressed; trying again", level)
    return member, len(LEVELS)


class RawWriter:
    """Writes lines into gzip files that rotate on a timer, a member per ``flush_seconds``; each
    finished file is synced to disk and renamed into place. ``now`` is the recorder's clock
    (``time.monotonic``) unless given, so a synthetic market can be written on its own clock."""

    def __init__(self, folder: Path, rotate_seconds: float, flush_seconds: float):
        self.folder = folder
        self.rotate_seconds, self.flush_seconds = rotate_seconds, flush_seconds
        self.index = 0
        self.files: list[str] = []
        self.members = self.recompressed = 0
        self._file = None
        self._lines: list[bytes] = []
        self._opened = self._flushed = 0.0

    def write(self, line: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self._file is None:
            self._open(now)
        elif now - self._opened >= self.rotate_seconds:
            self.close()
            self._open(now)
        self._lines.append(line.encode("utf-8"))
        self.idle(now)

    def idle(self, now: float | None = None) -> None:
        """Writes the lines so far as a member if one is due; the recorder calls it while waiting."""
        now = time.monotonic() if now is None else now
        if self._lines and now - self._flushed >= self.flush_seconds:
            self.flush()
            self._flushed = now

    def flush(self) -> None:
        if not self._lines:
            return
        member, retries = compress(b"".join(self._lines))
        self._lines = []
        self._file.write(member)
        self._file.flush()                             # to the operating system: survives a crash
        self.members += 1
        self.recompressed += retries

    def _open(self, now: float) -> None:
        name = f"frames-{self.index:03d}{SUFFIX}"
        self._path = self.folder / (name + ".part")
        self._file = open(self._path, "wb")
        self._opened = self._flushed = now
        self._name = name

    def close(self) -> None:
        if self._file is None:
            return
        self.flush()
        os.fsync(self._file.fileno())                  # on disk before it is renamed into place
        self._file.close()
        os.replace(self._path, self.folder / self._name)
        self.files.append(self._name)
        self._file = None
        self.index += 1


class Recorder:
    """Connects to a market data WebSocket and records every frame until stopped.

    A dropped connection is retried with backoff and recorded as a gap; the exchange sends a full
    snapshot to every new connection, so the book is complete again from the first frame back.
    """

    def __init__(self, url: str, root: str | Path, rotate_seconds: float = 600.0, flush_seconds: float = 1.0,
                 session: str | None = None, connect_timeout: float = 5.0, max_backoff: float = 10.0):
        self.url = url
        self.root = Path(root)
        self.rotate_seconds, self.flush_seconds = rotate_seconds, flush_seconds
        self.session = session
        self.connect_timeout, self.max_backoff = connect_timeout, max_backoff
        self.stop_event = threading.Event()
        self.info: SessionInfo | None = None

    def stop(self) -> None:
        self.stop_event.set()

    def run(self, seconds: float | None = None, max_frames: int | None = None) -> SessionInfo:
        """Records for ``seconds`` (or until :meth:`stop`, or ``max_frames``); returns the summary."""
        from websockets.exceptions import ConnectionClosed, InvalidHandshake
        from websockets.sync.client import connect

        started = time.time_ns()
        name = self.session or session_name(started)
        folder = self.root / name
        (folder / "raw").mkdir(parents=True, exist_ok=False)
        info = self.info = SessionInfo(session=name, url=self.url, started_ns=started)
        info.save(folder)
        writer = RawWriter(folder / "raw", self.rotate_seconds, self.flush_seconds)
        deadline = None if seconds is None else time.monotonic() + seconds
        backoff, gap = 0.25, None
        last_frame = started

        def remaining() -> float | None:
            return None if deadline is None else deadline - time.monotonic()

        try:
            while not self.stop_event.is_set() and (deadline is None or remaining() > 0):
                try:
                    ws = connect(self.url, open_timeout=self.connect_timeout, compression=None, max_size=None,
                                 max_queue=4096, proxy=None)
                except (OSError, InvalidHandshake, TimeoutError) as error:
                    if info.connections == 0 and gap is None:
                        gap = Gap(connection=0, lost_ns=started, reason=f"could not connect: {error}")
                    log.warning("connection to %s failed: %s; retrying in %.1fs", self.url, error, backoff)
                    self.stop_event.wait(min(backoff, max(remaining() or backoff, 0)))
                    backoff = min(backoff * 2, self.max_backoff)
                    continue
                info.connections += 1
                connection = info.connections
                backoff = 0.25
                try:
                    with ws:
                        while not self.stop_event.is_set():
                            left = remaining()
                            if left is not None and left <= 0:
                                break
                            try:
                                frame = ws.recv(timeout=0.5 if left is None else min(0.5, left))
                            except TimeoutError:
                                writer.idle()
                                continue
                            now = time.time_ns()
                            if gap is not None:
                                gap.back_ns = now
                                info.gaps.append(gap)
                                gap = None
                            if isinstance(frame, bytes):
                                frame = frame.decode("utf-8")
                            if "\n" in frame:
                                frame = frame.replace("\r", " ").replace("\n", " ")
                            writer.write(f"{now} {connection} {frame}\n")
                            last_frame = now
                            info.frames += 1
                            info.bytes += len(frame)
                            if len(writer.files) > len(info.files):     # a file finished: save progress
                                info.files, info.members = list(writer.files), writer.members
                                info.recompressed = writer.recompressed
                                info.save(folder)
                            if max_frames is not None and info.frames >= max_frames:
                                self.stop_event.set()
                except (ConnectionClosed, OSError) as error:
                    gap = Gap(connection=connection, lost_ns=last_frame, reason=type(error).__name__)
                    log.warning("connection %d lost (%s); reconnecting", connection, error)
                info.save(folder)
        except KeyboardInterrupt:
            log.info("stopped by keyboard interrupt")
        finally:
            writer.close()
            if gap is not None:
                info.gaps.append(gap)
            info.ended_ns = time.time_ns()
            info.files, info.members, info.recompressed = writer.files, writer.members, writer.recompressed
            info.save(folder)
        return info
