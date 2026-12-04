"""The exchange's binary order-entry protocol (docs/PROTOCOL.md in the exchange's repository),
written from the specification alone.

Every message is a frame: a big-endian ``uint16`` length (the type byte plus the fields), a
``uint8`` type, then the fields. Prices are integer ticks. :class:`FrameReader` cuts a TCP byte
stream back into frames, however the stream was split.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

MAX_LENGTH = 256

LOGON, NEW_ORDER, CANCEL = 1, 2, 3
LOGON_ACK, LOGON_REJECTED, ACCEPTED, REJECTED, FILL, CANCELLED, MODIFIED, STOP_TRIGGERED = range(101, 109)

BUY, SELL = 0, 1
LIMIT, MARKET = 0, 1
GTC, IOC, FOK = 0, 1, 2

REJECT_REASONS = ("INVALID_ORDER", "INVALID_QUANTITY", "PRICE_OUT_OF_BAND", "INVALID_STOP_PRICE",
                  "DUPLICATE_ORDER_ID", "UNKNOWN_ORDER", "NOT_MODIFIABLE", "POOL_EXHAUSTED", "RISK_MAX_QUANTITY",
                  "RISK_MAX_NOTIONAL", "RISK_PRICE_COLLAR", "RISK_POSITION_LIMIT", "UNKNOWN_SYMBOL",
                  "INVALID_CLIENT_ORDER_ID")
CANCEL_REASONS = ("USER_REQUESTED", "IOC_REMAINDER", "FOK_NOT_FILLABLE", "NO_LIQUIDITY", "SELF_TRADE_PREVENTION",
                  "MASS_CANCEL")
LOGON_REJECT_REASONS = {1: "INVALID_CLIENT_ID", 2: "ALREADY_CONNECTED_ELSEWHERE", 3: "ALREADY_LOGGED_ON"}


class ProtocolError(ValueError):
    """Bytes that are not a valid frame: the connection cannot be trusted after one."""


def reason_name(names, code: int) -> str:
    return names[code] if 0 <= code < len(names) else f"UNKNOWN_{code}"


# ---------------------------------------------------------------------- client to exchange

def _frame(kind: int, fields: bytes) -> bytes:
    return struct.pack(">HB", len(fields) + 1, kind) + fields


def encode_logon(client_id: int) -> bytes:
    return _frame(LOGON, struct.pack(">q", client_id))


def encode_new_order(client_order_id: int, symbol: int, side: int, order_type: int, tif: int, price: int,
                     quantity: int, stop_price: int = 0) -> bytes:
    return _frame(NEW_ORDER, struct.pack(">qiBBBqqq", client_order_id, symbol, side, order_type, tif, price,
                                         stop_price, quantity))


def encode_cancel(client_order_id: int, symbol: int) -> bytes:
    return _frame(CANCEL, struct.pack(">qi", client_order_id, symbol))


# ---------------------------------------------------------------------- exchange to client

@dataclass(frozen=True)
class LogonAck:
    client_id: int


@dataclass(frozen=True)
class LogonRejected:
    reason: int


@dataclass(frozen=True)
class Accepted:
    client_order_id: int
    symbol: int
    side: int
    order_type: int
    price: int
    quantity: int


@dataclass(frozen=True)
class Rejected:
    client_order_id: int
    symbol: int
    reason: int


@dataclass(frozen=True)
class Fill:
    client_order_id: int
    symbol: int
    trade_id: int
    side: int
    price: int
    quantity: int
    liquidity: int                 # 0: the order was resting (maker), 1: it was incoming (taker)


@dataclass(frozen=True)
class Cancelled:
    client_order_id: int
    symbol: int
    remaining: int
    reason: int


@dataclass(frozen=True)
class Modified:
    client_order_id: int
    symbol: int
    price: int
    quantity: int


@dataclass(frozen=True)
class StopTriggered:
    client_order_id: int
    symbol: int


LAYOUTS = {
    LOGON_ACK: (">q", LogonAck), LOGON_REJECTED: (">B", LogonRejected),
    ACCEPTED: (">qiBBqq", Accepted), REJECTED: (">qiB", Rejected), FILL: (">qiqBqqB", Fill),
    CANCELLED: (">qiqB", Cancelled), MODIFIED: (">qiqq", Modified), STOP_TRIGGERED: (">qi", StopTriggered),
}


def decode(body: bytes):
    """One frame's body (the type byte and the fields) as a message."""
    if not body:
        raise ProtocolError("empty frame")
    layout = LAYOUTS.get(body[0])
    if layout is None:
        raise ProtocolError(f"unknown message type {body[0]}")
    fmt, kind = layout
    if len(body) - 1 != struct.calcsize(fmt):
        raise ProtocolError(f"type {body[0]} needs {struct.calcsize(fmt)} bytes of fields, got {len(body) - 1}")
    return kind(*struct.unpack(fmt, body[1:]))


class FrameReader:
    """Collects bytes from a stream and returns each complete frame's body as it is completed."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self.buffer += data
        bodies = []
        while len(self.buffer) >= 2:
            length = int.from_bytes(self.buffer[:2], "big")
            if length < 1 or length > MAX_LENGTH:
                raise ProtocolError(f"frame length {length} is outside 1..{MAX_LENGTH}")
            if len(self.buffer) < 2 + length:
                break
            bodies.append(bytes(self.buffer[2:2 + length]))
            del self.buffer[:2 + length]
        return bodies
