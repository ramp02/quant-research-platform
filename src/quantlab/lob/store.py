"""Recorded sessions, read back: the raw frames, and the books and trades parsed from them.

Parsing is deterministic and its output is a cache: ``parsed/`` can be deleted at any time and is
rebuilt from the raw frames, which are never modified. The parser keeps everything the feed said
except exact repeats: the exchange resends recent trades in the snapshot that opens every
connection, so a trade is kept once, the first time it arrived. Whatever cannot be read (a
damaged second of a file, a frame that is not JSON) is skipped, counted, and ends a *segment*:
features restart after it, as they do after a reconnection.
"""

from __future__ import annotations

import json
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .recorder import SUFFIX, SessionInfo

DEPTH = 10
PARSER = "2"
MAGIC = b"\x1f\x8b\x08"            # the first bytes of every gzip member
CHUNK = 1 << 16
SIDES = {"BUY": 1, "SELL": -1}


def level_columns(depth: int = DEPTH) -> list[str]:
    return ([f"bid_px_{i}" for i in range(1, depth + 1)] + [f"bid_qty_{i}" for i in range(1, depth + 1)]
            + [f"ask_px_{i}" for i in range(1, depth + 1)] + [f"ask_qty_{i}" for i in range(1, depth + 1)])


@dataclass
class Session:
    """One recording, parsed. Times are nanoseconds since the epoch, as received.

    ``frames``: one row per frame (receive time, connection, segment). ``books``: one row per book
    message, the top ``DEPTH`` levels per side (price and quantity 0 where the book has fewer
    levels). ``trades``: one row per trade, ``side`` +1 when the buyer was the aggressor. A
    segment is a stretch with nothing missing (see :func:`parse`).
    """

    name: str
    info: SessionInfo
    symbols: dict[int, str]
    decimals: int
    frames: pd.DataFrame
    books: pd.DataFrame
    trades: pd.DataFrame
    counts: dict = field(default_factory=dict)

    @property
    def start_ns(self) -> int:
        return int(self.frames["recv_ns"].iloc[0])

    @property
    def end_ns(self) -> int:
        return int(self.frames["recv_ns"].iloc[-1])

    def snapshot_frames(self) -> np.ndarray:
        """Frame numbers that opened a connection: full snapshots, holding trades from before."""
        connection = self.frames["connection"].to_numpy()
        return self.frames.index.to_numpy()[np.r_[True, connection[1:] != connection[:-1]]]


def _member(raw: bytes, view: memoryview, position: int) -> tuple[bytes, int, bool]:
    """Decompresses the gzip member at ``position``: its contents, where the next one starts, and
    whether it was complete (zlib has then checked its CRC-32 and length). Damage raises zlib.error."""
    decoder = zlib.decompressobj(31)
    pieces = []
    while position < len(raw) and not decoder.eof:
        piece = view[position:position + CHUNK]
        pieces.append(decoder.decompress(piece))
        position += len(piece)
    if decoder.eof:
        position -= len(decoder.unused_data)
    return b"".join(pieces), position, decoder.eof


def read_lines(path: Path) -> Iterator[str | None]:
    """The lines of one raw file (without their newlines), a gzip member at a time.

    A member that will not decompress, or whose CRC-32 or length does not match, is dropped whole,
    and reading goes on at the next member header; a ``None`` stands where it was, so the frames
    either side are known not to follow one another. The recorder writes a member a second, so
    damage costs that second. A file cut off by a crash ends with the complete lines of its last,
    unfinished member.
    """
    raw = path.read_bytes()
    view = memoryview(raw)
    position, lost = 0, False
    while 0 <= position < len(raw):
        try:
            data, after, complete = _member(raw, view, position)
        except zlib.error:
            lost = True
            position = raw.find(MAGIC, position + 1)
            continue
        if lost:
            yield None
            lost = False
        yield from data.decode("utf-8", errors="replace").split("\n")[:-1]   # complete lines only
        if not complete:
            return
        position = after
    if lost:
        yield None


class LobStore:
    """The recordings under one folder (``quantlab --data DIR`` keeps them in ``DIR/lob``)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def sessions(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / "session.json").exists())

    def info(self, session: str) -> SessionInfo:
        return SessionInfo.load(self.root / session)

    def raw_files(self, session: str) -> list[Path]:
        folder = self.root / session / "raw"
        finished = sorted(folder.glob(f"*{SUFFIX}"))
        cut_off = sorted(folder.glob(f"*{SUFFIX}.part"))           # left by a recorder that did not stop cleanly
        return sorted(finished + cut_off, key=lambda p: p.name)

    def frames(self, session: str) -> Iterator[tuple[int, int, str] | None]:
        """``(receive time ns, connection, frame text)`` for every frame, in the order received,
        and ``None`` wherever frames were lost: a damaged stretch of a file, or a line that is not
        a frame."""
        for path in self.raw_files(session):
            for line in read_lines(path):
                fields = [] if line is None else line.split(" ", 2)
                if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
                    yield int(fields[0]), int(fields[1]), fields[2]
                else:
                    yield None

    # ------------------------------------------------------------------ parsing

    def load(self, session: str, rebuild: bool = False) -> Session:
        """The parsed session, from the cache if it is current."""
        folder = self.root / session / "parsed"
        files = [(p.name, p.stat().st_size) for p in self.raw_files(session)]
        meta_path = folder / "meta.json"
        if not rebuild and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("parser") == PARSER and meta.get("files") == [list(f) for f in files]:
                return Session(session, self.info(session), {int(k): v for k, v in meta["symbols"].items()},
                               meta["decimals"], pd.read_parquet(folder / "frames.parquet"),
                               pd.read_parquet(folder / "books.parquet"), pd.read_parquet(folder / "trades.parquet"),
                               meta["counts"])
        parsed = parse(self.frames(session), session, self.info(session))
        folder.mkdir(exist_ok=True)
        parsed.frames.to_parquet(folder / "frames.parquet")
        parsed.books.to_parquet(folder / "books.parquet")
        parsed.trades.to_parquet(folder / "trades.parquet")
        meta = {"parser": PARSER, "files": files, "symbols": parsed.symbols, "decimals": parsed.decimals,
                "counts": parsed.counts}
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return parsed


#: What a frame that cannot be read raises: bad JSON, a message missing a field or of the wrong shape.
UNREADABLE = (TypeError, ValueError, KeyError, AttributeError, IndexError)


@dataclass
class Frame:
    """The messages of one frame. ``books``: ``(symbol, bid levels, ask levels, levels)``, the levels
    a row of ``4 * DEPTH`` integers (bid prices, bid quantities, ask prices, ask quantities, 0 where
    the book is shallower). ``trades``: ``(symbol, id, time ms, side, price, quantity)`` in the order
    sent, ``side`` +1 when the buyer was the aggressor. ``decimals`` is None unless the frame says."""

    books: list = field(default_factory=list)
    trades: list = field(default_factory=list)
    symbols: dict = field(default_factory=dict)
    decimals: int | None = None
    kinds: Counter = field(default_factory=Counter)


def read_frame(text: str) -> Frame:
    """One frame's messages. The parser and the live trader both read frames with this, so they
    cannot disagree about what a frame said. A frame that cannot be read raises one of
    :data:`UNREADABLE`, and nothing in it is used."""
    frame = Frame()
    for m in json.loads(text):
        kind = m.get("type")
        frame.kinds[f"messages_{kind}"] += 1
        if kind == "book":
            bids, asks = m["bids"][:DEPTH], m["asks"][:DEPTH]
            row = np.zeros(4 * DEPTH, dtype=np.int64)
            for i, (price, quantity) in enumerate(bids):
                row[i], row[DEPTH + i] = price, quantity
            for i, (price, quantity) in enumerate(asks):
                row[2 * DEPTH + i], row[3 * DEPTH + i] = price, quantity
            frame.books.append((int(m["symbol"]), len(bids), len(asks), row))
        elif kind == "trades":
            for t in m["trades"]:
                frame.trades.append((int(m["symbol"]), int(t["id"]), int(t["time"]), SIDES[t["side"]],
                                     int(t["price"]), int(t["qty"])))
        elif kind == "symbols":
            frame.decimals = m["decimals"] if frame.decimals is None else frame.decimals
            frame.symbols.update({int(s["id"]): s["name"] for s in m["symbols"]})
    return frame


def parse(frames, name: str = "session", info: SessionInfo | None = None) -> Session:
    """Books and trades from ``(receive time, connection, frame text)`` tuples, with ``None``
    where frames were lost (see :meth:`LobStore.frames`).

    Every frame belongs to a *segment*, a stretch with nothing missing: a new connection starts
    one, and so does the first frame after a loss, including a frame that cannot be read. Features
    restart at every segment, so no window and no label runs across missing data.
    """
    frame_rows, book_rows, trade_rows = [], [], []
    symbols: dict[int, str] = {}
    decimals = None
    counts: Counter = Counter()
    segment, last_connection, lost = 0, None, False
    for item in frames:
        try:
            received, connection, text = item               # None: frames were lost here
            number = len(frame_rows)
            here = segment + (lost or connection != last_connection)
            frame = read_frame(text)
        except UNREADABLE:
            counts["frames_unreadable"] += item is not None
            counts["holes"] += not lost                     # a run of lost frames is one hole
            lost = True
            continue
        frame_rows.append((received, connection, here))
        book_rows += [(number, received, connection, here, *b) for b in frame.books]
        trade_rows += [(number, received, connection, here, *t) for t in frame.trades]
        symbols.update(frame.symbols)
        decimals = frame.decimals if decimals is None else decimals
        counts.update(frame.kinds)
        segment, last_connection, lost = here, connection, False
    frames_frame = pd.DataFrame(frame_rows, columns=["recv_ns", "connection", "segment"],
                                dtype=np.int64).rename_axis("frame")
    head_columns = ["frame", "recv_ns", "connection", "segment", "symbol", "bid_levels", "ask_levels"]
    if book_rows:
        head = pd.DataFrame([r[:7] for r in book_rows], columns=head_columns)
        levels = pd.DataFrame(np.vstack([r[7] for r in book_rows]), columns=level_columns())
        books = pd.concat([head, levels], axis=1)
    else:
        books = pd.DataFrame(columns=[*head_columns, *level_columns()], dtype=np.int64)
    trades = pd.DataFrame(trade_rows, columns=["frame", "recv_ns", "connection", "segment", "symbol", "id", "time_ms",
                                               "side", "price", "qty"]).astype(np.int64)
    received = len(trades)
    trades = (trades.drop_duplicates(["symbol", "id"], keep="first")
              .sort_values(["frame", "symbol", "id"], kind="stable").reset_index(drop=True))
    counts["trades_received"] = received
    counts["trades_repeated"] = received - len(trades)
    return Session(name, info, symbols, 2 if decimals is None else int(decimals), frames_frame,
                   books.astype({c: np.int64 for c in books.columns}), trades, dict(counts))
