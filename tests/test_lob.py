"""Stage 5: the order-book recorder, its parser and checks, the features, and the leak tests."""

from __future__ import annotations

import gzip
import json
import shutil
import threading
import zlib

import numpy as np
import pandas as pd
import pytest

from quantlab import cli
from quantlab.lob import evaluate, quality
from quantlab.lob.features import FEATURES, SECOND, FeatureEngine, dataset, mid_labels, replay, truncation_audit
from quantlab.lob import recorder as recorder_module
from quantlab.lob.recorder import Gap, RawWriter, Recorder, SessionInfo, compress
from quantlab.lob.store import LobStore, parse, read_lines
from quantlab.lob.synthetic import simulate
from quantlab.models import Ridge, WalkForward, walk_forward
from quantlab.models.preprocess import zscores

T0 = 1_700_000_000_000_000_000          # a whole number of grid steps, so the grid starts exactly at T0 + 30 s
MS = 1_000_000


def book(symbol, bids, asks):
    return {"type": "book", "symbol": symbol, "bids": bids, "asks": asks}


def trades(symbol, *rows):
    """rows of (id, time ms, side, price, qty), oldest first; sent newest first, as the exchange does."""
    return {"type": "trades", "symbol": symbol,
            "trades": [{"id": i, "time": t, "side": s, "price": p, "qty": q} for i, t, s, p, q in reversed(rows)]}


SYMBOLS = {"type": "symbols", "decimals": 2, "symbols": [{"id": 0, "name": "ALPHA"}, {"id": 1, "name": "BETA"}]}


def frames_of(*items):
    """(receive ns, connection, messages) -> what the store yields: (ns, connection, text)."""
    return [(t, c, json.dumps(m)) for t, c, m in items]


# ---------------------------------------------------------------------- recording


def test_recorder_records_every_frame_and_reconnects(tmp_path):
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    sent = []
    connections = []

    def handler(ws):
        connections.append(ws)
        first = len(connections) == 1
        for k in range(5):
            text = json.dumps([book(0, [[100 + k, 5]], [[110, 5]])] if k else [SYMBOLS])
            sent.append((len(connections), text))
            ws.send(text)
        if first:
            return                                     # the server drops the first connection
        try:
            for _ in ws:
                pass
        except ConnectionClosed:
            pass

    with serve(handler, "localhost", 0) as server:
        port = server.socket.getsockname()[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        recorder = Recorder(f"ws://localhost:{port}", tmp_path, rotate_seconds=0.0, session="s")
        info = recorder.run(seconds=20, max_frames=10)
        server.shutdown()

    assert (info.frames, info.connections, len(info.gaps)) == (10, 2, 1)
    assert (info.members, info.recompressed) == (10, 0)  # a gzip member per file here, each checked
    gap = info.gaps[0]
    assert gap.connection == 1 and gap.reason.startswith("ConnectionClosed") and gap.back_ns > gap.lost_ns
    assert len(info.files) == 10                       # rotate_seconds=0: a file per frame
    assert not list((tmp_path / "s" / "raw").glob("*.part"))
    store = LobStore(tmp_path)
    got = list(store.frames("s"))
    assert [(c, text) for _, c, text in got] == sent
    times = [t for t, _, _ in got]
    assert times == sorted(times)
    assert SessionInfo.load(tmp_path / "s").gaps == info.gaps


def test_recorder_waits_for_a_server_that_is_not_up(tmp_path):
    recorder = Recorder("ws://localhost:9", tmp_path, session="down", connect_timeout=0.2, max_backoff=0.2)
    info = recorder.run(seconds=1.0)
    assert info.frames == 0 and info.connections == 0
    assert len(info.gaps) == 1 and info.gaps[0].reason.startswith("could not connect")


def test_a_file_cut_off_by_a_crash_is_read_up_to_its_last_complete_line(tmp_path):
    writer = RawWriter(tmp_path, rotate_seconds=float("inf"), flush_seconds=1.0)
    for now in (0.0, 1.0, 2.0, 3.0, 3.5):
        writer.write(f"{T0 + int(now * SECOND)} 1 []\n", now=now)
    path = tmp_path / "frames-000.jsonl.gz.part"
    assert writer.members == 3                         # 0 s and 1 s, then 2 s, then 3 s; 3.5 s still in memory
    expected = [str(T0 + k * SECOND) for k in range(4)]
    member, _ = compress(f"{T0 + 4 * SECOND} 1 []\n{T0 + 5 * SECOND} 1 [{{".encode())
    with open(path, "ab") as f:                        # the power goes halfway through writing a member
        f.write(member[:len(member) // 2])
    assert [line.split(" ")[0] for line in read_lines(path)] == expected
    whole = path.read_bytes()
    for cut in range(1, len(whole), 7):                # cut anywhere: what comes back is a prefix, never junk
        path.write_bytes(whole[:cut])
        got = [line.split(" ")[0] for line in read_lines(path)]
        assert got == expected[:len(got)]


def test_a_damaged_second_costs_that_second_and_starts_a_new_segment(tmp_path):
    raw = tmp_path / "s" / "raw"
    raw.mkdir(parents=True)
    SessionInfo("s", "test", T0).save(tmp_path / "s")
    lines = [f"{T0 + k * SECOND} 1 {json.dumps(([SYMBOLS] if k == 0 else []) + [book(0, [[100, 5]], [[101 + k, 5]])])}\n"
             for k in range(6)]
    writer = RawWriter(raw, rotate_seconds=float("inf"), flush_seconds=0.0)
    for k, line in enumerate(lines):
        writer.write(line, now=float(k))
    writer.close()
    members = [compress(line.encode())[0] for line in lines]
    path = raw / "frames-000.jsonl.gz"
    assert path.read_bytes() == b"".join(members)      # one member per flush, nothing else
    damaged = bytearray(path.read_bytes())
    start = [sum(len(m) for m in members[:k]) for k in range(6)]
    damaged[start[2] + len(members[2]) // 2] ^= 0xFF   # inside the compressed data of second 2
    damaged[start[4] + len(members[4]) - 6] ^= 0x01    # second 4's CRC-32: its data still inflates
    path.write_bytes(bytes(damaged))
    got = [None if line is None else line.split(" ")[0] for line in read_lines(path)]
    assert got == [str(T0), str(T0 + SECOND), None, str(T0 + 3 * SECOND), None, str(T0 + 5 * SECOND)]
    with gzip.open(path) as f, pytest.raises((OSError, EOFError, zlib.error)):
        f.read()                                       # a plain gzip reader stops at the first damage
    session = LobStore(tmp_path).load("s")
    assert list(session.books["ask_px_1"]) == [101, 102, 104, 106]
    assert list(session.frames["segment"]) == [1, 1, 2, 3]
    assert session.counts["holes"] == 2
    assert quality.check(session).set_index("check").loc["stretch of the recording unreadable", "count"] == 2


@pytest.mark.parametrize("fault", ["a bit flips once", "the compressor is broken"])
def test_a_member_corrupted_in_memory_is_compressed_again(monkeypatch, fault):
    real, calls = gzip.compress, []

    def faulty(data, compresslevel, **kwargs):
        member = real(data, compresslevel=compresslevel, **kwargs)
        calls.append(compresslevel)
        if len(calls) == 1 or (fault == "the compressor is broken" and compresslevel > 0):
            member = member[:20] + bytes([member[20] ^ 0x10]) + member[21:]
        return member

    monkeypatch.setattr(recorder_module.gzip, "compress", faulty)
    data = b"".join(f"{T0 + k} 1 []\n".encode() for k in range(200))
    member, retries = compress(data)
    assert zlib.decompress(member, 31) == data
    assert (retries, calls) == ((1, [6, 9]) if fault == "a bit flips once" else (2, [6, 9, 0]))


def test_store_reads_finished_and_cut_off_files_in_order(tmp_path):
    raw = tmp_path / "s" / "raw"
    raw.mkdir(parents=True)
    SessionInfo("s", "test", T0).save(tmp_path / "s")
    with gzip.open(raw / "frames-000.jsonl.gz", "wt") as f:
        f.write(f"{T0} 1 {json.dumps([SYMBOLS, book(0, [[100, 1]], [[101, 1]])])}\n")
    with gzip.open(raw / "frames-001.jsonl.gz.part", "wt") as f:
        f.write(f"{T0 + 50 * MS} 1 {json.dumps([book(0, [[100, 2]], [[101, 1]])])}\n")
    store = LobStore(tmp_path)
    assert store.sessions() == ["s"]
    first = store.load("s")
    assert len(first.frames) == 2 and list(first.books["bid_qty_1"]) == [1, 2]
    assert (tmp_path / "s" / "parsed" / "meta.json").exists()
    again = store.load("s")                            # from the cache
    pd.testing.assert_frame_equal(first.books, again.books)
    shutil.rmtree(tmp_path / "s" / "parsed")           # the cache can always be rebuilt
    pd.testing.assert_frame_equal(first.books, store.load("s").books)


# ---------------------------------------------------------------------- parsing and checks


def test_parse_keeps_each_trade_once_and_pads_books():
    session = parse(frames_of(
        (T0, 1, [SYMBOLS, book(0, [[100, 5], [99, 7]], [[101, 3]]),
                 trades(0, (1, 1, "BUY", 101, 2), (2, 2, "SELL", 100, 1), (3, 3, "BUY", 101, 4))]),
        (T0 + 50 * MS, 1, [trades(0, (4, 5, "SELL", 100, 1))]),
        (T0 + 5000 * MS, 2, [SYMBOLS, trades(0, (3, 3, "BUY", 101, 4), (4, 5, "SELL", 100, 1),
                                             (5, 4000, "BUY", 101, 9))]),
    ))
    assert session.symbols == {0: "ALPHA", 1: "BETA"} and session.decimals == 2
    assert list(session.trades["id"]) == [1, 2, 3, 4, 5]
    assert list(session.trades["side"]) == [1, -1, 1, -1, 1]
    assert session.trades.loc[session.trades["id"] == 5, "frame"].item() == 2     # arrived with the reconnection
    assert session.counts["trades_received"] == 7 and session.counts["trades_repeated"] == 2
    assert list(session.snapshot_frames()) == [0, 2]
    b = session.books.iloc[0]
    assert (b["bid_levels"], b["ask_levels"], b["bid_px_2"], b["bid_qty_2"], b["bid_px_3"], b["ask_px_2"]) == \
        (2, 1, 99, 7, 0, 0)


def test_quality_finds_planted_problems():
    info = SessionInfo("q", "test", T0, gaps=[Gap(1, T0 + 3 * SECOND, T0 + 4 * SECOND, "ConnectionClosedError")],
                       recompressed=2)
    t = T0 // MS
    session = parse(frames_of(
        (T0, 1, [SYMBOLS, book(0, [[100, 5], [99, 5]], [[101, 5], [102, 5]])]),
        (T0 + 50 * MS, 1, [book(0, [[102, 5]], [[101, 5]])]),                    # crossed
        (T0 + 100 * MS, 1, [book(0, [[100, 5], [101, 5]], [[103, 5]])]),         # bids out of order
        (T0 + 150 * MS, 1, [book(0, [[100, 0]], [[101, 5]])]),                    # a level with nothing
        (T0 + 200 * MS, 1, [book(0, [], [[101, 5]])]),                            # no bids at all
        (T0 + 6000 * MS, 1, [trades(0, (1, t, "BUY", 101, 1), (2, t, "BUY", 101, 1), (5, t, "BUY", 101, 1))]),
        (T0 + 5900 * MS, 1, [trades(0, (6, t + 20_000, "SELL", 100, 1))]),       # time ran backwards
    ), "q", info)
    found = quality.check(session).set_index("check")["count"]
    assert found.to_dict() == {
        "receive time went backwards": 1, "no frame for over 5 seconds": 1, "disconnected": 1,
        "crossed or locked book": 1, "one side of the book empty": 1, "price levels out of order": 1,
        "level with no quantity": 1, "trades missing (id gaps)": 2, "trade received before its exchange time": 1,
        "gzip member failed its check in memory": 2,
    }
    clean = parse(frames_of((T0, 1, [SYMBOLS, book(0, [[100, 5]], [[101, 5]])])), "c", SessionInfo("c", "t", T0))
    assert quality.check(clean).empty


def test_latency_ignores_the_history_in_snapshots():
    t = T0 // MS
    session = parse(frames_of(
        (T0, 1, [SYMBOLS, trades(0, (1, t - 60_000, "BUY", 101, 1))]),            # a minute old: history
        (T0 + 50 * MS, 1, [trades(0, (2, t + 40, "BUY", 101, 1), (3, t + 30, "SELL", 100, 1))]),
    ))
    late = quality.latency(session)
    assert late["trades"] == 2 and late["max"] == pytest.approx(20.0) and late["median"] == pytest.approx(15.0)


# ---------------------------------------------------------------------- features


def hand_session():
    t = T0 // MS
    return parse(frames_of(
        (T0, 1, [SYMBOLS, book(0, [[9990, 10], [9980, 30]], [[10010, 30], [10020, 10]])]),
        (T0 + 40 * SECOND, 1, [book(0, [[10000, 20]], [[10010, 10]]),
                               trades(0, (1, t + 39_990, "BUY", 10010, 5), (2, t + 39_995, "SELL", 10000, 3))]),
        (T0 + 40_500 * MS, 1, [trades(0, (3, t + 40_490, "BUY", 10010, 2))]),
        (T0 + 45 * SECOND, 1, []),
    ))


def test_features_by_hand():
    rows = replay(hand_session()).xs("ALPHA", level="symbol")
    assert rows.index[0] == pd.Timestamp(T0 + 30 * SECOND) and rows.index[-1] == pd.Timestamp(T0 + 45 * SECOND)
    assert len(rows) == 151                            # nothing in the first 30 s, then every 100 ms
    first = rows.iloc[0]                               # 30.0 s: the snapshot's book
    assert (first["spread_ticks"], first["imbalance_1"], first["bid_gap"], first["ask_gap"]) == (20, -0.5, 10, 10)
    assert first["since_trade"] == 30 and first["ret_1s"] == 0
    r = rows.loc[pd.Timestamp(T0 + 40_900 * MS)]
    mid, bps = 10005, 1e4 / 10005
    expected = {
        "spread_ticks": 10, "spread_bps": 10 * bps, "imbalance_1": 1 / 3, "imbalance_3": 1 / 3,
        "imbalance_10": 1 / 3, "micro_offset_bps": (300200 / 30 - mid) * bps, "depth_ratio_5": np.log(2),
        "depth_5": np.log(30), "ofi_1s": 40 / 15, "ofi_5s": 40 / 15,          # e = 20 - 0 - 10 + 30
        "trade_imbalance_1s": 0.4, "trade_imbalance_5s": 0.4, "trade_imbalance_30s": 0.4, "trade_rate_5s": 0.6,
        "volume_5s": np.log1p(10), "last_trade_bps": 5 * bps, "vwap_5s_bps": 2 * bps,
        "ret_1s": 5.0, "ret_5s": 5.0, "ret_30s": 5.0, "vol_30s": 5 * bps, "mid_vs_mean_30s": 0.0,
        "since_trade": 0.4, "since_move": 0.9, "mid": mid,
    }
    for name, value in expected.items():
        assert r[name] == pytest.approx(value), name
    assert np.isnan(r["bid_gap"]) and np.isnan(r["ask_gap"])          # one level a side
    assert rows.loc[pd.Timestamp(T0 + 41_100 * MS), "ofi_1s"] == 0                # the change left the window


def test_lost_and_unreadable_frames_start_a_new_segment():
    items = frames_of((T0, 1, [SYMBOLS, book(0, [[100, 5]], [[102, 5]])]), (T0 + 50 * MS, 1, [book(0, [[100, 6]], [[102, 5]])]))
    items += [None, (T0 + 2000 * MS, 1, '[{"type": "bo'), (T0 + 2050 * MS, 1, "17"),
              (T0 + 2100 * MS, 1, json.dumps([book(0, [[101, 5]], [[102, 5]])])), (T0 + 3000 * MS, 2, json.dumps([SYMBOLS]))]
    session = parse(items)
    assert list(session.frames["segment"]) == [1, 1, 2, 3] and list(session.frames["connection"]) == [1, 1, 1, 2]
    assert list(session.books["segment"]) == [1, 1, 2]
    assert session.counts["holes"] == 1 and session.counts["frames_unreadable"] == 2


@pytest.mark.parametrize("cause", ["reconnection", "lost frames"])
def test_a_reconnection_or_lost_frames_restart_the_features(cause):
    t = T0 // MS
    before = frames_of(
        (T0, 1, [SYMBOLS, book(0, [[100, 5]], [[102, 5]])]),
        (T0 + 59 * SECOND, 1, [trades(0, (1, t + 59_000, "BUY", 102, 7))]),
        (T0 + 60 * SECOND, 1, []),
    )
    if cause == "reconnection":
        after = frames_of((T0 + 100 * SECOND, 2, [SYMBOLS, book(0, [[104, 5]], [[106, 5]]),
                                                  trades(0, (2, t + 90_000, "BUY", 106, 1))]),
                          (T0 + 140 * SECOND, 2, []))
    else:                                              # the same connection, with 40 s of frames unreadable
        after = [None] + frames_of((T0 + 100 * SECOND, 1, [book(0, [[104, 5]], [[106, 5]]),
                                                            trades(0, (2, t + 90_000, "BUY", 106, 1))]),
                                   (T0 + 140 * SECOND, 1, []))
    session = parse(before + after)
    rows = replay(session).xs("ALPHA", level="symbol")
    times = rows.index.asi8
    assert not ((times > T0 + 60 * SECOND) & (times < T0 + 130 * SECOND)).any()
    first = rows.loc[pd.Timestamp(T0 + 130 * SECOND)]
    assert first["ret_30s"] == 0                       # 30 s back is the new segment's first frame
    assert first["since_trade"] == 30                  # its trade is in no window by now
    assert first["trade_rate_5s"] == 0 and first["mid_vs_mean_30s"] == 0
    labels = mid_labels(replay(session), 1.0).xs("ALPHA", level="symbol")
    assert labels.index[labels.index < pd.Timestamp(T0 + 100 * SECOND)].max() == pd.Timestamp(T0 + 59 * SECOND)
    across = (labels["t1"] > pd.Timestamp(T0 + 60 * SECOND)) & (labels["t1"] < pd.Timestamp(T0 + 130 * SECOND))
    assert not across.any()                            # no label reaches across the gap


def test_microprice_is_the_mid_moved_by_imbalance(zi_samples):
    # micro - mid = spread * imbalance / 2, so in bps: micro_offset = spread_bps * imbalance_1 / 2
    np.testing.assert_allclose(zi_samples["micro_offset_bps"], zi_samples["spread_bps"] * zi_samples["imbalance_1"] / 2,
                               atol=1e-9)


def reference_features(session, grid: pd.DatetimeIndex, symbol: int) -> pd.DataFrame:
    """The same features computed a second, independent way: vectorised, from the parsed tables,
    with no shared state (one connection)."""
    g = grid.asi8
    since = int(session.frames["recv_ns"].iloc[0])
    b = session.books[(session.books["symbol"] == symbol) & (session.books["bid_levels"] > 0)
                      & (session.books["ask_levels"] > 0)]
    tb = b["recv_ns"].to_numpy()
    at = np.searchsorted(tb, g, side="right") - 1
    bp = b[[f"bid_px_{i}" for i in range(1, 11)]].to_numpy()[at].astype(float)
    bq = b[[f"bid_qty_{i}" for i in range(1, 11)]].to_numpy()[at].astype(float)
    ap = b[[f"ask_px_{i}" for i in range(1, 11)]].to_numpy()[at].astype(float)
    aq = b[[f"ask_qty_{i}" for i in range(1, 11)]].to_numpy()[at].astype(float)
    bid, ask = bp[:, 0], ap[:, 0]
    mid = (bid + ask) / 2
    bps = 1e4 / mid

    def window(times, values, span):
        """Sum of values with time in (g - span, g]."""
        total = np.r_[0, np.cumsum(values)]
        return total[np.searchsorted(times, g, side="right")] - total[np.searchsorted(times, g - span, side="right")]

    # order flow imbalance between consecutive books
    pb, pbq, pa, paq = (b[c].to_numpy() for c in ("bid_px_1", "bid_qty_1", "ask_px_1", "ask_qty_1"))
    e = ((pbq[1:] * (pb[1:] >= pb[:-1])) - (pbq[:-1] * (pb[1:] <= pb[:-1]))
         - (paq[1:] * (pa[1:] <= pa[:-1])) + (paq[:-1] * (pa[1:] >= pa[:-1])))
    depth = (bq[:, 0] + aq[:, 0]) / 2
    mid2 = pb + pa
    moves = np.diff(mid2)
    tr = session.trades[session.trades["symbol"] == symbol]
    tt = tr["recv_ns"].to_numpy()
    signed, volume = (tr["side"] * tr["qty"]).to_numpy(), tr["qty"].to_numpy()
    notional = (tr["price"] * tr["qty"]).to_numpy()

    def ratio(a, c):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c != 0, a / np.where(c != 0, c, 1), 0.0)

    def past(span):
        i = np.searchsorted(tb, g - span, side="right") - 1
        value = np.where(i >= 0, mid2[np.maximum(i, 0)] / 2, np.nan)
        return (mid - value) / value * 1e4

    last_trade = np.searchsorted(tt, g, side="right") - 1
    last_move = np.searchsorted(tb[1:][moves != 0], g, side="right") - 1
    b5, a5 = bq[:, :5].sum(1), aq[:, :5].sum(1)
    out = {
        "spread_ticks": ask - bid, "spread_bps": (ask - bid) * bps,
        "imbalance_1": (bq[:, 0] - aq[:, 0]) / (bq[:, 0] + aq[:, 0]),
        "imbalance_3": (bq[:, :3].sum(1) - aq[:, :3].sum(1)) / (bq[:, :3].sum(1) + aq[:, :3].sum(1)),
        "imbalance_10": (bq.sum(1) - aq.sum(1)) / (bq.sum(1) + aq.sum(1)),
        "micro_offset_bps": ((bid * aq[:, 0] + ask * bq[:, 0]) / (bq[:, 0] + aq[:, 0]) - mid) * bps,
        "depth_ratio_5": np.log(b5 / a5), "depth_5": np.log(b5 + a5),
        "bid_gap": np.where(b["bid_levels"].to_numpy()[at] > 1, bid - bp[:, 1], np.nan),
        "ask_gap": np.where(b["ask_levels"].to_numpy()[at] > 1, ap[:, 1] - ask, np.nan),
        "ofi_1s": window(tb[1:], e, SECOND) / depth, "ofi_5s": window(tb[1:], e, 5 * SECOND) / depth,
        "trade_imbalance_1s": ratio(window(tt, signed, SECOND), window(tt, volume, SECOND)),
        "trade_imbalance_5s": ratio(window(tt, signed, 5 * SECOND), window(tt, volume, 5 * SECOND)),
        "trade_imbalance_30s": ratio(window(tt, signed, 30 * SECOND), window(tt, volume, 30 * SECOND)),
        "trade_rate_5s": window(tt, np.ones(len(tt)), 5 * SECOND) / 5,
        "volume_5s": np.log1p(window(tt, volume, 5 * SECOND)),
        "last_trade_bps": np.where(last_trade >= 0, (tr["price"].to_numpy()[np.maximum(last_trade, 0)] - mid) * bps,
                                   np.nan),
        "vwap_5s_bps": np.where(window(tt, volume, 5 * SECOND) > 0,
                                (ratio(window(tt, notional, 5 * SECOND), window(tt, volume, 5 * SECOND)) - mid) * bps,
                                0.0),
        "ret_1s": past(SECOND), "ret_5s": past(5 * SECOND), "ret_30s": past(30 * SECOND),
        "vol_30s": np.sqrt(window(tb[1:], moves.astype(float) ** 2, 30 * SECOND)) / 2 * bps,
        "mid_vs_mean_30s": (mid - np.where(window(tb, np.ones(len(tb)), 30 * SECOND) > 0,
                                           ratio(window(tb, mid2, 30 * SECOND), window(tb, np.ones(len(tb)), 30 * SECOND))
                                           / 2, mid)) * bps,
        "since_trade": np.minimum((g - np.where(last_trade >= 0, tt[np.maximum(last_trade, 0)], since)) / SECOND, 30),
        "since_move": np.minimum((g - np.where(last_move >= 0, tb[1:][moves != 0][np.maximum(last_move, 0)], since))
                                 / SECOND, 30),
    }
    return pd.DataFrame(out, index=grid)


def test_streaming_engine_matches_an_independent_vectorised_computation(zi_session, zi_samples):
    for symbol, name in zi_session.symbols.items():
        ours = zi_samples.xs(name, level="symbol")[FEATURES]
        theirs = reference_features(zi_session, ours.index, symbol)[FEATURES]
        pd.testing.assert_frame_equal(ours, theirs, check_exact=False, rtol=1e-9, atol=1e-9)


def test_no_feature_uses_a_later_frame(zi_session):
    audit = truncation_audit(zi_session, cuts=3)
    assert (audit["rows"] > 0).all() and (audit["values_changed"] == 0).all()


def peeking(session, grid_ms=100, until_ns=None):
    """A replay with a classic look-ahead planted: the 1-second return centred on the row, from half
    a second before to half a second after (what a rolling window with ``center=True`` computes)."""
    out = replay(session, grid_ms=grid_ms, until_ns=until_ns)
    mid = out.groupby(level="symbol")["mid"]
    out["ret_1s"] = (mid.shift(-5) - mid.shift(5)) / mid.shift(5) * 1e4
    return out


def test_the_audit_catches_a_planted_look_ahead(zi_session):
    audit = truncation_audit(zi_session, cuts=3, build=peeking)
    assert (audit["values_changed"] > 0).all() and set(audit["features_changed"]) == {"ret_1s"}


# ---------------------------------------------------------------------- what can and cannot be predicted


def test_nothing_predicts_a_noise_market_unless_it_peeks(noise_session):
    samples = replay(noise_session)
    data = dataset(samples, 1.0)
    honest = evaluate.ic_table(data.frame, FEATURES, 1.0)
    assert honest["t"].abs().max() < 4, honest.head()
    walk = WalkForward(every=600, min_train=1800)
    run = walk_forward(Ridge(10.0), data, walk, features=samples[FEATURES], stride=5, scale="zscore")
    assert abs(evaluate.score(run.predictions, data.frame, 1.0)["ic_t"]) < 3

    leaky = peeking(noise_session)
    data = dataset(leaky, 1.0)
    assert evaluate.ic_table(data.frame, ["ret_1s"], 1.0)["ic"].item() > 0.3
    run = walk_forward(Ridge(10.0), data, walk, features=leaky[FEATURES], stride=5, scale="zscore")
    assert evaluate.score(run.predictions, data.frame, 1.0)["ic_t"] > 10


def test_the_book_predicts_a_zero_intelligence_market(zi_session, zi_samples):
    data = dataset(zi_samples, 1.0)
    table = evaluate.ic_table(data.frame, FEATURES, 1.0).set_index("feature")
    assert table.loc["imbalance_1", "ic"] > 0.1 and table.loc["imbalance_1", "t"] > 5
    assert table.loc["micro_offset_bps", "t"] > 5
    fit = evaluate.microprice_fit(data.frame)
    assert 0 < fit["slope"] < 2 and fit["r2"] > 0
    book = ["imbalance_1", "imbalance_3", "micro_offset_bps", "depth_ratio_5", "bid_gap", "ask_gap", "ret_1s"]
    walk = WalkForward(every=600, min_train=600)
    run = walk_forward(Ridge(10.0), data, walk, features=zi_samples[FEATURES], inputs=book, stride=5, scale="zscore")
    scores = evaluate.score(run.predictions, data.frame, 1.0)
    assert scores["ic"] > 0.1 and scores["ic_t"] > 4 and scores["hit_rate"] > 0.52
    edge = evaluate.edge_vs_spread(run.predictions, data.frame, zi_samples["spread_bps"])
    # stronger predictions, bigger moves (up to the top 5%: the top 1% is a few dozen rows)
    assert edge["gross_bps"].iloc[0] > 0 and edge["gross_bps"].iloc[:5].is_monotonic_increasing
    assert run.info["scale"] == "zscore" and "T" in run.info["first_prediction"]


def test_labels_are_the_later_mid_and_never_cross_a_gap(zi_samples):
    labels = mid_labels(zi_samples, 5.0)
    one = zi_samples.xs("ALPHA", level="symbol")["mid"]
    later = one.shift(-50)
    expected = ((later - one) / one * 1e4).dropna()
    got = labels.xs("ALPHA", level="symbol")
    pd.testing.assert_series_equal(got["label"], expected, check_names=False)
    assert ((got["t1"] - got.index).dt.total_seconds() == 5).all()
    assert ((got["entry"] - got.index).dt.total_seconds() == 0.1).all()


def test_scaling_is_fitted_on_training_rows_only(zi_samples):
    fit = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [5.0, 5.0, 5.0]})
    out = zscores(pd.DataFrame({"a": [2.0, 100.0, np.nan], "b": [7.0, 5.0, 5.0]}), fit, clip=5.0)
    assert out["a"].tolist() == [0.0, 5.0, 0.0]          # the mean, clipped, missing -> 0
    assert out["b"].tolist() == [0.0, 0.0, 0.0]          # constant in training: no information
    # rewriting the last fold's inputs changes nothing predicted before it
    data = dataset(zi_samples, 1.0)
    walk = WalkForward(every=600, min_train=1200)
    before = walk_forward(Ridge(10.0), data, walk, features=zi_samples[FEATURES], stride=5, scale="zscore")
    last = before.folds["first"].iloc[-1]
    changed = zi_samples[FEATURES].copy()
    later = changed.index.get_level_values("date") >= last
    changed.loc[later] = changed.loc[later] * 1000 + 7
    after = walk_forward(Ridge(10.0), data, walk, features=changed, stride=5, scale="zscore")
    earlier = before.predictions.index.get_level_values("date") < last
    pd.testing.assert_series_equal(before.predictions[earlier], after.predictions[earlier])


def test_engine_samples_nothing_until_both_sides_are_quoted():
    engine = FeatureEngine([0])
    engine.reset(0)
    assert engine.sample(0, 0) is None
    empty = np.zeros(10, dtype=np.int64)
    engine.on_book(0, 1, np.r_[100, empty[1:]], np.r_[5, empty[1:]], empty, empty, 1, 0)
    assert engine.sample(0, 2) is None


# ---------------------------------------------------------------------- command line


def test_command_line(tmp_path, capsys):
    data = str(tmp_path)
    assert cli.main(["--data", data, "lob", "sessions"]) == 0
    assert "No sessions" in capsys.readouterr().out
    assert cli.main(["--data", data, "lob", "quality"]) == 1
    assert cli.main(["--data", data, "lob", "simulate", "zi", "--minutes", "4", "--symbols", "1", "--seed", "2"]) == 0
    assert cli.main(["--data", data, "lob", "sessions"]) == 0
    assert "sim-zi-2" in capsys.readouterr().out
    assert cli.main(["--data", data, "lob", "quality"]) == 0
    assert "No problems found." in capsys.readouterr().out
    assert cli.main(["--data", data, "lob", "audit", "--cuts", "2"]) == 0
    assert "No feature changed" in capsys.readouterr().out
    assert cli.main(["--data", data, "lob", "ic"]) == 0
    out = capsys.readouterr().out
    assert "imbalance_1" in out and "slope" in out
    assert cli.main(["--data", data, "lob", "train", "ridge", "--horizon", "1", "--every", "300", "--min-train", "900",
                     "--stride", "5", "--no-track"]) == 0
    out = capsys.readouterr().out
    assert "IC per minute" in out and "net_bps" in out


# ---------------------------------------------------------------------- shared sessions


@pytest.fixture(scope="module")
def zi_session(tmp_path_factory):
    root = tmp_path_factory.mktemp("zi")
    simulate(root, "zi", 8, seed=11, symbols=2)
    return LobStore(root).load("sim-zi-11")


@pytest.fixture(scope="module")
def zi_samples(zi_session):
    return replay(zi_session)


@pytest.fixture(scope="module")
def noise_session(tmp_path_factory):
    root = tmp_path_factory.mktemp("noise")
    simulate(root, "noise", 20, seed=5, symbols=1)
    return LobStore(root).load("sim-noise-5")
