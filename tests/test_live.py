"""Stage 6: the live trader. Its protocol, its features against replay, its risk controls, the
strategy on paper, and the whole loop against a fake exchange over real sockets."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time

import numpy as np
import pandas as pd
import pytest

from quantlab import cli
from quantlab.lob.features import FEATURES, SECOND, replay
from quantlab.lob.store import LobStore, parse
from quantlab.lob.synthetic import simulate, zero_intelligence_market
from quantlab.live import protocol as p
from quantlab.live.feed import LiveFeatures
from quantlab.live.model import LiveModel, calibrate, train
from quantlab.live.report import load_events, reconcile, round_trips, skew
from quantlab.live.risk import Exposure, RiskLimits, RiskManager
from quantlab.live.runner import EventLog, Runner
from quantlab.live.session import Disconnected, OrderSession
from quantlab.live.trader import LookupPredictor, PaperBroker, Request, Strategy, Trader, paper

MS = 1_000_000
NF = len(FEATURES)


# ---------------------------------------------------------------------- the protocol


def test_new_order_matches_the_specification_example():
    # docs/PROTOCOL.md: client 7 buys 10 at 100 on symbol 0, GTC
    assert p.encode_new_order(1, 0, p.BUY, p.LIMIT, p.GTC, 100, 10) == struct.pack(">Hbqibbbqqq", 40, 2, 1, 0, 0, 0, 0,
                                                                                   100, 0, 10)
    assert len(p.encode_logon(7)) == 2 + 9 and len(p.encode_cancel(5, 2)) == 2 + 13


def test_every_reply_decodes_and_a_stream_is_cut_back_into_frames():
    def frame(kind, fmt, *fields):
        body = struct.pack(">B" + fmt[1:], kind, *fields)
        return struct.pack(">H", len(body)) + body

    stream = (frame(p.LOGON_ACK, ">q", 900) + frame(p.ACCEPTED, ">qiBBqq", 3, 1, 0, 0, 4339, 10)
              + frame(p.FILL, ">qiqBqqB", 3, 1, 77, 0, 4338, 6, 1) + frame(p.CANCELLED, ">qiqB", 3, 1, 4, 1)
              + frame(p.REJECTED, ">qiB", 4, 2, 11))
    reader, bodies = p.FrameReader(), []
    for k in range(0, len(stream), 7):                 # arrives in awkward pieces
        bodies += reader.feed(stream[k:k + 7])
    got = [p.decode(b) for b in bodies]
    assert got == [p.LogonAck(900), p.Accepted(3, 1, 0, 0, 4339, 10), p.Fill(3, 1, 77, 0, 4338, 6, 1),
                   p.Cancelled(3, 1, 4, 1), p.Rejected(4, 2, 11)]
    assert p.reason_name(p.REJECT_REASONS, 11) == "RISK_POSITION_LIMIT"
    assert p.reason_name(p.CANCEL_REASONS, 1) == "IOC_REMAINDER"
    with pytest.raises(p.ProtocolError):
        p.decode(bytes([p.FILL]) + bytes(5))           # a FILL too short
    with pytest.raises(p.ProtocolError):
        p.FrameReader().feed(struct.pack(">H", 300))    # longer than any frame may be


# ---------------------------------------------------------------------- live features = replay


def market(minutes=3.0, seed=3):
    """A zero-intelligence market as the live trader would receive it: a first connection with a
    frame that cannot be read, then a reconnection whose snapshot repeats trades already seen, and
    later a frame that repeats the previous frame's trades (the exchange may resend a message)."""
    frames = list(zero_intelligence_market(minutes, seed=seed))
    cut = len(frames) // 2
    bad = cut - 800                                                                    # 40 s before the cut
    out = [(t, 1, text) for t, text in frames[:bad]]
    out.append((frames[bad][0], 1, '[{"type": "book", "symbol": 0, "bids": [[1, 2'))   # cut off
    out += [(t, 1, text) for t, text in frames[bad + 1:cut]]
    resent = [m for t, text in frames[cut - 30:cut] for m in json.loads(text) if m["type"] == "trades"]
    t_back = frames[cut][0] + 2 * SECOND                                                # 2 s away
    out.append((t_back, 2, json.dumps(json.loads(frames[0][1]) + resent)))
    later = [(t + 2 * SECOND, 2, text) for t, text in frames[cut + 1:]]
    k = next(k for k in range(900, len(later)) if '"trades"' in later[k - 1][2])
    again = [m for m in json.loads(later[k - 1][2]) if m["type"] == "trades"]
    later[k] = (later[k][0], 2, json.dumps(json.loads(later[k][2]) + again))
    return out + later


def readable(text):
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def live_rows(frames, ticks_per_frame=2, seed=0):
    """Rows from :class:`LiveFeatures` fed frame by frame, with clock ticks in between (when the
    trader wakes up for a grid step and no frame has come), as the live loop does. No tick comes
    between a segment's last frame and the loss that ends it: live, rows sampled there exist, but
    replay cannot know of them (:func:`.report.skew` counts them)."""
    rng = np.random.default_rng(seed)
    feed, rows = LiveFeatures(), []

    def on_grid(g, sampled):
        for symbol, values in sampled:
            rows.append((g, symbol, values))

    for k, (t, connection, text) in enumerate(frames):
        feed.on_frame(t, connection, text, on_grid)
        following = frames[k + 1] if k + 1 < len(frames) else None
        if following is not None and following[1] == connection and readable(following[2]) and readable(text):
            for tick in np.sort(rng.integers(t + 1, following[0], ticks_per_frame)):
                feed.on_clock(int(tick), on_grid)
    return feed, rows


def test_live_features_equal_replay_to_the_last_bit():
    frames = market()
    feed, rows = live_rows(frames)
    session = parse(iter(frames))
    expected = replay(session)
    names = session.symbols
    live = pd.DataFrame([v for _, _, v in rows], columns=[*FEATURES, "mid", "bid", "ask"],
                        index=pd.MultiIndex.from_arrays([pd.to_datetime([g for g, _, _ in rows], unit="ns"),
                                                         [names[s] for _, s, _ in rows]], names=["date", "symbol"]))
    assert session.counts["trades_repeated"] > 0 and session.counts["frames_unreadable"] == 1
    assert feed.counts["trades_repeated"] == session.counts["trades_repeated"]
    assert expected["segment"].nunique() == 3                       # first connection, after the bad frame, second
    assert live.index.equals(expected.index)
    a, b = live.to_numpy(), expected[[*FEATURES, "mid", "bid", "ask"]].to_numpy()
    assert ((a == b) | (np.isnan(a) & np.isnan(b))).all()           # bit for bit, NaN where replay has NaN


def test_without_the_trade_filter_live_and_replay_would_disagree():
    frames = market()
    feed, rows = live_rows(frames, ticks_per_frame=0)
    feed_counts = feed.counts["trades_repeated"]
    assert feed_counts > 0
    unfiltered = LiveFeatures()
    unfiltered.seen = type("Forgetful", (set,), {"add": lambda self, key: None})()   # remembers nothing
    got = []
    for t, connection, text in frames:
        unfiltered.on_frame(t, connection, text, lambda g, sampled: got.extend((g, s, v) for s, v in sampled))
    differs = [i for i, ((g1, s1, v1), (g2, s2, v2)) in enumerate(zip(rows, got))
               if not np.array_equal(np.asarray(v1), np.asarray(v2), equal_nan=True)]
    assert differs                                                  # the repeats would count as new trades


# ---------------------------------------------------------------------- risk


def checker(**limits):
    return RiskManager(RiskLimits(**{"orders_per_second": 1000.0, "burst": 1000, **limits}))


def check(risk, side=1, quantity=10, price=10_010, position=0, buying=0, age=50.0, lag=10.0, in_flight=0, now=0):
    exposure = {0: Exposure(position, buying, 0)}
    return risk.check(now, 0, side, quantity, price, 10_000.0, exposure, {0: 10_000.0}, in_flight, age, lag)


def test_each_pre_trade_limit_refuses_what_it_should():
    assert check(checker()) is None
    assert check(checker(max_order_qty=5)) == "order size"
    assert check(checker(collar_bps=5.0), price=10_010) == "price collar"          # 10 bps from the mid
    assert check(checker(max_position=15), position=10) == "position limit"
    assert check(checker(max_position=15), buying=10) == "position limit"         # orders in flight count
    assert check(checker(max_gross_notional=150_000)) is None
    assert check(checker(max_gross_notional=150_000), position=10) == "gross exposure"
    assert check(checker(stale_ms=250.0), age=300.0) == "stale market data"
    assert check(checker(max_lag_ms=100.0), lag=150.0) == "late decision"
    assert check(checker(max_in_flight=2), in_flight=2) == "orders in flight"
    risk = checker()
    risk.halt(0, "test")
    assert check(risk) == "halted"


def test_getting_out_is_never_blocked_by_a_limit_on_getting_in():
    risk = checker(max_position=5, stale_ms=1.0, max_gross_notional=1)
    risk.halt(0, "test")
    assert check(risk, side=-1, quantity=10, price=9_990, position=10, age=10_000.0) is None
    assert check(risk, side=-1, quantity=11, price=9_990, position=10) == "halted"   # more than held: not an exit


def test_the_order_rate_is_a_token_bucket():
    risk = RiskManager(RiskLimits(orders_per_second=2.0, burst=3))
    sent = [check(risk, now=0) is None for _ in range(5)]
    assert sent == [True, True, True, False, False]
    assert check(risk, now=SECOND // 2) is None                    # half a second refills one
    assert check(risk, now=SECOND // 2) == "order rate"


def test_drawdown_loss_and_rejects_halt_once():
    risk = RiskManager(RiskLimits(max_drawdown=100, max_loss=1_000, max_rejects=2, reject_window_s=10.0))
    assert risk.on_equity(0, 0.0) is None and risk.on_equity(1, 500.0) is None
    assert risk.on_equity(2, 399.0).startswith("drawdown")
    assert risk.on_equity(3, 0.0) is None                          # already halted: reported once
    risk = RiskManager(RiskLimits(max_drawdown=10**9, max_loss=100))
    risk.on_equity(0, 0.0)
    assert risk.on_equity(1, -101.0).startswith("loss")
    risk = RiskManager(RiskLimits(max_rejects=2, reject_window_s=10.0))
    assert [risk.on_reject(k * SECOND) for k in (0, 1)] == [None, None]
    assert risk.on_reject(20 * SECOND) is None                     # the first two have left the window
    assert risk.on_reject(21 * SECOND) is None
    assert risk.on_reject(22 * SECOND).startswith("3 rejects")


# ---------------------------------------------------------------------- the trader


class Constant:
    """Predicts the same move for every row."""

    def __init__(self, bps):
        self.bps = bps

    def __call__(self, grid, symbols, X):
        return np.full(len(symbols), self.bps), np.full(len(symbols), self.bps)


def frame_text(bid, ask, quantity=50, symbol=0, with_symbols=False):
    messages = [{"type": "symbols", "decimals": 2, "symbols": [{"id": 0, "name": "ALPHA"}]}] if with_symbols else []
    messages.append({"type": "book", "symbol": symbol, "bids": [[bid, quantity], [bid - 1, quantity]],
                     "asks": [[ask, quantity], [ask + 1, quantity]]})
    return json.dumps(messages)


def drive(trader, quotes, start=1_800_000_000 * SECOND, every_ms=50):
    """Feeds the trader one frame per ``every_ms`` with the given (bid, ask) quotes in turn."""
    t = start
    for k, (bid, ask) in enumerate(quotes):
        trader.on_frame(t, 1, frame_text(bid, ask, with_symbols=k == 0))
        t += every_ms * MS
    return t


def logged(events, kind):
    return [e for e in events if e["k"] == kind]


def test_the_trader_enters_holds_and_exits_on_paper():
    events = []
    trader = Trader(Constant(30.0), Strategy(size=10, horizon_s=1.0, k=1.0, margin_bps=2.0, allowance_bps=0.0,
                                             extend=False), RiskLimits(), sender=PaperBroker(), log=events.append,
                    warmup_s=1.0)
    drive(trader, [(9_990, 10_010)] * 30 + [(10_090, 10_110)] * 30)     # 20 bps spread; then the mid rises 1%
    orders = logged(events, "order")
    assert [o["why"] for o in orders[:2]] == ["enter", "exit"]
    enter, leave = orders[0], orders[1]
    assert (enter["side"], enter["price"], enter["quantity"]) == (1, 10_010, 10)   # bought at the ask
    assert leave["grid"] - enter["grid"] == SECOND                                  # held for the horizon
    fills = logged(events, "fill")
    assert [f["px"] for f in fills[:2]] == [10_010, 10_090]                         # sold at the bid
    assert fills[1]["cash"] == (10_090 - 10_010) * 10 and fills[1]["pos"] == 0


def test_no_entry_when_the_move_does_not_beat_the_spread():
    for bps, trades in ((21.0, False), (22.0, True)):              # spread 20 bps plus a margin of 2
        events = []
        trader = Trader(Constant(bps), Strategy(k=1.0, margin_bps=2.0), RiskLimits(), sender=PaperBroker(),
                        log=events.append, warmup_s=1.0)
        drive(trader, [(9_990, 10_010)] * 40)
        assert bool(logged(events, "order")) is trades


def test_an_exit_that_misses_is_retried_then_sent_at_market():
    class Stubborn(PaperBroker):                                    # exits at the touch never fill
        def __call__(self, request):
            if request.why == "exit" and request.kind == p.LIMIT:
                return [(request.now, request.now, p.Cancelled(request.id, request.symbol, request.quantity, 1))]
            return super().__call__(request)

    events = []
    trader = Trader(Constant(30.0), Strategy(horizon_s=1.0, exit_tries=3, extend=False), RiskLimits(),
                    sender=Stubborn(), log=events.append, warmup_s=1.0)
    drive(trader, [(9_990, 10_010)] * 60)
    kinds = [(o["why"], o["type"]) for o in logged(events, "order")][:5]
    assert kinds == [("enter", "limit"), ("exit", "limit"), ("exit", "limit"), ("exit", "limit"), ("exit", "market")]


def test_a_stop_loss_closes_a_losing_position_early():
    events = []
    trader = Trader(Constant(30.0), Strategy(horizon_s=60.0, extend=False), RiskLimits(stop_loss_bps=25.0),
                    sender=PaperBroker(), log=events.append, warmup_s=1.0)
    drive(trader, [(9_990, 10_010)] * 30 + [(9_960, 9_980)] * 10 + [(9_970, 9_990)] * 10)
    whys = [o["why"] for o in logged(events, "order")]
    assert whys[:2] == ["enter", "stop"]                            # the mid fell 30 bps below the 10,010 paid


def test_a_drawdown_halts_flattens_and_stops_trading():
    events = []
    limits = RiskLimits(max_drawdown=1_000, max_loss=10**9, stop_loss_bps=10_000.0)
    trader = Trader(Constant(30.0), Strategy(horizon_s=60.0), limits, sender=PaperBroker(), log=events.append,
                    warmup_s=1.0)
    drive(trader, [(9_990, 10_010)] * 30 + [(9_800, 9_820)] * 30)   # 10 shares fall 190 ticks: 1,900 down
    assert trader.risk.halted and trader.risk.halted.startswith("drawdown")
    whys = [o["why"] for o in logged(events, "order")]
    assert whys == ["enter", "flatten"]                            # out at market, and nothing after
    assert trader.flat() and logged(events, "risk")[0]["what"] == "halt"


def test_a_halt_from_outside_the_grid_flattens_at_once():
    """A halt that comes between grid steps (a burst of rejects, a failed disk, a person) gets out
    there and then: not at the next grid step, which never comes if the market data has stopped."""
    events = []
    trader = Trader(Constant(30.0), Strategy(horizon_s=60.0, extend=False), RiskLimits(stop_loss_bps=10_000.0),
                    sender=PaperBroker(), log=events.append, warmup_s=1.0)
    t = drive(trader, [(9_990, 10_010)] * 30)
    assert trader.positions[0].quantity == 10 and [o["why"] for o in logged(events, "order")] == ["enter"]
    trader.halt(t, "a person pressed stop")                       # no frame, no grid step after this
    orders = logged(events, "order")
    assert [(o["why"], o["type"]) for o in orders] == [("enter", "limit"), ("flatten", "market")]
    assert trader.flat() and trader.risk.halted == "a person pressed stop"


def test_stale_data_and_late_decisions_block_entries_but_not_exits():
    events = []
    trader = Trader(Constant(30.0), Strategy(horizon_s=1.0, extend=False), RiskLimits(stale_ms=250.0),
                    sender=PaperBroker(), log=events.append, warmup_s=1.0)
    t = drive(trader, [(9_990, 10_010)] * 22)                      # warm from 1 s: one entry at 1.05 s
    trader.on_clock(t + 2 * SECOND)                                 # the feed goes quiet for 2 s
    rows = logged(events, "row")
    blocked = [r["act"] for r in rows if r["age"] > 250.0]
    assert any(a == "exit" for a in blocked)                       # the exit still went
    assert all(a in ("", "exit", "holding", "waiting") or a == "blocked: stale market data" for a in blocked)
    assert "blocked: stale market data" in blocked


def test_losing_the_market_data_flattens_and_waits_for_a_new_warm_up():
    events = []
    trader = Trader(Constant(30.0), Strategy(horizon_s=60.0), RiskLimits(), sender=PaperBroker(),
                    log=events.append, warmup_s=1.0)
    t = drive(trader, [(9_990, 10_010)] * 30)
    assert trader.positions[0].quantity == 10
    trader.on_gap(t, "test")
    assert trader.flat() and [o["why"] for o in logged(events, "order")] == ["enter", "flatten"]
    trader.on_frame(t + SECOND, 1, frame_text(9_990, 10_010))      # back, same connection: still a new segment
    assert trader.feed.warm_from == t + 2 * SECOND


def test_on_paper_an_oracle_makes_money_and_a_model_that_knows_nothing_never_trades(tmp_path):
    info = simulate(tmp_path, "zi", minutes=6.0, seed=5)
    store = LobStore(tmp_path)
    session = store.load(info.session)
    samples = replay(session)
    future = samples["mid"].groupby(level="symbol").shift(-50)       # the mid 5 s later
    move = ((future - samples["mid"]) / samples["mid"] * 1e4).dropna()

    def run(predictions):
        return paper(store.frames(info.session), LookupPredictor(predictions, 1.0, 0.0),
                     Strategy(k=1.0, margin_bps=0.0, extend=False), RiskLimits(max_drawdown=10**12, max_loss=10**12))

    oracle, anti, nothing = run(move), run(-move), run(move * 0.0)
    assert oracle.stats["entries"] > 20 and oracle.flat()
    assert oracle.cash > 0 > anti.cash
    assert nothing.stats["entries"] == 0 and nothing.cash == 0


# ---------------------------------------------------------------------- the model


def test_a_saved_model_predicts_exactly_what_the_fitted_one_did(tmp_path):
    info = simulate(tmp_path, "zi", minutes=20.0, seed=2)
    session = LobStore(tmp_path).load(info.session)
    samples = replay(session)
    from quantlab.models import WalkForward

    for kind in ("ridge", "lightgbm"):
        model, experiment, labelled = train(session, kind, horizon_s=1.0, walk=WalkForward(every=1500, min_train=4000),
                                            stride=5, samples=samples)
        X = samples[FEATURES].to_numpy(dtype=float)
        before = model.predict(X)
        again = LiveModel.load(model.save(tmp_path / kind)).predict(X)
        assert np.array_equal(before, again)
        assert model.info["out_of_sample"]["ic"] > 0.05            # the book's own mechanics, found again
        rows = np.array([model.predict(x[None, :])[0] for x in X[:50]])
        assert np.array_equal(rows, before[:50])                    # one row at a time, as live, is the same
    slope, intercept = calibrate(pd.Series([1.0, 2.0, 3.0]), pd.Series([2.0, 4.0, 6.0]))
    assert (slope, intercept) == (2.0, 0.0)


def test_a_model_for_other_features_is_refused(tmp_path):
    model = LiveModel("ridge", list(FEATURES), np.zeros(NF), np.ones(NF), 5.0, 1.0, 0.0, coef=np.zeros(NF))
    model.save(tmp_path)
    meta = json.loads((tmp_path / "model.json").read_text())
    meta["fingerprint"] = "something-else"
    (tmp_path / "model.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="other features"):
        LiveModel.load(tmp_path)


# ---------------------------------------------------------------------- the whole loop, over sockets


class FakeExchange:
    """Speaks the order protocol on a local port: logs one client on, fills IOC and market orders
    at their limit (or at ``market_price``) while ``filling`` is set, else cancels them; can drop
    the client; records every order and every trade it made, like the exchange's ledger."""

    def __init__(self, client_id=900):
        self.client_id = client_id
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.filling, self.reject_all, self.market_price = True, False, {}
        self.orders, self.trades = [], []
        self.conn = None
        self.trade_id = 1000
        threading.Thread(target=self._serve, daemon=True).start()

    def _send(self, kind, fmt, *fields):
        body = struct.pack(">B" + fmt[1:], kind, *fields)
        self.conn.sendall(struct.pack(">H", len(body)) + body)

    def _serve(self):
        self.conn, _ = self.server.accept()
        reader = p.FrameReader()
        try:
            while True:
                data = self.conn.recv(4096)
                if not data:
                    return
                for body in reader.feed(data):
                    self._handle(body)
        except OSError:
            return

    def _handle(self, body):
        if body[0] == p.LOGON:
            self._send(p.LOGON_ACK, ">q", struct.unpack(">q", body[1:])[0])
            return
        coid, symbol, side, kind, tif, price, _, quantity = struct.unpack(">qiBBBqqq", body[1:])
        self.orders.append((coid, symbol, side, kind, tif, price, quantity))
        if self.reject_all:
            self._send(p.REJECTED, ">qiB", coid, symbol, 11)
            return
        self._send(p.ACCEPTED, ">qiBBqq", coid, symbol, side, kind, price, quantity)
        if self.filling:
            fill_price = self.market_price.get(symbol, price) if kind == p.MARKET else price
            self.trade_id += 1
            self.trades.append({"symbol": symbol, "trade_id": self.trade_id, "price": fill_price,
                                "quantity": quantity, "side": side, "order": coid})
            self._send(p.FILL, ">qiqBqqB", coid, symbol, self.trade_id, side, fill_price, quantity, 1)
        else:
            self._send(p.CANCELLED, ">qiqB", coid, symbol, quantity, 1)

    def drop(self):
        self.conn.shutdown(socket.SHUT_RDWR)
        self.conn.close()

    def close(self):
        self.server.close()


def test_the_order_session_logs_on_sends_and_reads_replies():
    exchange = FakeExchange(client_id=42)
    session = OrderSession("127.0.0.1", exchange.port, 42).connect()
    wall, perf = session.send(p.encode_new_order(1, 0, p.BUY, p.LIMIT, p.IOC, 10_010, 10))
    replies = session.wait(2.0)
    while len(replies) < 2:
        replies += session.wait(2.0)
    assert [type(m) for _, _, m in replies] == [p.Accepted, p.Fill]
    assert all(r_perf >= perf for _, r_perf, _ in replies)
    exchange.drop()
    end = session.wait(2.0)
    assert isinstance(end[-1][2], Disconnected) and not session.connected
    with pytest.raises(ConnectionError):
        session.send(p.encode_cancel(1, 0))
    session.close()
    exchange.close()


def serve_market(frames, stop):
    """A market data WebSocket that sends each frame at its own pace (50 ms apart)."""
    from websockets.sync.server import serve

    def handler(ws):
        for text in frames:
            if stop.is_set():
                return
            ws.send(text)
            time.sleep(0.05)
        stop.wait()

    server = serve(handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.socket.getsockname()[1]


def test_live_run_end_to_end_records_what_it_saw_and_the_ledger_agrees(tmp_path):
    from quantlab.lob.recorder import Recorder

    texts = [text for _, text in zero_intelligence_market(0.2, seed=9)]
    stop = threading.Event()
    server, ws_port = serve_market(texts, stop)
    exchange = FakeExchange()
    session = OrderSession("127.0.0.1", exchange.port, 900).connect()
    log = EventLog(tmp_path / "run" / "trader")
    trader = Trader(Constant(500.0), Strategy(size=5, horizon_s=0.5, allowance_bps=1.0, extend=False),
                    RiskLimits(max_drawdown=10**12, max_loss=10**12, stale_ms=1_000.0), log=log, warmup_s=1.0)
    ends_at = time.monotonic() + 5.0
    runner = Runner(trader, session, ends_at=ends_at, wind_down_s=1.0, status_every_s=1000.0)
    recorder = Recorder(f"ws://127.0.0.1:{ws_port}", tmp_path, session="run", listener=runner)
    runner.recorder = recorder
    recorder.run(seconds=5.0)
    runner.finish()
    log.close()
    session.close()
    stop.set()
    server.shutdown()
    exchange.close()

    assert trader.flat() and trader.stats["entries"] >= 3
    events = load_events(tmp_path / "run")
    assert len(events["order"]) == len(exchange.orders) == len(events["sent"])
    assert len(events["fill"]) == len(exchange.trades)
    # what the trader saw live, replayed from its own recording, gives the same features
    recorded = LobStore(tmp_path).load("run")
    table = skew(events["row"], replay(recorded, warmup_s=1.0), recorded.symbols)
    assert table["rows_compared"] > 50 and table["values_different"] == 0
    # and every fill it booked is a trade the exchange made, at the same price and size
    ledger = pd.DataFrame(exchange.trades).rename(columns={"quantity": "qty"})
    ledger["side"] = np.where(ledger["side"] == p.BUY, 1, -1)
    result = reconcile(events["fill"], ledger)
    assert result["matched"] == len(exchange.trades) and result["only_ours"] == result["only_ledger"] == 0
    trips = round_trips(events["fill"], events["order"])
    assert len(trips) >= 3 and (trips["quantity"] == 5).all()


def test_a_lost_order_connection_halts_the_trader(tmp_path):
    exchange = FakeExchange()
    session = OrderSession("127.0.0.1", exchange.port, 900).connect()
    events = []
    trader = Trader(Constant(30.0), Strategy(), RiskLimits(), log=events.append, warmup_s=1.0)
    runner = Runner(trader, session, ends_at=time.monotonic() + 60, wind_down_s=1.0, status_every_s=1000.0)
    exchange.drop()
    deadline = time.monotonic() + 5.0
    while session.connected and time.monotonic() < deadline:
        time.sleep(0.01)
    runner.on_idle()
    assert trader.risk.halted.startswith("order connection lost") and runner.stopped
    session.close()
    exchange.close()


def test_rejects_in_a_row_halt_the_trader():
    events = []

    class Rejecting(PaperBroker):
        def __call__(self, request):
            return [(request.now, request.now, p.Rejected(request.id, request.symbol, 11))]

    trader = Trader(Constant(30.0), Strategy(), RiskLimits(max_rejects=3), sender=Rejecting(), log=events.append,
                    warmup_s=1.0)
    drive(trader, [(9_990, 10_010)] * 60)
    assert trader.risk.halted.startswith("4 rejects")
    assert len(logged(events, "order")) == 4                        # and nothing after the halt


# ---------------------------------------------------------------------- keeping the trading thread free


def test_the_background_writer_writes_every_line_and_keeps_the_trading_thread_off_the_disk(tmp_path):
    import gzip

    from quantlab.lob.recorder import BackgroundWriter

    writer = BackgroundWriter(tmp_path, rotate_seconds=2.0, flush_seconds=0.5)
    lines = [f"line {k}\n" for k in range(500)]
    for k, line in enumerate(lines):
        writer.write(line, now=k * 0.01)                   # 5 s of the writer's clock: two rotations
    writer.close()
    assert len(writer.files) == 3 and writer.members >= 6
    written = b"".join(gzip.decompress((tmp_path / name).read_bytes()) for name in writer.files)
    assert written.decode() == "".join(lines)
    assert not list(tmp_path.glob("*.part"))


def full_disk(line, now):
    raise OSError(28, "No space left on device")


def test_a_failed_disk_halts_the_trader_instead_of_trading_unrecorded(tmp_path):
    from quantlab.lob.recorder import WriterError

    log = EventLog(tmp_path / "trader")
    log.writer.raw.write = full_disk                        # the disk fills up under the writer's thread
    deadline = time.monotonic() + 5.0
    while log.failed is None and time.monotonic() < deadline:
        log({"k": "message", "wall": 0, "what": "hello"})
        time.sleep(0.01)
    assert "No space left on device" in log.failed
    with pytest.raises(WriterError):
        log.writer.write("more\n")

    class Quiet:
        connected = True

        def poll(self):
            return []

    trader = Trader(Constant(30.0), Strategy(), RiskLimits(), log=log, warmup_s=1.0)
    runner = Runner(trader, Quiet(), ends_at=time.monotonic() + 60, wind_down_s=1.0, status_every_s=1000.0, log=log)
    runner.on_idle()
    assert trader.risk.halted.startswith("event log failed") and runner.stopped
    log.close()


def test_the_painter_draws_on_its_own_thread_and_refuses_while_busy():
    from quantlab.live.runner import Painter

    release, drawn = threading.Event(), []

    def draw(job):
        release.wait(5.0)
        if job == "bad":
            raise ValueError("no such column")
        drawn.append((job, threading.current_thread().name))

    painter = Painter(draw)
    assert painter.submit("first")
    assert not painter.submit("second")                     # still drawing the first: refused, not queued
    release.set()
    deadline = time.monotonic() + 5.0
    while painter.busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert drawn == [("first", "dashboard")]
    assert painter.submit("bad")
    while painter.busy and time.monotonic() < deadline:
        time.sleep(0.01)
    painter.close()
    timings = list(painter.timings)
    assert [error for _, _, error in timings] == [None, "ValueError('no such column')"]


def test_pauses_are_timed_whatever_their_cause():
    import gc

    from quantlab.live.runner import SLOW_MS, Pauses

    pauses = Pauses()
    try:
        garbage = [[k] for k in range(300_000)]             # enough objects for a full collection to take time
        gc.collect(2)
        del garbage
        found = pauses.drain()
        assert any(what == "gc2" and ms >= 1.0 for _, what, ms, _ in found)

        class Quiet:
            connected = True

            def poll(self):
                return []

        events = []
        trader = Trader(Constant(0.0), Strategy(), RiskLimits(), log=events.append, warmup_s=1.0)
        runner = Runner(trader, Quiet(), ends_at=time.monotonic() + 60, wind_down_s=1.0, status_every_s=1000.0,
                        log=events.append, pauses=pauses)
        runner.wait()
        runner._due = time.perf_counter_ns() - int(50e6)    # the wait should have ended 50 ms ago
        slow_clock = trader.on_clock

        def slow(now):
            until = time.perf_counter() + SLOW_MS * 1.5 / 1e3
            while time.perf_counter() < until:            # not sleep: on Windows it can end a timer tick early
                pass
            slow_clock(now)

        trader.on_clock = slow
        runner.on_idle()
        runner.housekeeping()
        whats = {e["what"]: e["ms"] for e in logged(events, "pause")}
        assert whats["wait overran"] >= 50.0 and whats["idle"] >= SLOW_MS
    finally:
        pauses.close()


def test_the_fine_timer_asks_windows_for_1_ms_and_always_gives_it_back(monkeypatch):
    from quantlab.live import runner as runner_module

    calls = []

    class WinMM:
        def timeBeginPeriod(self, ms):
            calls.append(("begin", ms))

        def timeEndPeriod(self, ms):
            calls.append(("end", ms))

    monkeypatch.setattr(runner_module.sys, "platform", "win32")
    monkeypatch.setattr(runner_module.ctypes, "WinDLL", lambda name: WinMM(), raising=False)
    with pytest.raises(KeyboardInterrupt):
        with runner_module.fine_timer():
            assert calls == [("begin", 1)]
            raise KeyboardInterrupt
    assert calls == [("begin", 1), ("end", 1)]
    monkeypatch.setattr(runner_module.sys, "platform", "linux")
    with runner_module.fine_timer():
        pass
    assert len(calls) == 2


def test_the_run_command_draws_its_dashboard_off_the_trading_thread_and_cleans_up(tmp_path):
    import gc
    import sys

    model = LiveModel("ridge", list(FEATURES), np.zeros(len(FEATURES)), np.ones(len(FEATURES)), 5.0, 1.0, 0.0,
                      {"horizon_s": 1.0, "model": "zero", "session": "none", "out_of_sample": {"ic": 0.0}},
                      coef=np.zeros(len(FEATURES)), bias=0.0)
    model.save(tmp_path / "live" / "models" / "zero")
    stop = threading.Event()
    server, ws_port = serve_market([text for _, text in zero_intelligence_market(0.2, seed=9)], stop)
    exchange = FakeExchange()
    switch = sys.getswitchinterval()
    try:
        code = cli.main(["--data", str(tmp_path), "live", "run", "zero", "--minutes", "0.12", "--port",
                         str(exchange.port), "--url", f"ws://127.0.0.1:{ws_port}", "--api", "http://127.0.0.1:9"])
    finally:
        stop.set()
        server.shutdown()
        exchange.close()
    assert code == 0
    run = next(f for f in (tmp_path / "live").iterdir() if f.name != "models")
    page = (run / "dashboard.html").read_text(encoding="utf-8")
    assert "Live trading" in page and "finished" in page                     # the final page, drawn at the end
    events = load_events(run)
    assert len(events["refresh"]) >= 1 and events["refresh"]["error"].isna().all()   # drawn on the painter's thread
    assert not any("dashboard" in str(m) for m in events["message"].get("what", []))
    assert gc.get_freeze_count() == 0 and sys.getswitchinterval() == switch    # the process is left as it was


def test_a_report_on_a_run_that_ended_within_its_warm_up_says_so(tmp_path, capsys):
    """A run shorter than the 30 s warm-up logs no feature rows, and its report once failed on them."""
    model = LiveModel("ridge", list(FEATURES), np.zeros(len(FEATURES)), np.ones(len(FEATURES)), 5.0, 1.0, 0.0,
                      {"horizon_s": 1.0, "model": "zero", "session": "none", "out_of_sample": {"ic": 0.0}},
                      coef=np.zeros(len(FEATURES)), bias=0.0)
    model.save(tmp_path / "live" / "models" / "zero")
    stop = threading.Event()
    server, ws_port = serve_market([text for _, text in zero_intelligence_market(0.2, seed=9)], stop)
    exchange = FakeExchange()
    try:
        assert cli.main(["--data", str(tmp_path), "live", "run", "zero", "--minutes", "0.12", "--port",
                         str(exchange.port), "--url", f"ws://127.0.0.1:{ws_port}", "--api", "http://127.0.0.1:9"]) == 0
    finally:
        stop.set()
        server.shutdown()
        exchange.close()
    run = next(f for f in (tmp_path / "live").iterdir() if f.name != "models")
    capsys.readouterr()
    assert cli.main(["--data", str(tmp_path), "live", "report", run.name]) == 1
    assert "warm-up" in capsys.readouterr().err


def test_paper_on_the_training_hour_needs_the_models_walk_forward_record(tmp_path):
    """The model in models/lightgbm-5s comes without its walk-forward record. On a machine that has its
    training recording all the same (mine), the report must leave that paper run out, not fail."""
    from quantlab.live.commands import training_record

    (tmp_path / "lob" / "20990101-000000").mkdir(parents=True)
    (tmp_path / "lob" / "20990101-000000" / "session.json").write_text("{}")
    model = tmp_path / "models" / "lightgbm-5s"
    model.mkdir(parents=True)
    info = {"model": {"folder": str(model), "session": "20990101-000000"}}
    assert training_record(info, tmp_path) is None                         # its recording, but no record
    (model / "walk_forward").mkdir()
    assert training_record(info, tmp_path) == model / "walk_forward"        # both
    info["model"]["session"] = "20990102-000000"
    assert training_record(info, tmp_path) is None                         # its record, but no recording


def test_the_lag_curve_reads_the_tail_and_a_quiet_feed_points_at_the_exchange():
    from quantlab.live.report import feed_quiet, lag_curve

    lag = np.r_[np.full(9_990, 1.0), np.full(9, 30.0), 800.0]               # one step in ten thousand: 800 ms
    rows = pd.DataFrame({"t": np.arange(len(lag)) * 100 * MS, "lag": lag, "age": 20.0})
    curve = lag_curve(rows)
    assert curve["share_later"].iloc[0] == 1.0 and curve["share_later"].iloc[-1] == pytest.approx(1e-4)
    assert curve["lag_ms"].iloc[0] == 1.0 and curve["lag_ms"].iloc[-1] == 800.0
    assert curve["lag_ms"].is_monotonic_increasing
    # the feed goes quiet for 600 ms from step 50: an order sent then waits as long for its answer
    rows.loc[50:56, "age"] = 20.0 + np.arange(7) * 100.0
    orders = pd.DataFrame({"sent_wall": [49.5 * 100 * MS, 10.5 * 100 * MS], "ack_us": [620_000.0, 700.0]})
    quiet = feed_quiet(orders, rows)
    assert quiet[0] == 620.0 and quiet[1] == 20.0
