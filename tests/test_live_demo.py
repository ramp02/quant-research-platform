"""Stage 7: ``quantlab live demo`` runs its steps in order and leaves nothing running. The real
exchange needs Java and a built jar, so stand-ins play the exchange, the bots and the trader."""

from __future__ import annotations

import socket
import sys

import numpy as np

from quantlab import cli
from quantlab.live import demo
from quantlab.lob.features import FEATURES
from quantlab.live.model import LiveModel

# listens on its ports as the exchange does, and writes a journal and a ledger
EXCHANGE = """
import pathlib, socket, sys, time
folder = pathlib.Path(sys.argv[1])
(folder / "journal").mkdir(parents=True, exist_ok=True)
(folder / "journal" / "00000000.seg").write_bytes(bytes(1024))
(folder / "ledger.db").write_bytes(b"ledger")
servers = []
for port in sys.argv[2:]:
    server = socket.socket()
    server.bind(("127.0.0.1", int(port)))
    server.listen()
    servers.append(server)
print("exchange up", flush=True)
time.sleep(600)
"""

# trades until stopped; says it started, and holds a port so a test can tell it is still running
BOTS = """
import pathlib, socket, sys, time
pathlib.Path(sys.argv[1]).write_text("started")
server = socket.socket()
server.bind(("127.0.0.1", int(sys.argv[2])))
server.listen()
time.sleep(600)
"""

# starts a run as quantlab live run does (run.json, then the dashboard) and ends with the given code
TRADER = """
import pathlib, sys
run = pathlib.Path(sys.argv[1]) / "20991231-235959"
run.mkdir(parents=True)
(run / "run.json").write_text("{}")
(run / "dashboard.html").write_text("<html></html>")
sys.exit(int(sys.argv[2]))
"""

# notes which run it was asked to report on
REPORT = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])"

# runs a program as its child and waits for it, as Oracle's java.exe launcher does on Windows;
# launchers elsewhere replace themselves with the program they run
LAUNCHER = """
import os, subprocess, sys
if os.name == "nt":
    sys.exit(subprocess.call(sys.argv[1:]))
os.execv(sys.argv[1], sys.argv[1:])
"""


def free_ports(n: int) -> list[int]:
    sockets = [socket.socket() for _ in range(n)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


def stand_ins(tmp_path, trader_exit: int = 0, exchange: list[str] | None = None) -> tuple[demo.Plan, int]:
    order, web, bots = free_ports(3)
    folder = tmp_path / "demo" / "20991231-235950"
    plan = demo.Plan(
        exchange=exchange or [sys.executable, "-c", EXCHANGE, str(folder), str(order), str(web)],
        bots=[sys.executable, "-c", BOTS, str(tmp_path / "bots-started"), str(bots)],
        trader=[sys.executable, "-c", TRADER, str(tmp_path / "live"), str(trader_exit)],
        report=[sys.executable, "-c", REPORT, str(tmp_path / "reported")],
        folder=folder, live=tmp_path / "live", ports=(order, web), market_s=0.5, start_s=30, open_browser=False)
    return plan, bots


def test_the_demo_runs_its_steps_in_order_and_leaves_nothing_running(tmp_path):
    plan, bots_port = stand_ins(tmp_path)
    assert demo.run(plan) == 0
    assert (tmp_path / "reported").read_text() == "20991231-235959"         # the report is on the trader's run
    assert not any(demo.listening(port) for port in (*plan.ports, bots_port))   # the exchange and bots stopped
    assert not plan.journal.exists() and plan.ledger.exists()             # the journal deleted, the ledger kept
    assert "exchange up" in (plan.folder / "exchange.log").read_text()


def test_an_exchange_behind_a_launcher_is_stopped_too(tmp_path):
    """On Windows the java command can be a launcher that runs the real Java as its child: the
    demo once stopped only the launcher, and the exchange went on running after it."""
    plan, _ = stand_ins(tmp_path)
    plan.exchange = [sys.executable, "-c", LAUNCHER, *plan.exchange]
    assert demo.run(plan) == 0
    assert not any(demo.listening(port) for port in plan.ports)
    assert not plan.journal.exists()


def test_a_failed_run_is_still_reported_and_fails_the_demo(tmp_path):
    plan, _ = stand_ins(tmp_path, trader_exit=1)
    assert demo.run(plan) == 1
    assert (tmp_path / "reported").read_text() == "20991231-235959"


def test_the_journal_stays_when_asked(tmp_path):
    plan, _ = stand_ins(tmp_path)
    plan.keep_journal = True
    assert demo.run(plan) == 0
    assert (plan.journal / "00000000.seg").exists()


def test_an_exchange_that_does_not_start_stops_the_demo_and_shows_its_log(tmp_path, capsys):
    plan, _ = stand_ins(tmp_path, exchange=[sys.executable, "-c", "print('no Java here'); raise SystemExit(3)"])
    assert demo.run(plan) == 2
    assert "no Java here" in capsys.readouterr().err                    # the end of the exchange's log
    assert not (tmp_path / "bots-started").exists() and not (tmp_path / "live").exists()


def test_the_demo_will_not_start_beside_a_running_exchange(tmp_path, capsys):
    plan, _ = stand_ins(tmp_path)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", plan.ports[0]))
        taken.listen()
        assert demo.run(plan) == 2
    assert "in use" in capsys.readouterr().err
    assert not (plan.folder / "exchange.log").exists()                    # the exchange was never started


def test_the_demo_says_what_is_missing(tmp_path, capsys):
    code = cli.main(["--data", str(tmp_path), "live", "demo", "--exchange", str(tmp_path / "nowhere"),
                     "--model", str(tmp_path / "no-model"), "--minutes", "0.5"])
    err = capsys.readouterr().err
    assert code == 2 and "mvnw package" in err and "run_bots.py" in err and "No model" in err
    assert "at least 1 minute" in err                                     # a run would end within its warm-up


def test_the_real_plan_runs_the_jar_the_bots_and_this_package(tmp_path):
    plan = demo.plan(tmp_path / "exchange", tmp_path / "data", 3, tmp_path / "model", seed=5)
    assert plan.exchange[:2] == ["java", "-jar"] and plan.exchange[2].endswith("exchange-server.jar")
    assert plan.exchange[3:] == ["9000", str(plan.journal), "8080", str(plan.ledger)]
    assert plan.bots[-4:] == ["--seconds", "240", "--seed", "5"]     # a minute longer than the trader
    assert plan.trader[1:3] == ["-m", "quantlab"] and plan.trader[-4:] == ["--minutes", "3", "--ledger", str(plan.ledger)]
    assert plan.report[-2:] == ["--ledger", str(plan.ledger)] and plan.live == (tmp_path / "data" / "live").resolve()


def test_the_shipped_model_loads_and_predicts():
    """It must keep working as the code changes: a change to the features would make the trader
    refuse it (its fingerprint), and this test says so first."""
    model = LiveModel.load(demo.MODEL)
    assert model.kind == "lightgbm" and model.booster.num_trees() == 188
    assert np.all(np.isfinite(model.predict(np.zeros((3, len(FEATURES))))))
