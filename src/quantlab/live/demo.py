"""``quantlab live demo``: the exchange, its trading bots and the live trader on this machine, for
a few minutes.

    quantlab live demo --exchange ../low-latency-exchange --minutes 5

1. Starts the exchange from its built jar, on a fresh journal and ledger in ``DATA/demo/<time>``.
2. Starts its 12 trading bots and gives them a few seconds to make a market.
3. Runs ``quantlab live run`` with the model in ``models/lightgbm-5s`` (or ``--model``) and opens
   its dashboard, a file that redraws itself every 5 seconds, in the browser.
4. Stops the bots, writes the report (``quantlab live report``), stops the exchange and deletes its
   journal, whose segments are reserved at 64 MB each. The ledger stays, with the logs.

Each part runs as its own process, and whatever happens, none is left running at the end.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path

ORDER_PORT, WEB_PORT = 9000, 8080
MODEL = Path(__file__).resolve().parents[3] / "models" / "lightgbm-5s"    # in a clone of the repository


@dataclass
class Plan:
    """The commands a demo runs and where their files go. :func:`plan` makes the real one; the
    tests run the same steps with stand-ins for the exchange, the bots and the trader."""

    exchange: list[str]
    bots: list[str]
    trader: list[str]
    report: list[str]                    # the run's name is added at the end
    folder: Path                         # the exchange's journal and ledger, and the logs
    live: Path                           # DATA/live, where the trader writes its run
    ports: tuple[int, ...] = (ORDER_PORT, WEB_PORT)
    market_s: float = 5.0                # for the bots to make a market before the trader starts
    start_s: float = 60.0                # for the exchange to open its ports
    open_browser: bool = True
    keep_journal: bool = False

    @property
    def journal(self) -> Path:
        return self.folder / "journal"

    @property
    def ledger(self) -> Path:
        return self.folder / "ledger.db"


def problems(exchange: Path, model: Path) -> list[str]:
    """What is missing before a demo can start, as sentences that say how to fix it."""
    found = []
    if not (exchange / "target" / "exchange-server.jar").exists():
        found.append(f"No {exchange / 'target' / 'exchange-server.jar'}: build the exchange first, in {exchange}, "
                     "with ./mvnw package -DskipTests (mvnw.cmd on Windows)")
    if not (exchange / "bots" / "run_bots.py").exists():
        found.append(f"No {exchange / 'bots' / 'run_bots.py'}: --exchange should be a clone of low-latency-exchange")
    if shutil.which("java") is None:
        found.append("No java command: the exchange needs Java 21 or later")
    if not (model / "model.json").exists():
        found.append(f"No model in {model}: pass --model with a folder that quantlab live train wrote")
    return found


def plan(exchange: Path, data: Path, minutes: float, model: Path, seed: int = 11, open_browser: bool = True,
         keep_journal: bool = False) -> Plan:
    """The real demo: the exchange's jar and bots from ``exchange``, the trader from this package."""
    exchange, data, model = exchange.resolve(), data.resolve(), model.resolve()
    folder = data / "demo" / time.strftime("%Y%m%d-%H%M%S")
    ledger = folder / "ledger.db"
    quantlab = [sys.executable, "-m", "quantlab", "--data", str(data)]
    bots_s = minutes * 60 + 60           # still trading while the trader winds down; stopped when it is done
    return Plan(
        exchange=["java", "-jar", str(exchange / "target" / "exchange-server.jar"), str(ORDER_PORT),
                  str(folder / "journal"), str(WEB_PORT), str(ledger)],
        bots=[sys.executable, str(exchange / "bots" / "run_bots.py"), "--seconds", f"{bots_s:g}", "--seed", str(seed)],
        trader=quantlab + ["live", "run", str(model), "--minutes", f"{minutes:g}", "--ledger", str(ledger)],
        report=quantlab + ["live", "report", "--ledger", str(ledger)],
        folder=folder, live=data / "live", open_browser=open_browser, keep_journal=keep_journal)


def run(plan: Plan) -> int:
    """Runs a demo. Returns the trader's exit code if it failed, else the report's; 2 if the
    exchange or the bots could not start; 130 if interrupted."""
    busy = [port for port in plan.ports if listening(port)]
    if busy:
        print(f"Port {', '.join(map(str, busy))} is in use: is an exchange already running? Stop it first.",
              file=sys.stderr)
        return 2
    plan.folder.mkdir(parents=True, exist_ok=True)
    logs = {name: open(plan.folder / f"{name}.log", "w", encoding="utf-8") for name in ("exchange", "bots")}
    exchange = bots = trader = None
    try:
        exchange = subprocess.Popen(plan.exchange, stdout=logs["exchange"], stderr=subprocess.STDOUT)
        if not wait_for_ports(exchange, plan.ports, plan.start_s):
            _failed("The exchange did not start", plan.folder / "exchange.log", logs["exchange"])
            return 2
        print(f"Exchange: running, with its journal and ledger in {plan.folder}", flush=True)
        bots = subprocess.Popen(plan.bots, stdout=logs["bots"], stderr=subprocess.STDOUT)
        time.sleep(plan.market_s)
        if bots.poll() is not None:
            _failed(f"The bots stopped (exit code {bots.returncode})", plan.folder / "bots.log", logs["bots"])
            return 2
        print("Bots: trading", flush=True)
        before = runs(plan.live)
        trader = subprocess.Popen(plan.trader)
        threading.Thread(target=_open_dashboard, args=(plan, before, trader), daemon=True).start()
        code = trader.wait()
        stop(bots)
        name = newest(plan.live, before)
        if name is None:
            print("The trader did not start a run.", file=sys.stderr)
            return code or 1
        report = subprocess.run(plan.report + [name]).returncode
        print(f"Done. The run is in {plan.live / name}, the exchange's ledger and logs in {plan.folder}", flush=True)
        return code or report
    except KeyboardInterrupt:
        print("Interrupted: stopping the trader (it ends flat on its own), the bots and the exchange", flush=True)
        stop(trader, grace_s=30)
        return 130
    finally:
        stop(bots)
        stop(exchange)
        for log in logs.values():
            log.close()
        if exchange is not None:
            busy = wait_for_free(plan.ports)
            if busy:
                print(f"Port {', '.join(map(str, busy))} is still in use after the demo stopped its exchange: a java "
                      "process may still be running. Stop it before the next demo.", file=sys.stderr)
        if not plan.keep_journal and not delete(plan.journal):
            print(f"Could not delete the exchange's journal, {plan.journal}: delete it by hand (its segments "
                  "take 64 MB each).", file=sys.stderr)


def listening(port: int, host: str = "127.0.0.1") -> bool:
    """Whether something accepts connections on this machine's ``port``."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def wait_for_ports(process: subprocess.Popen, ports, seconds: float) -> bool:
    """Waits until every port accepts connections; False if the process exits or time runs out."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        if all(listening(port) for port in ports):
            return True
        time.sleep(0.2)
    return False


def stop(process: subprocess.Popen | None, grace_s: float = 0.0) -> None:
    """Stops a process and whatever it started, if it is still running: after ``grace_s`` seconds
    to end by itself, it is asked to stop, then killed.

    On Windows the ``java`` command is often a launcher (Oracle's javapath, a package manager's
    shim) that runs the real Java as its child and waits for it, and a stopped launcher leaves its
    child running: there the whole tree is ended, with ``taskkill /T``. Elsewhere a launcher
    replaces itself with the program it runs (exec), so ``terminate`` reaches the program."""
    if process is None or process.poll() is not None:
        return
    try:
        process.wait(grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.terminate()
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(10)


def wait_for_free(ports, seconds: float = 10.0) -> list[int]:
    """Waits until nothing listens on ``ports``; the ones still in use when time runs out."""
    deadline = time.monotonic() + seconds
    while True:
        busy = [port for port in ports if listening(port)]
        if not busy or time.monotonic() > deadline:
            return busy
        time.sleep(0.2)


def delete(folder: Path, seconds: float = 10.0) -> bool:
    """Deletes a folder, trying again for a while if a process that has just been stopped still
    holds its files (Windows lets go of them only once the process has fully ended)."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            shutil.rmtree(folder)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.5)


def runs(live: Path) -> set[str]:
    """The runs in ``DATA/live``: folders with a run.json."""
    return {p.name for p in live.iterdir() if (p / "run.json").exists()} if live.exists() else set()


def newest(live: Path, before: set[str]) -> str | None:
    """The newest run that was not there ``before`` (run names are their start times)."""
    started = sorted(runs(live) - before)
    return started[-1] if started else None


def tail(path: Path, lines: int = 20) -> str:
    text = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
    return "\n".join(text[-lines:])


def _failed(what: str, log_path: Path, log) -> None:
    log.flush()
    print(f"{what}. The end of its log, {log_path}:", file=sys.stderr)
    print(tail(log_path), file=sys.stderr)


def _open_dashboard(plan: Plan, before: set[str], trader: subprocess.Popen) -> None:
    """Opens the run's dashboard once the trader has drawn it for the first time."""
    while trader.poll() is None:
        name = newest(plan.live, before)
        if name is not None and (plan.live / name / "dashboard.html").exists():
            if plan.open_browser:
                webbrowser.open((plan.live / name / "dashboard.html").resolve().as_uri())
            return
        time.sleep(0.5)
