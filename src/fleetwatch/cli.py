"""FleetWatch CLI.

Commands:
  simulate   run the synthetic cluster and print raw telemetry (optionally inject a fault)
  scan       one-shot health report; non-zero exit if any node is unhealthy
  watch      continuous scan loop
  serve      start the Prometheus /metrics exporter (drives it from the simulator)
  cordon     mark a node drained in the local state file
  uncordon   reverse a cordon
  status     show cordoned nodes

Telemetry source: because no real GPU cluster is available, every command reads
from the built-in fault-injecting SIMULATOR (clearly labeled). In a real
deployment the simulator would be swapped for a DCGM/nvidia-smi collector that
produces the same `FleetSnapshot` objects; nothing else changes.
"""

from __future__ import annotations

import sys
import time
from typing import Optional

import typer

from .detect import DetectionConfig, DetectionEngine
from .exporter import FleetExporter
from .render import render_report
from .simulator import FAULTS, ClusterSimulator
from .state import StateStore

app = typer.Typer(
    add_completion=False,
    help="FleetWatch — catch stragglers, ECC/SDC, thermal throttling and NVLink "
         "degradation before they poison a long distributed-training run.",
    no_args_is_help=True,
)

# Reusable option definitions.
NODES_OPT = typer.Option(8, "--nodes", "-n", min=1, help="Number of nodes to simulate.")
SEED_OPT = typer.Option(None, "--seed", help="RNG seed for reproducible telemetry.")
INJECT_OPT = typer.Option(
    None, "--inject", "-i",
    help=f"Inject a fault: one of {', '.join(FAULTS)}.")
TARGET_OPT = typer.Option(
    None, "--target", "-t",
    help="Node id to inject the fault onto (default: a middle node).")


def _validate_inject(inject: Optional[str]) -> Optional[str]:
    if inject is not None and inject not in FAULTS:
        typer.secho(f"error: unknown fault '{inject}'. choose from {', '.join(FAULTS)}",
                    fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    return inject


def _make_engine() -> DetectionEngine:
    store = StateStore()
    return DetectionEngine(DetectionConfig(), cordoned=store.cordoned_nodes())


def _sim_banner(sim: ClusterSimulator) -> None:
    msg = f"[SIMULATOR] synthetic fleet of {sim.n_nodes} nodes"
    if sim.inject:
        msg += f"  |  injecting '{sim.inject}' fault on {sim.target}"
    typer.secho(msg, fg=typer.colors.BLUE, err=True)


@app.command()
def simulate(
    nodes: int = NODES_OPT,
    seed: Optional[int] = SEED_OPT,
    inject: Optional[str] = INJECT_OPT,
    target: Optional[str] = TARGET_OPT,
    ticks: int = typer.Option(1, "--ticks", help="How many telemetry samples to print."),
):
    """Run the synthetic cluster and print raw per-node telemetry."""
    _validate_inject(inject)
    sim = ClusterSimulator(n_nodes=nodes, seed=seed, inject=inject, target=target)
    _sim_banner(sim)
    for _ in range(ticks):
        snap = sim.snapshot()
        typer.echo(f"\nsnapshot @ {time.strftime('%H:%M:%S', time.localtime(snap.ts))}")
        typer.echo(
            f"{'node':<14} {'util%':>6} {'mem':>6} {'temp':>6} {'clk':>6} "
            f"{'ecc_c':>6} {'ecc_u':>6} {'nvlink':>7} {'step_ms':>8}")
        for n in snap.nodes:
            flag = "  <-- injected" if (inject and n.node_id == sim.target) else ""
            typer.echo(
                f"{n.node_id:<14} {n.gpu_util_pct:>6.1f} {n.mem_used_gb:>6.1f} "
                f"{n.temp_c:>6.1f} {n.sm_clock_mhz:>6.0f} {n.ecc_correctable:>6d} "
                f"{n.ecc_uncorrectable:>6d} {n.nvlink_gbps:>7.1f} {n.step_time_ms:>8.1f}{flag}")
        if ticks > 1:
            time.sleep(0.2)


@app.command()
def scan(
    nodes: int = NODES_OPT,
    seed: Optional[int] = SEED_OPT,
    inject: Optional[str] = INJECT_OPT,
    target: Optional[str] = TARGET_OPT,
):
    """One-shot health report. Exits non-zero if any node is unhealthy."""
    _validate_inject(inject)
    sim = ClusterSimulator(n_nodes=nodes, seed=seed, inject=inject, target=target)
    _sim_banner(sim)
    snap = sim.snapshot()
    report = _make_engine().evaluate(snap)
    typer.echo(render_report(report))
    if not report.healthy:
        raise typer.Exit(code=1)


@app.command()
def watch(
    nodes: int = NODES_OPT,
    seed: Optional[int] = SEED_OPT,
    inject: Optional[str] = INJECT_OPT,
    target: Optional[str] = TARGET_OPT,
    interval: float = typer.Option(2.0, "--interval", help="Seconds between scans."),
    iterations: int = typer.Option(
        0, "--iterations", help="Stop after N scans (0 = run forever)."),
):
    """Continuously scan the fleet, re-rendering the report each interval."""
    _validate_inject(inject)
    sim = ClusterSimulator(n_nodes=nodes, seed=seed, inject=inject, target=target)
    engine = _make_engine()
    i = 0
    try:
        while True:
            i += 1
            snap = sim.snapshot()
            report = engine.evaluate(snap)
            # Re-read cordon state each loop so cordons take effect live.
            engine.cordoned = StateStore().cordoned_nodes()
            typer.echo("\033[2J\033[H", nl=False)  # clear screen
            _sim_banner(sim)
            typer.echo(f"scan #{i}  @ {time.strftime('%H:%M:%S')}")
            typer.echo(render_report(report))
            if iterations and i >= iterations:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.secho("\nstopped.", fg=typer.colors.BLUE, err=True)


@app.command()
def serve(
    port: int = typer.Option(9477, "--port", "-p", help="Port for the /metrics endpoint."),
    nodes: int = NODES_OPT,
    seed: Optional[int] = SEED_OPT,
    inject: Optional[str] = INJECT_OPT,
    target: Optional[str] = TARGET_OPT,
    interval: float = typer.Option(2.0, "--interval", help="Seconds between metric refreshes."),
    iterations: int = typer.Option(
        0, "--iterations", help="Stop after N refreshes (0 = run forever). For testing."),
):
    """Start the Prometheus exporter and continuously refresh it from the simulator."""
    _validate_inject(inject)
    sim = ClusterSimulator(n_nodes=nodes, seed=seed, inject=inject, target=target)
    engine = _make_engine()
    exporter = FleetExporter()
    exporter.start_http(port)
    typer.secho(f"[SIMULATOR] FleetWatch exporter on http://localhost:{port}/metrics",
                fg=typer.colors.BLUE, err=True)
    if inject:
        typer.secho(f"  injecting '{inject}' on {sim.target}", fg=typer.colors.BLUE, err=True)
    i = 0
    try:
        while True:
            i += 1
            snap = sim.snapshot()
            engine.cordoned = StateStore().cordoned_nodes()
            report = engine.evaluate(snap)
            exporter.update(snap, report)
            bad = len(report.unhealthy_nodes())
            typer.secho(
                f"refresh #{i}: {len(report.nodes)} nodes, {bad} unhealthy",
                fg=(typer.colors.RED if bad else typer.colors.GREEN), err=True)
            if iterations and i >= iterations:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        typer.secho("\nstopped.", fg=typer.colors.BLUE, err=True)


@app.command()
def cordon(
    node: str = typer.Argument(..., help="Node id to cordon/drain."),
    reason: str = typer.Option("", "--reason", "-r", help="Why the node is being drained."),
):
    """Mark a node drained so the scheduler stops placing ranks on it."""
    store = StateStore()
    changed = store.cordon(node, reason=reason)
    if changed:
        typer.secho(f"cordoned {node}" + (f" ({reason})" if reason else ""),
                    fg=typer.colors.CYAN)
    else:
        typer.secho(f"{node} was already cordoned", fg=typer.colors.YELLOW)


@app.command()
def uncordon(node: str = typer.Argument(..., help="Node id to return to service.")):
    """Return a previously cordoned node to service."""
    store = StateStore()
    changed = store.uncordon(node)
    if changed:
        typer.secho(f"uncordoned {node}", fg=typer.colors.GREEN)
    else:
        typer.secho(f"{node} was not cordoned", fg=typer.colors.YELLOW)


@app.command()
def status():
    """Show which nodes are currently cordoned."""
    info = StateStore().cordon_info()
    if not info:
        typer.echo("no nodes cordoned.")
        return
    typer.secho("cordoned nodes:", bold=True)
    for node, meta in sorted(info.items()):
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(meta.get("ts", 0)))
        reason = meta.get("reason") or "(no reason given)"
        typer.echo(f"  {node:<16} {when}  {reason}")


def main():  # console_scripts fallback / `python -m fleetwatch`
    app()


if __name__ == "__main__":
    main()
