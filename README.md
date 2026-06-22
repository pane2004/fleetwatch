# FleetWatch

**Catch the silent killers of long distributed-training runs — stragglers, ECC / silent-data-corruption, thermal throttling, and NVLink degradation — before one bad node poisons a weeks-long run.**

FleetWatch is a small Python library + CLI that watches an AI-accelerator
training cluster's node fleet, runs four real detectors over the per-node
telemetry, exposes everything as Prometheus metrics (with a Grafana dashboard),
and can `cordon` an unhealthy node so the scheduler stops placing training ranks
on it. Because I don't have a GPU cluster on my laptop, it ships with a
**fault-injecting cluster simulator** so the whole thing runs end-to-end with one
command and no hardware.

---

## Why I built this (and why it's aimed at Tesla AI HW Infra)

Tesla trains FSD/Optimus nets on Dojo + tens of thousands of H100/H200s
("Cortex"). On a synchronous data-parallel run, the cluster is only as fast as
its slowest participant and only as correct as its flakiest bit of memory:

- **One straggler stalls every step.** All-reduce is a barrier — if one node's
  step time balloons, all the others sit idle waiting for it, every single step.
- **One silent bit-flip can destroy the whole run.** Tesla has publicly
  described building a *"Stress tool"* that hunts silent-data-corruption / bad
  cores across million-core clusters *without taking them offline*, precisely
  because a single silent data error can wreck a weeks-long training job.
- **Thermal throttling and interconnect degradation** are the other two classic
  enemies: a hot node drops its clocks and *becomes* a straggler; a degraded
  NVLink turns gradient all-reduce into a bottleneck.

The role is "developing Python libraries to automate, monitor, measure, and
troubleshoot workflows on AI hardware infrastructure ... tools for
infrastructure, automation, observability, and reporting." FleetWatch is a
direct, miniature take on exactly that: a Python observability tool that
proactively flags the four canonical failure modes and lets an operator drain a
bad node *before* it impacts a user's run. The Prometheus/Grafana stack here is
the open-source analog of the Datadog observability pipelines I've built before.

---

## What it actually detects

| Detector | Signal | Logic |
|---|---|---|
| **Straggler** | `step_time_ms` | Robust outlier test across the fleet: **median + MAD-based z-score** (median absolute deviation). Unlike mean/stddev, MAD isn't dragged around by the very outlier we're hunting. A node is flagged only if it's *both* a statistical outlier *and* materially slower than the fleet median (so jitter doesn't false-positive). |
| **ECC / SDC** | `ecc_uncorrectable`, `ecc_correctable` | **Any** uncorrectable ECC error → CRITICAL (silent-data-corruption risk, drain now). A high count of correctable errors → WARN ("memory is degrading, watch it"). |
| **Thermal** | `temp_c`, `throttle_thermal`, `sm_clock_mhz` | Hardware throttle flag or temp past the critical threshold → CRITICAL; into the warn band → WARN. |
| **Interconnect** | `nvlink_gbps` | Measured bandwidth below a fraction of the fleet's healthy median → WARN/CRITICAL. |

The detection logic is **real and unit-tested** — see `tests/test_detect.py`.
Each injected fault trips exactly the right detector on exactly the right node,
and a clean fleet trips nothing (24 tests).

> The telemetry source is a clearly-labeled **SIMULATOR**, not real hardware. In
> a real deployment you'd swap it for a DCGM / `nvidia-smi` collector that emits
> the same `FleetSnapshot` objects — nothing else in the pipeline changes.

---

## Stack

- **Python 3.9+**, packaged with `pyproject.toml` (real `fleetwatch` console
  command after `pip install -e .`).
- **Typer** for the CLI, **`prometheus_client`** for the `/metrics` exporter.
- **numpy is optional** — the robust-statistics math falls back to the stdlib
  `statistics` module, so install is frictionless. Identical results either way.
- **pytest** for tests.
- **Dockerfile** + optional **docker-compose** wiring FleetWatch → Prometheus →
  Grafana, plus a ready-to-import Grafana dashboard JSON.

---

## Quickstart

```bash
# from the repo root: applications/tesla-aihw-infra-intern/fleetwatch
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # installs fleetwatch + pytest

pytest                          # 24 passing tests

# Inject a straggler and watch FleetWatch flag exactly that node:
fleetwatch simulate --inject straggler --seed 7   # raw per-node telemetry
fleetwatch scan     --inject straggler --seed 7   # health report; exits 1 if unhealthy
echo "exit code: $?"                              # -> 1
```

`fleetwatch scan` prints a clean per-node grid (one column per detector), a
"Findings" section explaining *why* each unhealthy node failed, and a PASS/FAIL
summary. It exits non-zero if any node is unhealthy, so it drops straight into
CI or a cron health-gate.

### Every command

```bash
fleetwatch simulate --inject ecc        # print synthetic telemetry, optionally faulted
fleetwatch scan     --inject thermal    # one-shot health report (non-zero exit if unhealthy)
fleetwatch watch    --inject nvlink     # continuous re-scanning dashboard in the terminal
fleetwatch serve    --inject ecc        # start the Prometheus /metrics exporter on :9477
fleetwatch cordon   gpu-node-04 -r "uncorrectable ECC"   # drain a bad node
fleetwatch status                       # list cordoned nodes
fleetwatch uncordon gpu-node-04         # return it to service
```

Faults: `straggler`, `ecc`, `thermal`, `nvlink`. Add `--nodes N`, `--seed S`,
`--target gpu-node-03` to any command.

### Scrape it with Prometheus

```bash
fleetwatch serve --inject nvlink --port 9477
curl -s localhost:9477/metrics | grep fleetwatch_node_severity
```

Key metrics: `fleetwatch_node_severity` and `fleetwatch_check_severity{check=...}`
(0=OK, 1=WARN, 2=CRITICAL — the backbone for alerting), plus raw gauges
(`fleetwatch_step_time_ms`, `fleetwatch_temp_celsius`, `fleetwatch_nvlink_gbps`,
`fleetwatch_ecc_uncorrectable_total`, …) and fleet rollups
(`fleetwatch_unhealthy_nodes`, `fleetwatch_fleet_nodes`).

### Full observability stack (optional)

```bash
docker compose up --build
# Prometheus  -> http://localhost:9090
# Grafana     -> http://localhost:3000  (admin / admin)
#                import grafana/fleetwatch-dashboard.json, datasource = Prometheus
```

The compose file runs `fleetwatch serve --inject ecc` so you immediately see one
node go red on the dashboard.

---

## How the straggler math works (the interesting bit)

A synchronous all-reduce only cares about *slow-side* outliers, and the catch is
that ordinary mean/standard-deviation statistics are themselves corrupted by the
outlier you're trying to find (a 3x-slow node inflates the stddev so much that it
no longer looks 3-sigma out). So FleetWatch uses a **robust** z-score:

```
z_i = (step_time_i − median(step_times)) / (1.4826 · MAD)
MAD = median(|step_time_i − median(step_times)|)
```

The median and MAD have a ~50% breakdown point, so a single straggler can't hide
itself. A node is flagged only when its robust z-score crosses the threshold
**and** it is at least ~15% slower than the fleet median, which keeps normal
per-step jitter from raising false alarms. (Degenerate, perfectly-flat fleets are
handled explicitly so the math stays well-defined.)

---

## Project layout

```
src/fleetwatch/
  telemetry.py   # NodeTelemetry / FleetSnapshot data model
  detect.py      # the four detectors + robust MAD/z-score stats
  simulator.py   # fault-injecting cluster simulator (clearly labeled)
  exporter.py    # prometheus_client exporter (/metrics)
  render.py      # clean, colorized terminal table + findings
  state.py       # cordon/uncordon local JSON state store
  cli.py         # Typer CLI (simulate/scan/watch/serve/cordon/uncordon/status)
tests/           # 24 pytest tests covering every detector + state + exporter
grafana/         # dashboard JSON + provisioning
docker-compose.yml, Dockerfile, prometheus.yml
```

---

## What I'd build next

- **Real collector backend.** Swap the simulator for a DCGM / `nvidia-smi --query`
  collector (and `/sys` + `node_exporter` for host-level signals) behind the same
  `FleetSnapshot` interface — the detection/export/cordon layers don't change.
- **Real scheduler integration.** Make `cordon` actually call Slurm
  (`scontrol update nodename=… state=drain`) or Kubernetes (`kubectl cordon`)
  instead of a local state file.
- **Stateful trend detectors.** ECC *rate* over a rolling window (not just
  absolute counts), step-time drift detection, and a "node degrading" early-warning
  before it goes hard-critical — closer to Tesla's "catch it without taking the
  cluster offline" goal.
- **Rank-aware straggler attribution.** Correlate slow steps with specific
  pipeline/data-parallel ranks to tell a *node* problem from a *job* problem.
- **Alertmanager rules** shipped alongside the dashboard, and a small webhook so a
  CRITICAL automatically opens a triage ticket.

---

*Built as a portfolio piece for the Tesla AI Hardware Infrastructure team. The
simulator is synthetic by design; the detection logic, packaging, and
observability wiring are production-shaped.*
