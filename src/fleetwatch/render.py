"""Human-readable rendering of a FleetReport.

No table library: a small fixed-width formatter keeps deps minimal and the
output copy-pasteable. ANSI color is used when stdout is a TTY (and disabled
with NO_COLOR / non-TTY) so logs stay clean.
"""

from __future__ import annotations

import os
import sys
from typing import List

from .detect import (
    ALL_CHECKS,
    CHECK_ECC,
    CHECK_INTERCONNECT,
    CHECK_STRAGGLER,
    CHECK_THERMAL,
    FleetReport,
    NodeReport,
    Severity,
)

_CHECK_LABELS = {
    CHECK_STRAGGLER: "STRAGGLER",
    CHECK_ECC: "ECC/SDC",
    CHECK_THERMAL: "THERMAL",
    CHECK_INTERCONNECT: "NVLINK",
}


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FLEETWATCH_FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


class _C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    CYAN = "\033[36m"


def _color(text: str, code: str) -> str:
    if not _use_color():
        return text
    return f"{code}{text}{_C.RESET}"


def _sev_cell(sev: Severity) -> str:
    if sev == Severity.OK:
        return _color("OK  ", _C.GREEN)
    if sev == Severity.WARN:
        return _color("WARN", _C.YELLOW)
    return _color("CRIT", _C.RED + _C.BOLD)


def _sev_glyph(sev: Severity) -> str:
    return {"OK": ".", "WARN": "!", "CRITICAL": "X"}[sev.value]


def render_table(report: FleetReport) -> str:
    """Compact per-node grid: one row per node, one column per detector."""
    lines: List[str] = []

    checks = list(ALL_CHECKS)
    headers = ["NODE", "STATUS"] + [_CHECK_LABELS[c] for c in checks]
    node_w = max([len("NODE")] + [len(n.node_id) for n in report.nodes] + [12])

    header = (
        f"{'NODE':<{node_w}}  {'STATUS':<6}  "
        + "  ".join(f"{h:<5}" for h in [_CHECK_LABELS[c] for c in checks])
        + "   CORDON"
    )
    lines.append(_color(header, _C.BOLD))
    lines.append("-" * len(header))

    for nr in sorted(report.nodes, key=lambda n: (-n.severity.rank, n.node_id)):
        cells = []
        for c in checks:
            f = nr.finding(c)
            sev = f.severity if f else Severity.OK
            cells.append(f"{_sev_glyph(sev):<5}")
        cordon = _color("DRAIN", _C.CYAN) if nr.cordoned else "-"
        row = (
            f"{nr.node_id:<{node_w}}  {_sev_cell(nr.severity)}  "
            + "  ".join(cells)
            + f"   {cordon}"
        )
        lines.append(row)

    lines.append("")
    lines.append(_color("legend: ", _C.DIM) + ". OK   ! WARN   X CRITICAL")
    return "\n".join(lines)


def render_findings(report: FleetReport) -> str:
    """Detailed lines for every non-OK finding (the 'why')."""
    lines: List[str] = []
    unhealthy = report.unhealthy_nodes()
    if not unhealthy:
        lines.append(_color("All nodes healthy across all detectors.", _C.GREEN))
        return "\n".join(lines)

    lines.append(_color("Findings:", _C.BOLD))
    for nr in sorted(unhealthy, key=lambda n: (-n.severity.rank, n.node_id)):
        for f in nr.failing_checks():
            tag = _CHECK_LABELS.get(f.check, f.check)
            sev = _sev_cell(f.severity).strip()
            lines.append(f"  [{sev}] {nr.node_id} / {tag}: {f.message}")
    return "\n".join(lines)


def render_report(report: FleetReport) -> str:
    parts = [render_table(report), "", render_findings(report), ""]
    n_total = len(report.nodes)
    n_bad = len(report.unhealthy_nodes())
    if n_bad == 0:
        summary = _color(f"PASS — {n_total} nodes, 0 unhealthy.", _C.GREEN + _C.BOLD)
    else:
        summary = _color(
            f"FAIL — {n_bad}/{n_total} nodes unhealthy.", _C.RED + _C.BOLD
        )
    parts.append(summary)
    return "\n".join(parts)
