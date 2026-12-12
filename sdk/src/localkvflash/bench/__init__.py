"""LocalKVFlash Reproducible Benchmark & User-Impact Telemetry Suite."""

from localkvflash.bench.report import (
    compute_user_impact_metrics,
    render_community_card,
    render_markdown_report,
    render_terminal_report,
)
from localkvflash.bench.runner import run_benchmark, run_live_quick_check

__all__ = [
    "compute_user_impact_metrics",
    "render_community_card",
    "render_markdown_report",
    "render_terminal_report",
    "run_benchmark",
    "run_live_quick_check",
]
