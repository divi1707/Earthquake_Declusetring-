"""Menu option 13 - generate the report figures."""

from __future__ import annotations

import importlib
import json
import time
import traceback

from .. import config
from ..utils import MissingPrerequisite, format_seconds, print_section
from . import _common as c

FIGURE_MODULES = [
    "figure_01_seismicity_map",
    "figure_02_nnd_distributions",
    "figure_03_background_aftershock_separation",
    "figure_04_synthetic_comparison",
    "figure_05_declustering_comparison",
    "figure_06_cumulative_rates",
    "figure_07_spacetime_evolution",
    "figure_08_frequency_magnitude",
    "figure_09_statistical_validation",
    "figure_10_branching_ratio_profile",
]


def run_paper_figures() -> dict:
    print_section("Report figures")
    started = time.time()
    c.check_prerequisites()
    config.ensure_directories()
    c.configure_style()
    ctx = c.load_context()
    print(f"Catalogue: {ctx.n_total} events, {len(ctx.inr)} at or above m0 = {ctx.m0:.1f} (classified by all methods)")

    written, failed = {}, {}
    for name in FIGURE_MODULES:
        t0 = time.time()
        try:
            module = importlib.import_module(f"{__package__}.{name}")
            written[name] = module.generate(ctx)
            print(f"  [ok] {name}  ({format_seconds(time.time() - t0)})")
        except MissingPrerequisite:
            raise
        except Exception:  # noqa: BLE001 - one broken figure must not stop the others
            failed[name] = traceback.format_exc()
            print(f"  [FAILED] {name}\n{failed[name]}")

    c.PAPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (c.PAPER_CACHE_DIR / "figure_index.json").write_text(
        json.dumps({"figures": written, "failed": list(failed)}, indent=2), encoding="utf-8")
    print(f"\n{len(written)} of {len(FIGURE_MODULES)} figures written to {c.PAPER_FIG_DIR} (PNG 300 dpi + PDF)"
          f" in {format_seconds(time.time() - started)}")
    if failed:
        print("Failed: " + ", ".join(failed))
    return {"written": written, "failed": list(failed)}


if __name__ == "__main__":  # pragma: no cover
    run_paper_figures()
