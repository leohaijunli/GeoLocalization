"""Generate Figure 7: parameter-selection sensitivity curves.

Reads the CSV artifacts produced by ``run_stage13_parameter_audit.py``:
  - replay_gate_sweep.csv
  - accepted_candidate_retention.csv
  - speed_gate_sweep.csv
  - covariance_scale_sweep.csv

Usage (PowerShell):
    python paper_draft/generate_fig7_parameter_sensitivity.py `
      --audit C:\\Users\\leeli\\AppData\\Local\\Temp\\opencode\\trailfix-ltc\\stage13_parameter_audit `
      --out paper_draft
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#6B7280"
C_YELLOW = "#E69F00"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value: Any) -> float:
    return float("nan") if value in (None, "", "None") else float(value)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[saved] {out_dir / stem}.{{png,pdf}}")


def make_figure(audit_dir: Path, out_dir: Path) -> None:
    _setup_style()
    replay = _read_csv(audit_dir / "replay_gate_sweep.csv")
    retention = _read_csv(audit_dir / "accepted_candidate_retention.csv")
    speed = _read_csv(audit_dir / "speed_gate_sweep.csv")
    cov = _read_csv(audit_dir / "covariance_scale_sweep.csv")

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.4))
    ax_heading, ax_radius, ax_ret_d, ax_ret_yaw, ax_speed, ax_cov = axes.ravel()

    # (a) Heading gate (exact replay)
    rows = [r for r in replay if r["sweep"] == "prior_min_heading_deg"]
    x = [_num(r["value"]) for r in rows]
    rec = [_num(r["count"]) for r in rows]
    fa = [_num(r["candidate_gt25"]) for r in rows]
    ax_heading.plot(x, rec, marker="o", color=C_BLUE, label="recovered soft frames")
    ax_heading.set_xlabel("prior_min_heading_deg (deg)")
    ax_heading.set_ylabel("recovered frames", color=C_BLUE)
    ax_heading.tick_params(axis="y", labelcolor=C_BLUE)
    ax2 = ax_heading.twinx()
    ax2.plot(x, fa, marker="s", color=C_ORANGE, label="candidate-level >25 m errors")
    ax2.set_ylabel("candidate-level >25 m errors", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax2.set_ylim(-0.1, max(2.0, max(fa) + 0.5))
    ax_heading.axvline(10.0, color=C_GRAY, ls=":", lw=1.0)
    ax_heading.set_title("(a) Heading gate (forest_long replay)")
    ax_heading.grid(True, alpha=0.28)

    # (b) Radius gates (exact replay): prior cap and consensus radius
    for sweep, color, marker, label in [
        ("prior_max_radius_m", C_BLUE, "o", "prior_max_radius_m"),
        ("consensus_radius_m", C_GREEN, "^", "consensus_radius_m"),
    ]:
        rows = [r for r in replay if r["sweep"] == sweep]
        x = [_num(r["value"]) for r in rows]
        y = [_num(r["count"]) for r in rows]
        ax_radius.plot(x, y, marker=marker, color=color, label=label)
    ax_radius.axvline(100.0, color=C_GRAY, ls=":", lw=1.0)
    ax_radius.axvline(20.0, color=C_GRAY, ls=":", lw=1.0)
    ax_radius.set_xlabel("radius threshold (m)")
    ax_radius.set_ylabel("recovered soft frames")
    ax_radius.set_title("(b) Radius gates (forest_long replay)")
    ax_radius.legend(loc="lower right")
    ax_radius.grid(True, alpha=0.28)

    # (c) Accepted-candidate retention vs prior distance
    rows = [r for r in retention if r["sweep"] == "prior_d_max_m"]
    x = [_num(r["value"]) for r in rows]
    y = [_num(r["candidates_retained"]) for r in rows]
    fa = [_num(r["gt25"]) for r in rows]
    ax_ret_d.plot(x, y, marker="o", color=C_BLUE, label="retained candidates")
    ax_ret_d.set_xlabel("prior distance threshold (m)")
    ax_ret_d.set_ylabel("retained candidates", color=C_BLUE)
    ax_ret_d.tick_params(axis="y", labelcolor=C_BLUE)
    ax2 = ax_ret_d.twinx()
    ax2.plot(x, fa, marker="s", color=C_ORANGE, label="candidate-level >25 m retained")
    ax2.set_ylabel("candidate-level >25 m retained", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax_ret_d.axvline(100.0, color=C_GRAY, ls=":", lw=1.0)
    ax_ret_d.set_title("(c) Retention vs prior distance")
    ax_ret_d.grid(True, alpha=0.28)

    # (d) Accepted-candidate retention vs prior yaw
    rows = [r for r in retention if r["sweep"] == "prior_yaw_max_deg"]
    x = [_num(r["value"]) for r in rows]
    y = [_num(r["candidates_retained"]) for r in rows]
    fa = [_num(r["gt25"]) for r in rows]
    ax_ret_yaw.plot(x, y, marker="o", color=C_BLUE, label="retained candidates")
    ax_ret_yaw.set_xlabel("prior yaw threshold (deg)")
    ax_ret_yaw.set_ylabel("retained candidates", color=C_BLUE)
    ax_ret_yaw.tick_params(axis="y", labelcolor=C_BLUE)
    ax2 = ax_ret_yaw.twinx()
    ax2.plot(x, fa, marker="s", color=C_ORANGE, label="candidate-level >25 m retained")
    ax2.set_ylabel("candidate-level >25 m retained", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax_ret_yaw.axvline(10.0, color=C_GRAY, ls=":", lw=1.0)
    ax_ret_yaw.set_title("(d) Retention vs prior yaw")
    ax_ret_yaw.grid(True, alpha=0.28)

    # (e) Speed-gate sweep (cached visuals, explicit speed)
    speed_cases = ["suburb_summer_11s", "suburb_winter_11s", "forest_long_31s", "water_long_31s", "urban01"]
    colors = [C_ORANGE, C_BLUE, C_GREEN, C_PURPLE, C_YELLOW]
    for case, color in zip(speed_cases, colors):
        rows = [r for r in speed if r["case"] == case and r["rmse_m"] not in ("", "None")]
        if not rows:
            continue
        x = [_num(r["max_refit_speed_mps"]) for r in rows]
        y = [_num(r["rmse_m"]) for r in rows]
        ax_speed.plot(x, y, marker="o", color=color, label=case.replace("_31s", "").replace("suburb_", "sub_"))
    ax_speed.axvline(70.0, color=C_GRAY, ls=":", lw=1.0)
    ax_speed.set_xlabel("max_refit_speed_mps (m/s)")
    ax_speed.set_ylabel("ESKF +info RMSE (m)")
    ax_speed.set_title("(e) Startup speed-gate sweep")
    ax_speed.legend(loc="best")
    ax_speed.grid(True, alpha=0.28)

    # (f) Covariance-scale sweep: vary relaxed_prior scale, others at hand default
    cov_cases = ["water_long_31s", "suburb_winter_11s", "suburb_summer_11s", "urban01"]
    for case, color in zip(cov_cases, [C_PURPLE, C_BLUE, C_ORANGE, C_GREEN]):
        rows = []
        for r in cov:
            if r["case"] != case:
                continue
            config = r["config"]
            if config.startswith("relaxed_prior_") and "consensus" not in config:
                rows.append(r)
        if not rows:
            continue
        x = [float(r["config"].rsplit("_", 1)[-1]) for r in rows]
        y = [_num(r["rmse_m"]) for r in rows]
        order = np.argsort(x)
        ax_cov.plot(np.asarray(x)[order], np.asarray(y)[order], marker="o", color=color,
                    label=case.replace("_31s", "").replace("suburb_", "sub_"))
    ax_cov.axvline(1.6, color=C_GRAY, ls=":", lw=1.0)
    ax_cov.set_xlabel("relaxed_prior covariance scale")
    ax_cov.set_ylabel("ESKF +info RMSE (m)")
    ax_cov.set_title("(f) Covariance-scale sweep (speed=70 m/s)")
    ax_cov.legend(loc="best")
    ax_cov.grid(True, alpha=0.28)

    fig.tight_layout()
    _save(fig, out_dir, "fig7_parameter_sensitivity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    make_figure(args.audit, args.out)


if __name__ == "__main__":
    main()
