#!/usr/bin/env python3
"""Publication-quality metrics + figures pipeline for Crazyflie formation-flight logs.

Run:
    python3 compute_metrics.py

Reads every CSV in ros2_ws/flight_logs/, computes 3D tracking-error tables
(median/RMSE/p95 per formation, per drone), applies a transparent
broken-flight rejection filter, and renders the figures/tables described in
analysis/README.md.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

# ============================================================================
# CONSTANTS  (all tunable thresholds and the drone color map live here)
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FLIGHT_LOGS_DIR = REPO_ROOT / "ros2_ws" / "flight_logs"
FIGURES_DIR = SCRIPT_DIR / "figures"
RESULTS_CSV = SCRIPT_DIR / "results_summary.csv"
RESULTS_MD = SCRIPT_DIR / "results_summary.md"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Rounding used to detect a genuine target-waypoint change (~1 mm).
TARGET_CHANGE_ROUND_DECIMALS = 3

# --- Broken-flight rejection thresholds --------------------------------------------
SETTLED_MEDIAN_ERROR_THRESHOLD_M = 1.0
OOB_FRACTION_THRESHOLD = 0.02

ARENA_X_ABS_MAX_M = 2.0
ARENA_Y_ABS_MAX_M = 2.0
ARENA_Z_MIN_M = -0.3
ARENA_Z_MAX_M = 2.5

# --- Safety analysis (F5) -----------------------------------------------------------
SAFETY_FLOOR_M = 0.15
SAFETY_GRID_DT_S = 0.1  # synchronization grid step for pairwise-distance interpolation

# A single (source_file, target_mode) segment can contain multiple disjoint episodes
# (e.g. a mission revisits "square" after doing circle/spiral). Line plots break at
# any time gap larger than this so they don't draw a spurious straight line across
# the gap between episodes.
LINE_BREAK_GAP_S = 2.0

# --- Formations ----------------------------------------------------------------------
# square/circle/spiral get dedicated per-formation figures (F2, F3); fire_search only
# has a single flight in the whole dataset, so it is included in the aggregate figures
# (F1, F6) but not given its own convergence/trajectory panel.
DETAIL_FORMATIONS = ["square", "circle", "spiral"]
ALL_FORMATIONS_ORDER = ["square", "circle", "spiral", "fire_search"]

# Continuously-moving-target formations for which the settled/transient split is not
# physically meaningful (median dwell time ~= 0s because the target itself never stops
# moving long enough to exceed move_duration). Flagged everywhere it matters.
CONTINUOUS_TARGET_FORMATIONS = {"circle"}

# Colorblind-friendly (Okabe-Ito) per-drone colors, held fixed across every figure.
DRONE_ORDER = ["cf10", "cf11", "cf12", "cf13"]
DRONE_COLORS = {
    "cf10": "#0072B2",  # blue
    "cf11": "#E69F00",  # orange
    "cf12": "#009E73",  # bluish green
    "cf13": "#D55E00",  # vermillion
}

FIGSIZE_STANDARD = (7, 5.5)
FIGSIZE_WIDE = (10, 5.5)
FIGSIZE_MULTI3 = (15, 5)
FIGSIZE_SAFETY = (12, 5)
DPI = 300

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.frameon": False,
    }
)


# ============================================================================
# LOADING
# ============================================================================

NUMERIC_COLS = [
    "timestamp_sec",
    "timestamp_nanosec",
    "log_time_sec",
    "target_step",
    "move_duration",
    "hold_duration",
    "target_age_sec",
    "actual_x",
    "actual_y",
    "actual_z",
    "target_x",
    "target_y",
    "target_z",
]


def load_flight_logs() -> pd.DataFrame:
    csv_files = sorted(FLIGHT_LOGS_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {FLIGHT_LOGS_DIR}")

    print("=" * 78)
    print("LOADING FLIGHT LOGS")
    print("=" * 78)

    frames = []
    for f in csv_files:
        df = pd.read_csv(f)  # pandas auto-handles the CRLF line endings
        if df.empty:
            print(f"  SKIP  {f.name:45s} (empty / header-only file)")
            continue
        df["source_file"] = f.name
        for col in NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["drone"] = df["drone"].astype(str).str.strip()
        df["target_mode"] = df["target_mode"].astype(str).str.strip()
        df["phase"] = df["phase"].astype(str).str.strip()
        print(f"  LOAD  {f.name:45s} rows={len(df):6d}")
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    print(f"\nTotal: {len(data)} rows from {len(frames)} non-empty files "
          f"({len(csv_files) - len(frames)} empty files skipped).\n")
    return data


# ============================================================================
# ERROR + DWELL-TIME / SETTLED-TRANSIENT CLASSIFICATION
# ============================================================================


def compute_position_error(df: pd.DataFrame) -> pd.DataFrame:
    """Euclidean 3D error, computed only where both actual_* and target_* are present."""
    df = df.copy()
    has_target = df[["target_x", "target_y", "target_z"]].notna().all(axis=1)
    has_actual = df[["actual_x", "actual_y", "actual_z"]].notna().all(axis=1)
    valid = has_target & has_actual

    df["pos_error_m"] = np.nan
    df.loc[valid, "pos_error_m"] = np.sqrt(
        (df.loc[valid, "actual_x"] - df.loc[valid, "target_x"]) ** 2
        + (df.loc[valid, "actual_y"] - df.loc[valid, "target_y"]) ** 2
        + (df.loc[valid, "actual_z"] - df.loc[valid, "target_z"]) ** 2
    )
    return df


def compute_dwell_and_classification(df: pd.DataFrame) -> pd.DataFrame:
    """dwell_time = seconds since the actual TARGET position last changed.

    target_age_sec is intentionally NOT used -- it resets on every ~5 Hz republish
    of the same setpoint and does not reflect real waypoint changes. Instead we
    detect target changes directly: per (source_file, drone, target_mode), sorted by
    log_time_sec, a sample is a "change" if target_(x,y,z) rounded to
    TARGET_CHANGE_ROUND_DECIMALS differs from the previous sample in that group.

    sample_class = 'transient' if dwell_time < move_duration else 'settled'.
    """
    df = df.copy()
    df["dwell_time"] = np.nan
    df["sample_class"] = pd.array([pd.NA] * len(df), dtype="object")

    has_target = df[["target_x", "target_y", "target_z"]].notna().all(axis=1)
    cols = ["source_file", "drone", "target_mode", "log_time_sec",
            "target_x", "target_y", "target_z", "move_duration"]
    sub = df.loc[has_target, cols].copy()
    sub["tx_r"] = sub["target_x"].round(TARGET_CHANGE_ROUND_DECIMALS)
    sub["ty_r"] = sub["target_y"].round(TARGET_CHANGE_ROUND_DECIMALS)
    sub["tz_r"] = sub["target_z"].round(TARGET_CHANGE_ROUND_DECIMALS)
    sub = sub.sort_values(
        ["source_file", "drone", "target_mode", "log_time_sec"], kind="mergesort"
    )

    g = sub.groupby(["source_file", "drone", "target_mode"], sort=False)
    dtx = g["tx_r"].diff()
    dty = g["ty_r"].diff()
    dtz = g["tz_r"].diff()
    changed = dtx.isna() | (dtx != 0) | (dty != 0) | (dtz != 0)  # first row = change

    sub["change_time"] = np.where(changed, sub["log_time_sec"], np.nan)
    sub["last_change_time"] = sub.groupby(
        ["source_file", "drone", "target_mode"], sort=False
    )["change_time"].ffill()
    sub["dwell_time"] = sub["log_time_sec"] - sub["last_change_time"]
    sub["sample_class"] = np.where(
        sub["dwell_time"] < sub["move_duration"], "transient", "settled"
    )
    sub["is_target_change"] = changed.to_numpy()

    df.loc[sub.index, "dwell_time"] = sub["dwell_time"]
    df.loc[sub.index, "sample_class"] = sub["sample_class"]
    df.loc[sub.index, "is_target_change"] = sub["is_target_change"]
    return df


# ============================================================================
# PER-SEGMENT METRICS
# ============================================================================


def rmse(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.square(values))))


def _segment_metrics(g: pd.DataFrame) -> dict:
    err = g["pos_error_m"].to_numpy()
    settled = g.loc[g["sample_class"] == "settled", "pos_error_m"].to_numpy()
    transient = g.loc[g["sample_class"] == "transient", "pos_error_m"].to_numpy()
    return {
        "N": len(err),
        "RMSE_3D_all_m": rmse(err),
        "RMSE_settled_m": rmse(settled) if settled.size else np.nan,
        "RMSE_transient_m": rmse(transient) if transient.size else np.nan,
        "N_settled": int(settled.size),
        "N_transient": int(transient.size),
        "median_error_m": float(np.median(err)) if err.size else np.nan,
        "p95_error_m": float(np.percentile(err, 95)) if err.size else np.nan,
    }


def compute_segment_metrics(run_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (source_file, target_mode, drone='ALL') plus one row per drone."""
    records = []
    for (source_file, mode), g_mode in run_df.groupby(
        ["source_file", "target_mode"], sort=False
    ):
        rec = {"source_file": source_file, "target_mode": mode, "drone": "ALL"}
        rec.update(_segment_metrics(g_mode))
        records.append(rec)
        for drone, g_drone in g_mode.groupby("drone", sort=False):
            rec_d = {"source_file": source_file, "target_mode": mode, "drone": drone}
            rec_d.update(_segment_metrics(g_drone))
            records.append(rec_d)
    out = pd.DataFrame.from_records(records)
    return out.sort_values(["target_mode", "source_file", "drone"]).reset_index(drop=True)


# ============================================================================
# BROKEN-FLIGHT REJECTION (transparent, auditable)
# ============================================================================


def apply_rejection(run_df: pd.DataFrame) -> tuple[set, pd.DataFrame]:
    print("=" * 78)
    print("BROKEN-FLIGHT REJECTION AUDIT")
    print(f"  Drop a (source_file, target_mode) segment if:")
    print(f"    settled-median error > {SETTLED_MEDIAN_ERROR_THRESHOLD_M} m   OR")
    print(f"    >{OOB_FRACTION_THRESHOLD * 100:.0f}% of RUN samples outside arena bounds "
          f"(|x|>{ARENA_X_ABS_MAX_M}, |y|>{ARENA_Y_ABS_MAX_M}, "
          f"z<{ARENA_Z_MIN_M}, z>{ARENA_Z_MAX_M})")
    print("=" * 78)

    kept: set[tuple[str, str]] = set()
    audit_records = []

    for (source_file, mode), g in run_df.groupby(["source_file", "target_mode"], sort=False):
        settled = g.loc[g["sample_class"] == "settled", "pos_error_m"]
        used_fallback = len(settled) == 0
        settled_median = settled.median() if not used_fallback else g["pos_error_m"].median()

        oob_mask = (
            (g["actual_x"].abs() > ARENA_X_ABS_MAX_M)
            | (g["actual_y"].abs() > ARENA_Y_ABS_MAX_M)
            | (g["actual_z"] < ARENA_Z_MIN_M)
            | (g["actual_z"] > ARENA_Z_MAX_M)
        )
        oob_fraction = float(oob_mask.mean())

        reasons = []
        if settled_median > SETTLED_MEDIAN_ERROR_THRESHOLD_M:
            reasons.append(
                f"settled-median {settled_median:.3f} m > {SETTLED_MEDIAN_ERROR_THRESHOLD_M} m"
            )
        if oob_fraction > OOB_FRACTION_THRESHOLD:
            reasons.append(
                f"OOB fraction {oob_fraction * 100:.1f}% > {OOB_FRACTION_THRESHOLD * 100:.0f}%"
            )

        decision = "DROPPED" if reasons else "KEPT"
        if decision == "KEPT":
            kept.add((source_file, mode))

        fallback_note = " [no settled samples -> used all-sample median]" if used_fallback else ""
        reason_text = "; ".join(reasons) if reasons else "ok"
        print(
            f"  {decision:7s} {source_file:42s} {mode:12s} N={len(g):5d} "
            f"settled_median={settled_median:6.3f}m oob={oob_fraction * 100:5.1f}% "
            f"-- {reason_text}{fallback_note}"
        )

        audit_records.append(
            {
                "source_file": source_file,
                "target_mode": mode,
                "N": len(g),
                "settled_median_error_m": settled_median,
                "oob_fraction": oob_fraction,
                "used_fallback_median": used_fallback,
                "decision": decision,
                "reason": reason_text,
            }
        )

    audit_df = pd.DataFrame.from_records(audit_records).sort_values(
        ["target_mode", "source_file"]
    ).reset_index(drop=True)
    n_kept = int((audit_df["decision"] == "KEPT").sum())
    n_dropped = int((audit_df["decision"] == "DROPPED").sum())
    print(f"\n  TOTAL: {n_kept} kept, {n_dropped} dropped (of {len(audit_df)} segments)\n")
    return kept, audit_df


def filter_kept(run_df: pd.DataFrame, kept: set) -> pd.DataFrame:
    kept_df = pd.DataFrame(list(kept), columns=["source_file", "target_mode"])
    kept_df["_kept"] = True
    merged = run_df.merge(kept_df, on=["source_file", "target_mode"], how="left")
    merged["_kept"] = merged["_kept"].fillna(False)
    return merged[merged["_kept"]].drop(columns="_kept")


# ============================================================================
# REPRESENTATIVE FLIGHT SELECTION (deterministic: longest kept flight)
# ============================================================================


def select_representative_flights(run_df: pd.DataFrame, kept: set) -> dict:
    print("=" * 78)
    print("REPRESENTATIVE FLIGHT SELECTION (longest kept flight per formation, by RUN duration)")
    print("=" * 78)
    reps = {}
    for mode in ALL_FORMATIONS_ORDER:
        candidates = []
        for (source_file, m), g in run_df.groupby(["source_file", "target_mode"], sort=False):
            if m != mode or (source_file, m) not in kept:
                continue
            duration = float(g["log_time_sec"].max() - g["log_time_sec"].min())
            candidates.append((duration, source_file))
        if not candidates:
            print(f"  {mode:12s}: no kept flights available")
            continue
        candidates.sort(key=lambda t: (-t[0], t[1]))
        duration, source_file = candidates[0]
        reps[mode] = source_file
        print(f"  {mode:12s}: {source_file}  (RUN duration = {duration:.1f} s)")
    print()
    return reps


def select_safety_flight(kept_run_df: pd.DataFrame) -> str | None:
    counts = kept_run_df.groupby("source_file").size().sort_index()
    if counts.empty:
        return None
    max_count = counts.max()
    # deterministic tie-break: alphabetically first among the max
    return sorted(counts[counts == max_count].index)[0]


def unique_consecutive_targets(g: pd.DataFrame) -> pd.DataFrame:
    """g must already be sorted by log_time_sec for one (source_file, drone, mode)."""
    r = g[["target_x", "target_y", "target_z"]].round(TARGET_CHANGE_ROUND_DECIMALS)
    changed = (r != r.shift()).any(axis=1)
    changed.iloc[0] = True
    return g.loc[changed]


# ============================================================================
# PLOTTING HELPERS
# ============================================================================


def save_fig(fig, name: str, pad_inches: float = 0.1) -> None:
    png_path = FIGURES_DIR / f"{name}.png"
    pdf_path = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"  saved {png_path.name} + {pdf_path.name}")


def drone_legend_handles():
    return [
        plt.Line2D([0], [0], color=DRONE_COLORS[d], lw=2, label=d)
        for d in DRONE_ORDER
    ]


def break_on_gaps(t: np.ndarray, *arrays, threshold: float = LINE_BREAK_GAP_S):
    """Insert NaNs wherever consecutive t values are separated by > threshold, so a
    plotted line does not bridge disjoint time episodes of the same segment."""
    t = np.asarray(t, dtype=float)
    if len(t) < 2:
        return (t,) + tuple(np.asarray(a, dtype=float) for a in arrays)
    gaps = np.diff(t) > threshold
    if not gaps.any():
        return (t,) + tuple(np.asarray(a, dtype=float) for a in arrays)
    insert_positions = np.where(gaps)[0] + 1
    t_out = np.insert(t, insert_positions, np.nan)
    arrs_out = [np.insert(np.asarray(a, dtype=float), insert_positions, np.nan) for a in arrays]
    return (t_out,) + tuple(arrs_out)


# ============================================================================
# F1 -- Grouped bar chart of tracking error by formation (median / RMSE / p95)
# ============================================================================


def figure_f1(metrics_all_kept: pd.DataFrame) -> None:
    print("F1: tracking error by formation (median / RMSE / p95) ...")
    modes = [m for m in ALL_FORMATIONS_ORDER if m in metrics_all_kept["target_mode"].unique()]

    stat_cols = ["median_error_m", "RMSE_3D_all_m", "p95_error_m"]
    stat_labels = ["median", "RMSE", "p95"]
    stat_colors = ["#0072B2", "#E69F00", "#009E73"]

    means = {c: [] for c in stat_cols}
    stds = {c: [] for c in stat_cols}
    n_flights = []
    for mode in modes:
        sub = metrics_all_kept[metrics_all_kept["target_mode"] == mode]
        n_flights.append(len(sub))
        for c in stat_cols:
            v = sub[c].dropna()
            means[c].append(v.mean() if len(v) else np.nan)
            stds[c].append(v.std(ddof=1) if len(v) > 1 else 0.0)

    x = np.arange(len(modes))
    width = 0.25
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    for i, (col, lbl, color) in enumerate(zip(stat_cols, stat_labels, stat_colors)):
        offset = (i - 1) * width
        ax.bar(x + offset, means[col], width, yerr=stds[col], capsize=4, label=lbl, color=color)

    labels = [f"{mode}\n(N={n} flights)" for mode, n in zip(modes, n_flights)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("3D tracking error [m]")
    ax.set_title("Tracking error by formation (kept flights only)")
    ax.legend()
    fig.text(
        0.5, -0.04,
        "Note: the formation manager republishes the target every control tick (dwell time ~= 0 s),\n"
        "so there is no meaningful settled/transient split here -- these are instantaneous 3D\n"
        "tracking-error statistics over all phase==RUN samples of the kept flights.",
        ha="center", fontsize=8, style="italic",
    )
    fig.tight_layout()
    save_fig(fig, "f1_rmse_by_formation")


# ============================================================================
# F2 -- Error-vs-time convergence
# ============================================================================


def figure_f2(run_df: pd.DataFrame, reps: dict) -> None:
    print("F2: error-vs-time convergence ...")
    modes = [m for m in DETAIL_FORMATIONS if m in reps]
    fig, axes = plt.subplots(1, len(modes), figsize=FIGSIZE_MULTI3, sharey=False)
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes):
        source_file = reps[mode]
        seg = run_df[
            (run_df["source_file"] == source_file) & (run_df["target_mode"] == mode)
        ]
        t0 = seg["log_time_sec"].min()

        for drone in DRONE_ORDER:
            d = seg[seg["drone"] == drone].sort_values("log_time_sec")
            if d.empty:
                continue
            t_rel, err_b = break_on_gaps(
                (d["log_time_sec"] - t0).to_numpy(), d["pos_error_m"].to_numpy()
            )
            ax.plot(
                t_rel, err_b,
                color=DRONE_COLORS[drone], lw=1.1, marker=".", markersize=2, label=drone,
            )

        if mode not in CONTINUOUS_TARGET_FORMATIONS and mode != "spiral":
            # Sparse, discrete waypoints (square): mark every target change.
            change_times = set()
            for drone in DRONE_ORDER:
                d = seg[seg["drone"] == drone].sort_values("log_time_sec")
                changes = d.loc[d["is_target_change"] == True, "log_time_sec"]  # noqa: E712
                change_times.update((changes - t0).round(1).tolist())
            for ct in sorted(change_times):
                ax.axvline(ct, color="grey", ls="--", lw=0.7, alpha=0.6)
        else:
            ax.text(
                0.02, 0.95,
                "target updates continuously\n(waypoint markers omitted for clarity)",
                transform=ax.transAxes, fontsize=7.5, va="top", style="italic",
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
            )

        ax.set_title(f"{mode}\n({source_file})", fontsize=10)
        ax.set_xlabel("Time since RUN segment start [s]")

    axes[0].set_ylabel("3D position error [m]")
    fig.legend(handles=drone_legend_handles(), loc="upper center",
               ncol=len(DRONE_ORDER), bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Error-vs-time convergence (representative kept flight per formation)", y=1.14)
    fig.tight_layout()
    save_fig(fig, "f2_convergence")


# ============================================================================
# F3 -- 2D XY trajectory per formation
# ============================================================================


def figure_f3(run_df: pd.DataFrame, reps: dict) -> None:
    print("F3: 2D XY trajectory per formation ...")
    for mode in DETAIL_FORMATIONS:
        if mode not in reps:
            print(f"  SKIP {mode}: no representative flight")
            continue
        source_file = reps[mode]
        seg = run_df[
            (run_df["source_file"] == source_file) & (run_df["target_mode"] == mode)
        ]

        fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
        for drone in DRONE_ORDER:
            d = seg[seg["drone"] == drone].sort_values("log_time_sec")
            if d.empty:
                continue
            color = DRONE_COLORS[drone]
            t = d["log_time_sec"].to_numpy()
            _, ax_x, ax_y = break_on_gaps(t, d["actual_x"].to_numpy(), d["actual_y"].to_numpy())
            ax.plot(ax_x, ax_y, color=color, lw=1.3, alpha=0.9,
                     label=f"{drone} actual", zorder=2)
            tgt = unique_consecutive_targets(d)
            _, tx_b, ty_b = break_on_gaps(
                tgt["log_time_sec"].to_numpy(), tgt["target_x"].to_numpy(), tgt["target_y"].to_numpy()
            )
            ax.plot(tx_b, ty_b, color=color, lw=1.0, ls="--", alpha=0.55, zorder=1)
            ax.scatter(tgt["target_x"], tgt["target_y"], color=color, marker="x", s=25,
                       alpha=0.8, zorder=3)

        ax.set_xlabel("X position [m]")
        ax.set_ylabel("Y position [m]")
        ax.set_title(f"XY trajectory -- {mode} ({source_file})\n"
                     f"solid = actual path, dashed/x = target waypoints")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=8, ncol=2, loc="best")
        fig.tight_layout()
        save_fig(fig, f"f3_trajectory_xy_{mode}")


# ============================================================================
# F4 -- 3D trajectory of the spiral flight (showcase)
# ============================================================================


def figure_f4(run_df: pd.DataFrame, reps: dict) -> None:
    print("F4: 3D spiral trajectory ...")
    if "spiral" not in reps:
        print("  SKIP: no kept spiral flight available")
        return
    source_file = reps["spiral"]
    # Explicit, self-contained RUN restriction (independent of what the caller already
    # filtered) so this showcase figure never includes TAKEOFF/STAGING/TRANSITION points.
    seg = run_df[
        (run_df["source_file"] == source_file)
        & (run_df["target_mode"] == "spiral")
        & (run_df["phase"] == "RUN")
    ]
    print(f"  plotting {len(seg)} phase==RUN samples from {source_file}")

    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    for drone in DRONE_ORDER:
        d = seg[seg["drone"] == drone].sort_values("log_time_sec")
        if d.empty:
            continue
        t = d["log_time_sec"].to_numpy()
        _, xb, yb, zb = break_on_gaps(
            t, d["actual_x"].to_numpy(), d["actual_y"].to_numpy(), d["actual_z"].to_numpy()
        )
        ax.plot(xb, yb, zb, color=DRONE_COLORS[drone], lw=1.4, label=drone)
    ax.set_xlabel("X [m]", labelpad=10)
    ax.set_ylabel("Y [m]", labelpad=10)
    ax.set_zlabel("Z [m]", labelpad=10)
    ax.set_title(f"3D spiral trajectory (showcase)\n{source_file}")
    ax.legend(fontsize=8, loc="upper left")
    ax.view_init(elev=22, azim=-60)
    save_fig(fig, "f4_trajectory_3d_spiral", pad_inches=0.4)


# ============================================================================
# F5 -- Inter-drone safety
# ============================================================================


def compute_pairwise_safety(flight_run_df: pd.DataFrame):
    drones_present = [d for d in DRONE_ORDER if d in set(flight_run_df["drone"])]
    if len(drones_present) < 2:
        return None

    per_drone = {}
    for d in drones_present:
        g = flight_run_df[flight_run_df["drone"] == d].sort_values("log_time_sec")
        per_drone[d] = g[["log_time_sec", "actual_x", "actual_y", "actual_z"]].to_numpy()

    t_min = max(arr[:, 0].min() for arr in per_drone.values())
    t_max = min(arr[:, 0].max() for arr in per_drone.values())
    if t_max <= t_min:
        return None

    grid = np.arange(t_min, t_max, SAFETY_GRID_DT_S)
    interp = {}
    for d, arr in per_drone.items():
        t = arr[:, 0]
        interp[d] = np.stack(
            [np.interp(grid, t, arr[:, i]) for i in (1, 2, 3)], axis=1
        )

    pairs = list(itertools.combinations(drones_present, 2))
    dist_matrix = np.zeros((len(grid), len(pairs)))
    for i, (a, b) in enumerate(pairs):
        dist_matrix[:, i] = np.linalg.norm(interp[a] - interp[b], axis=1)

    return grid - grid[0], dist_matrix, pairs


def figure_f5(kept_run_df: pd.DataFrame) -> None:
    print("F5: inter-drone safety ...")
    source_file = select_safety_flight(kept_run_df)
    if source_file is None:
        print("  SKIP: no kept multi-drone flight available")
        return
    flight = kept_run_df[kept_run_df["source_file"] == source_file]
    print(f"  representative multi-drone flight: {source_file} "
          f"({len(flight)} kept RUN rows, RUN phase only)")

    result = compute_pairwise_safety(flight)
    if result is None:
        print("  SKIP: fewer than 2 drones with overlapping RUN time in this flight")
        return
    t_rel, dist_matrix, pairs = result
    min_dist = dist_matrix.min(axis=1)

    n_violations = int((min_dist < SAFETY_FLOOR_M).sum())
    print(f"  min inter-drone distance overall = {dist_matrix.min():.3f} m "
          f"({n_violations}/{len(min_dist)} grid samples below {SAFETY_FLOOR_M} m floor)")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=FIGSIZE_SAFETY)

    ax_a.plot(t_rel, min_dist, color="#0072B2", lw=1.2, label="min pairwise distance")
    ax_a.axhline(SAFETY_FLOOR_M, color="#D55E00", ls="--", lw=1.3,
                 label=f"safety floor ({SAFETY_FLOOR_M} m)")
    ax_a.set_xlabel("Time [s]")
    ax_a.set_ylabel("Minimum pairwise distance [m]")
    ax_a.set_title("(a) Minimum inter-drone distance over time")
    ax_a.legend(fontsize=8)

    ax_b.hist(dist_matrix.flatten(), bins=40, color="#009E73", edgecolor="white")
    ax_b.axvline(SAFETY_FLOOR_M, color="#D55E00", ls="--", lw=1.3,
                 label=f"safety floor ({SAFETY_FLOOR_M} m)")
    ax_b.set_xlabel("Pairwise distance [m]")
    ax_b.set_ylabel("Count (all pairs x time samples)")
    ax_b.set_title("(b) Distribution of all pairwise distances")
    ax_b.legend(fontsize=8)

    fig.suptitle(f"Inter-drone safety -- {source_file} (RUN phase, {SAFETY_GRID_DT_S}s grid)")
    fig.tight_layout()
    save_fig(fig, "f5_interdrone_safety")


# ============================================================================
# F6 -- Per-drone tracking-error distribution per formation
# ============================================================================


def figure_f6(kept_run_df: pd.DataFrame) -> None:
    print("F6: per-drone tracking-error distribution ...")
    modes = [m for m in ALL_FORMATIONS_ORDER if m in kept_run_df["target_mode"].unique()]
    fig, axes = plt.subplots(1, len(modes), figsize=FIGSIZE_MULTI3, sharey=True)
    if len(modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, modes):
        seg = kept_run_df[kept_run_df["target_mode"] == mode]
        data, labels, colors = [], [], []
        for drone in DRONE_ORDER:
            vals = seg.loc[seg["drone"] == drone, "pos_error_m"].to_numpy()
            data.append(vals)
            labels.append(f"{drone}\n(n={len(vals)})")
            colors.append(DRONE_COLORS[drone])

        bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=True,
                         medianprops=dict(color="black"))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax.set_title(mode, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)

    axes[0].set_ylabel("3D tracking error [m]")
    fig.suptitle("Per-drone tracking-error distribution by formation (kept flights only, all RUN samples)")
    fig.tight_layout()
    save_fig(fig, "f6_error_distribution")


# ============================================================================
# F7 -- Transition cost
# ============================================================================


def build_transition_events(df: pd.DataFrame) -> pd.DataFrame:
    """Label each TRANSITION block by the RUN-phase formation immediately before it and
    the RUN-phase formation immediately after it (searching outward through any
    intervening non-RUN blocks, e.g. STAGING). Blocks where before == after are not
    real formation transitions and are dropped.
    """
    events = []
    n_dropped_same = 0
    for (source_file, drone), d in df.groupby(["source_file", "drone"], sort=False):
        d = d.sort_values("log_time_sec").reset_index(drop=True)
        d["phase_block"] = (d["phase"] != d["phase"].shift()).cumsum()
        blocks = list(d.groupby("phase_block"))

        def nearest_run_mode(start_idx: int, step: int):
            i = start_idx
            while 0 <= i < len(blocks):
                _, blk_i = blocks[i]
                if (blk_i["phase"] == "RUN").all():
                    return blk_i["target_mode"].iloc[-1] if step < 0 else blk_i["target_mode"].iloc[0]
                i += step
            return None

        for i, (_, blk) in enumerate(blocks):
            if not (blk["phase"] == "TRANSITION").all():
                continue
            before_mode = nearest_run_mode(i - 1, -1)
            after_mode = nearest_run_mode(i + 1, +1)
            if before_mode is None or after_mode is None:
                continue
            if before_mode == after_mode:
                n_dropped_same += 1
                continue
            duration = float(blk["log_time_sec"].max() - blk["log_time_sec"].min())
            mean_err = blk["pos_error_m"].mean()
            events.append(
                {
                    "source_file": source_file,
                    "drone": drone,
                    "before_mode": before_mode,
                    "after_mode": after_mode,
                    "label": f"{before_mode}→{after_mode}",
                    "duration_s": duration,
                    "mean_error_m": mean_err,
                    "n_samples": len(blk),
                }
            )
    print(f"  {n_dropped_same} TRANSITION block(s) dropped (before_mode == after_mode, not a real transition)")
    return pd.DataFrame.from_records(events)


def figure_f7(df: pd.DataFrame) -> pd.DataFrame:
    print("F7: transition cost ...")
    events = build_transition_events(df)
    if len(events) < 5:
        print(f"  Transition data too sparse ({len(events)} events found) -- skipping F7.")
        return events

    # Order labels by descending event count for readability.
    order = events["label"].value_counts().index.tolist()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=FIGSIZE_WIDE, sharex=True)

    data_dur = [events.loc[events["label"] == lbl, "duration_s"].to_numpy() for lbl in order]
    data_err = [events.loc[events["label"] == lbl, "mean_error_m"].dropna().to_numpy() for lbl in order]
    counts = [len(events.loc[events["label"] == lbl]) for lbl in order]
    labels = [f"{lbl}\n(n={n})" for lbl, n in zip(order, counts)]

    ax_a.boxplot(data_dur, labels=labels, patch_artist=True,
                 boxprops=dict(facecolor="#0072B2", alpha=0.6))
    ax_a.set_ylabel("Transition duration [s]")
    ax_a.set_title("(a) Duration per transition type")
    ax_a.tick_params(axis="x", labelsize=8, rotation=30)

    ax_b.boxplot(data_err, labels=labels, patch_artist=True,
                 boxprops=dict(facecolor="#E69F00", alpha=0.6))
    ax_b.set_ylabel("Mean 3D position error during transition [m]")
    ax_b.set_title("(b) Error per transition type")
    ax_b.tick_params(axis="x", labelsize=8, rotation=30)

    fig.suptitle(f"Transition cost across all logs (phase == TRANSITION, N={len(events)} events)\n"
                 f"label = mode before → mode after (nearest RUN-phase formation on each side)",
                 fontsize=10)
    fig.tight_layout()
    save_fig(fig, "f7_transition_cost")
    return events


# ============================================================================
# RESULTS TABLES
# ============================================================================


def write_results_csv(metrics_df: pd.DataFrame, audit_df: pd.DataFrame) -> None:
    merged = metrics_df.merge(audit_df[["source_file", "target_mode", "decision", "reason"]],
                               on=["source_file", "target_mode"], how="left")
    merged = merged.rename(columns={"decision": "kept", "reason": "drop_reason"})
    merged["kept"] = merged["kept"] == "KEPT"
    merged.to_csv(RESULTS_CSV, index=False)
    print(f"  wrote {RESULTS_CSV.relative_to(REPO_ROOT)}  ({len(merged)} rows)")


def write_results_md(metrics_all_kept: pd.DataFrame, audit_df: pd.DataFrame,
                      reps: dict, n_transition_events: int) -> None:
    lines = []
    lines.append("# Results summary\n")
    lines.append(
        "Aggregated over **kept** flights only (see audit list below for rejected flights).\n"
    )

    lines.append("## Tracking error by formation (mean +/- std across kept flights)\n")
    lines.append(
        "Instantaneous 3D tracking error over all `phase == RUN` samples of the kept "
        "flights. The formation manager republishes the target every control tick "
        "(dwell time ~= 0 s), so there is no meaningful settled/transient split.\n"
    )
    lines.append("| Formation | N flights | Median [m] | RMSE [m] | p95 [m] |")
    lines.append("|---|---|---|---|---|")
    for mode in ALL_FORMATIONS_ORDER:
        sub = metrics_all_kept[metrics_all_kept["target_mode"] == mode]
        if sub.empty:
            continue
        n = len(sub)

        def fmt(col):
            v = sub[col].dropna()
            if len(v) == 0:
                return "n/a"
            if len(v) == 1:
                return f"{v.iloc[0]:.3f} (N=1)"
            return f"{v.mean():.3f} +/- {v.std(ddof=1):.3f}"

        lines.append(
            f"| {mode} | {n} | {fmt('median_error_m')} | {fmt('RMSE_3D_all_m')} | {fmt('p95_error_m')} |"
        )
    lines.append("")

    lines.append("## Representative flights used in figures F2-F5\n")
    lines.append("| Formation | Source file |")
    lines.append("|---|---|")
    for mode, sf in reps.items():
        lines.append(f"| {mode} | {sf} |")
    lines.append("")
    lines.append(f"Transition-cost figure (F7) built from {n_transition_events} "
                  f"phase==TRANSITION events across all logs.\n")

    lines.append("## Broken-flight rejection audit\n")
    lines.append(
        f"Criteria: settled-median error > {SETTLED_MEDIAN_ERROR_THRESHOLD_M} m, OR "
        f">{OOB_FRACTION_THRESHOLD * 100:.0f}% of RUN samples outside arena bounds "
        f"(|x|>{ARENA_X_ABS_MAX_M} m, |y|>{ARENA_Y_ABS_MAX_M} m, "
        f"z<{ARENA_Z_MIN_M} m, z>{ARENA_Z_MAX_M} m).\n"
    )
    lines.append("| Source file | Formation | N | Settled median [m] | OOB fraction | Decision | Reason |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in audit_df.iterrows():
        lines.append(
            f"| {r['source_file']} | {r['target_mode']} | {r['N']} | "
            f"{r['settled_median_error_m']:.3f} | {r['oob_fraction'] * 100:.1f}% | "
            f"**{r['decision']}** | {r['reason']} |"
        )
    lines.append("")

    RESULTS_MD.write_text("\n".join(lines))
    print(f"  wrote {RESULTS_MD.relative_to(REPO_ROOT)}")


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_flight_logs()
    df = compute_position_error(df)
    df = compute_dwell_and_classification(df)

    run_df = df[(df["phase"] == "RUN") & df["pos_error_m"].notna()].copy()
    print(f"RUN-phase rows with a valid 3D error: {len(run_df)}\n")

    metrics_df = compute_segment_metrics(run_df)
    kept, audit_df = apply_rejection(run_df)
    kept_run_df = filter_kept(run_df, kept)
    metrics_all_kept = metrics_df[
        (metrics_df["drone"] == "ALL")
        & metrics_df.apply(lambda r: (r["source_file"], r["target_mode"]) in kept, axis=1)
    ]

    reps = select_representative_flights(run_df, kept)

    print("=" * 78)
    print("RESULTS TABLES")
    print("=" * 78)
    write_results_csv(metrics_df, audit_df)

    print("\n" + "=" * 78)
    print("FIGURES")
    print("=" * 78)
    figure_f1(metrics_all_kept)
    figure_f2(kept_run_df, reps)
    figure_f3(kept_run_df, reps)
    figure_f4(kept_run_df, reps)
    figure_f5(kept_run_df)
    figure_f6(kept_run_df)
    transition_events = figure_f7(df)

    write_results_md(metrics_all_kept, audit_df, reps, len(transition_events))

    print("\nDone.")


if __name__ == "__main__":
    main()
