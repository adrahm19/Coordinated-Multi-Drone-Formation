#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# CSV file path
# --------------------------------------------------
CSV_FILE = Path.home() / "Documents/report_logs/spiral_logs/6_drones/2radio_4bases/2radio_4bases_4.csv"

# --------------------------------------------------
# Phases to exclude from plotting
# --------------------------------------------------
EXCLUDED_PHASES = {
    "INIT",
    "ARM",
    "TAKEOFF",
    "MOVE_TO_BOTTOM_LINE",
    "LAND",
}

# Optional aliases in case your log ever uses slightly different names
EXCLUDED_PHASE_ALIASES = {
    "MOVE_TO_STARTING_LINE",
    "MOVE_TO_START_LINE",
}

# Spiral phases used to estimate the circle center
CENTER_PHASES = {
    "SPIRAL_UP",
    "SPIRAL_DOWN",
}

# --------------------------------------------------
# Read CSV
# --------------------------------------------------
df = pd.read_csv(CSV_FILE)
df.columns = [c.strip() for c in df.columns]

print("Loaded file:", CSV_FILE)
print("Columns:")
print(df.columns.tolist())

# --------------------------------------------------
# Check required columns
# --------------------------------------------------
required_cols = [
    "t_mission",
    "mission_phase",
    "drone",
    "x",
    "y",
    "z",
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# --------------------------------------------------
# Clean and normalize data
# --------------------------------------------------
df["mission_phase"] = df["mission_phase"].astype(str).str.strip().str.upper()
df["drone"] = df["drone"].astype(str).str.strip()

for col in ["t_mission", "x", "y", "z"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["t_mission", "mission_phase", "drone", "x", "y", "z"])
df = df[df["drone"] != ""]

# --------------------------------------------------
# Remove excluded phases
# --------------------------------------------------
all_excluded = EXCLUDED_PHASES.union(EXCLUDED_PHASE_ALIASES)
plot_df = df[~df["mission_phase"].isin(all_excluded)].copy()

print("\nIncluded phases after filtering:")
print(sorted(plot_df["mission_phase"].unique()))

print("\nDrones:")
print(sorted(plot_df["drone"].unique()))

# --------------------------------------------------
# Find circle center from spiral phases
# --------------------------------------------------
center_df = plot_df[plot_df["mission_phase"].isin(CENTER_PHASES)].copy()

if len(center_df) == 0:
    print("\nWarning: No SPIRAL_UP / SPIRAL_DOWN rows found.")
    print("Falling back to mean of all remaining data for center shift.")
    center_x = plot_df["x"].mean()
    center_y = plot_df["y"].mean()
else:
    center_x = center_df["x"].mean()
    center_y = center_df["y"].mean()

print(f"\nEstimated circle center: ({center_x:.4f}, {center_y:.4f})")

# --------------------------------------------------
# Shift coordinates so circle center becomes origin
# --------------------------------------------------
plot_df["x_shifted"] = plot_df["x"] - center_x
plot_df["y_shifted"] = plot_df["y"] - center_y

# If target columns exist, shift them too (not required for plotting,
# but useful if you want to inspect shifted targets later)
if "target_x" in plot_df.columns:
    plot_df["target_x"] = pd.to_numeric(plot_df["target_x"], errors="coerce")
    plot_df["target_x_shifted"] = plot_df["target_x"] - center_x

if "target_y" in plot_df.columns:
    plot_df["target_y"] = pd.to_numeric(plot_df["target_y"], errors="coerce")
    plot_df["target_y_shifted"] = plot_df["target_y"] - center_y

# --------------------------------------------------
# Output folder
# --------------------------------------------------
out_dir = CSV_FILE.parent / "plots_shifted"
out_dir.mkdir(exist_ok=True)

# --------------------------------------------------
# Plot 1: XY movement path for all drones (shifted)
# --------------------------------------------------
plt.figure(figsize=(10, 8))

for drone in sorted(plot_df["drone"].unique()):
    d = plot_df[plot_df["drone"] == drone].sort_values("t_mission")

    x = d["x_shifted"].to_numpy()
    y = d["y_shifted"].to_numpy()

    if len(x) == 0:
        continue

    plt.plot(
        x,
        y,
        linewidth=1.5,
        marker=".",
        markersize=2,
        label=drone,
    )

    # Start and end markers
    plt.scatter(x[0], y[0], marker="o", s=60)
    plt.scatter(x[-1], y[-1], marker="x", s=80)

# Mark the new origin
plt.scatter(0, 0, marker="+", s=200, linewidths=2, label="circle center / origin")

# Draw axis lines through the origin
plt.axhline(0, linewidth=1)
plt.axvline(0, linewidth=1)

plt.title("Drone XY Movement Path (Circle Center Shifted to Origin)")
plt.xlabel("Shifted X position [m]")
plt.ylabel("Shifted Y position [m]")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "drone_xy_movement_shifted.png", dpi=300)
plt.show()

# --------------------------------------------------
# Plot 2: 3D movement path (shifted X,Y, original Z)
# --------------------------------------------------
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

for drone in sorted(plot_df["drone"].unique()):
    d = plot_df[plot_df["drone"] == drone].sort_values("t_mission")

    x = d["x_shifted"].to_numpy()
    y = d["y_shifted"].to_numpy()
    z = d["z"].to_numpy()

    if len(x) == 0:
        continue

    ax.plot(
        x,
        y,
        z,
        linewidth=1.5,
        label=drone,
    )

    ax.scatter(x[0], y[0], z[0], marker="o", s=40)
    ax.scatter(x[-1], y[-1], z[-1], marker="x", s=60)

ax.set_title("Drone 3D Movement Path (Circle Center Shifted to Origin)")
ax.set_xlabel("Shifted X position [m]")
ax.set_ylabel("Shifted Y position [m]")
ax.set_zlabel("Z position [m]")
ax.legend()
plt.tight_layout()
plt.savefig(out_dir / "drone_3d_movement_shifted.png", dpi=300)
plt.show()

# --------------------------------------------------
# Plot 3: Height over time
# --------------------------------------------------
plt.figure(figsize=(12, 6))

for drone in sorted(plot_df["drone"].unique()):
    d = plot_df[plot_df["drone"] == drone].sort_values("t_mission")

    t = d["t_mission"].to_numpy()
    z = d["z"].to_numpy()

    if len(t) == 0:
        continue

    plt.plot(
        t,
        z,
        linewidth=1.5,
        label=drone,
    )

plt.title("Drone Height Over Time")
plt.xlabel("Mission time [s]")
plt.ylabel("Z position [m]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "drone_height_over_time.png", dpi=300)
plt.show()

# --------------------------------------------------
# Plot 4: XY movement separated by phase (shifted)
# --------------------------------------------------
for phase in sorted(plot_df["mission_phase"].unique()):
    phase_df = plot_df[plot_df["mission_phase"] == phase]

    plt.figure(figsize=(10, 8))

    for drone in sorted(phase_df["drone"].unique()):
        d = phase_df[phase_df["drone"] == drone].sort_values("t_mission")

        x = d["x_shifted"].to_numpy()
        y = d["y_shifted"].to_numpy()

        if len(x) == 0:
            continue

        plt.plot(
            x,
            y,
            linewidth=1.5,
            marker=".",
            markersize=2,
            label=drone,
        )

        plt.scatter(x[0], y[0], marker="o", s=40)
        plt.scatter(x[-1], y[-1], marker="x", s=50)

    plt.scatter(0, 0, marker="+", s=200, linewidths=2, label="origin")
    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)

    plt.title(f"Drone XY Movement - {phase} (Shifted)")
    plt.xlabel("Shifted X position [m]")
    plt.ylabel("Shifted Y position [m]")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    safe_phase_name = phase.lower().replace(" ", "_").replace("/", "_")
    plt.savefig(out_dir / f"drone_xy_shifted_{safe_phase_name}.png", dpi=300)
    plt.show()

print("\nDone.")
print(f"Plots saved in: {out_dir}")