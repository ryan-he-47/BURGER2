"""Generate the paired plane-vs-cylinder comparison figure for a BURGER2 pilot trial."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

DEFAULT_TRIAL_DIR = Path(__file__).resolve().parent.parent / "output" / "pilot" / "6591076297080832"

COLOR_SOURCE = "#1F2937"
COLOR_PLANE = "#0072B2"
COLOR_CYLINDER = "#D55E00"
COLOR_DRAW_SHADE = "#E8EEF5"
COLOR_GRID = "#CBD5E1"
COLOR_MUTED = "#475569"


def format_deg(value):
    """Format an angle span cleanly for plot labels."""
    return f"{value:.1f}\u00b0" if value >= 1.0 else f"{value:.3f}\u00b0"


def load_trial(path):
    """Load one recorded surface rollout with allow_pickle=False."""
    with np.load(path, allow_pickle=False) as z:
        ink_uv = np.asarray(z["ink_uv"], dtype=float).copy()
        mark = np.asarray(z["mark"], dtype=bool).copy()
        axis = np.asarray(z["axis"], dtype=float).copy()
        time_s = np.asarray(z["time_s"], dtype=float).copy()
        phase = np.asarray(z["phase"], dtype=int).copy()
        phase_names = [str(name) for name in z["phase_names"]]
        sub = int(np.asarray(z["sub"]).item())
        surface_radius = float(np.asarray(z["surface_radius"]).item())
        source_xyt = json.loads(str(z["source_xyt_json"].item()))
        metadata = json.loads(str(z["metadata_json"].item()))

    if "draw" not in phase_names:
        raise ValueError(f"'draw' phase not found in {path.name}")
    draw_mask = np.repeat(phase == phase_names.index("draw"), sub)
    if len(draw_mask) != len(axis) or len(time_s) != len(axis) or len(mark) != len(axis):
        raise ValueError(f"Array length mismatch in {path.name}")

    ink_mm = ink_uv[mark] * 1000.0
    if not np.isfinite(ink_mm).all():
        raise ValueError(f"Non-finite contact coordinates for marked points in {path.name}")

    # Signed tilt of the pen axis in the cylinder cross-section (matches pilot/record.py).
    tilt_deg = np.degrees(np.arctan2(-axis[:, 1], -axis[:, 2]))
    draw_tilt = tilt_deg[draw_mask]
    if draw_tilt.size == 0 or not np.isfinite(draw_tilt).all():
        raise ValueError(f"Invalid drawing-phase tilt data in {path.name}")

    edges = np.flatnonzero(np.diff(np.r_[False, draw_mask, False]))
    dt = float(time_s[1] - time_s[0]) if len(time_s) > 1 else float(metadata.get("dt_s", 0.002))
    draw_intervals = [
        (float(time_s[start]), float(time_s[end - 1]) + dt)
        for start, end in zip(edges[0::2], edges[1::2])
    ]

    return dict(
        ink_mm=ink_mm,
        time_s=time_s,
        tilt_deg=tilt_deg,
        draw_mask=draw_mask,
        draw_min=float(draw_tilt.min()),
        draw_max=float(draw_tilt.max()),
        draw_span=float(np.ptp(draw_tilt)),
        draw_intervals=draw_intervals,
        surface_radius=surface_radius,
        source_xyt=source_xyt,
        metadata=metadata,
    )


def recover_source_strokes(source_xyt, span_mm):
    """Flip y and uniformly normalize raw Quick, Draw! x,y,t strokes to span_mm."""
    curves = []
    for stroke in source_xyt:
        if len(stroke) != 3:
            raise ValueError("Expected raw [x, y, t] stroke triples")
        x, y, t = stroke
        if not (len(x) == len(y) == len(t)) or len(x) == 0:
            raise ValueError("Expected nonempty equal-length x, y, t strokes")
        curves.append(np.column_stack((np.asarray(x, dtype=float), -np.asarray(y, dtype=float))))

    xy = np.concatenate(curves, axis=0)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite coordinates in source_xyt_json")
    span = float(np.ptp(xy, axis=0).max())
    if span <= 0.0:
        raise ValueError("Degenerate source sketch with zero span")
    mid = 0.5 * (xy.max(axis=0) + xy.min(axis=0))
    scale = span_mm / span
    return [(curve - mid) * scale for curve in curves]


def symmetric_ticks(half_extent):
    """Generate clean symmetric tick marks within [-half_extent, half_extent]."""
    step = 20 if half_extent >= 20 else 10
    limit = int(np.floor(half_extent / step)) * step
    return np.arange(-limit, limit + step, step)


def build_figure(trial_dir, output_path):
    """Load paired plane and cylinder trials and render comparison.png."""
    plane = load_trial(trial_dir / "plane.npz")
    cyl = load_trial(trial_dir / "cylinder.npz")

    meta = cyl["metadata"]
    category = meta.get("category", "sketch")
    key_id = str(meta.get("key_id", trial_dir.name))
    span_mm = float(meta.get("span_m", 0.052)) * 1000.0
    threshold_n = float(meta.get("threshold_N", 0.15))
    radius_mm = cyl["surface_radius"] * 1000.0 if np.isfinite(cyl["surface_radius"]) else 65.0

    source_curves = recover_source_strokes(plane["source_xyt"], span_mm)
    n_strokes = int(meta.get("strokes", len(source_curves)))

    all_uv = np.concatenate(
        [np.concatenate(source_curves, axis=0), plane["ink_mm"], cyl["ink_mm"]],
        axis=0,
    )
    pad_mm = 3.5
    u_half = float(np.abs(all_uv[:, 0]).max()) + pad_mm
    v_half = float(np.abs(all_uv[:, 1]).max()) + pad_mm
    if u_half < v_half:
        u_half = v_half
    v_half = max(v_half, 0.52 * u_half)

    # Deterministic layout in inches so titles, legend, labels, and footer never overlap.
    aspect_uv = u_half / v_half
    panel_h = float(np.clip(2.45 / max(aspect_uv, 1.0), 1.45, 2.00))
    panel_w = panel_h * aspect_uv
    gap_h = 0.40
    stack_h = 3.0 * panel_h + 2.0 * gap_h
    right_w = max(6.4, stack_h * 1.15)

    left_m = 0.72
    col_gap = 1.00
    right_m = 0.35
    top_m = 0.96
    bot_m = 0.88
    legend_strip = 0.38

    fig_w = left_m + panel_w + col_gap + right_w + right_m
    fig_h = bot_m + stack_h + top_m
    stack_top = bot_m + stack_h

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"] if Path("C:/Windows/Fonts/segoeui.ttf").is_file() else "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.6,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    def add_rect_axes(x_in, y_in, w_in, h_in, **kwargs):
        return fig.add_axes([x_in / fig_w, y_in / fig_h, w_in / fig_w, h_in / fig_h], **kwargs)

    y_c = bot_m
    y_b = y_c + panel_h + gap_h
    y_a = y_b + panel_h + gap_h

    ax_a = add_rect_axes(left_m, y_a, panel_w, panel_h)
    ax_b = add_rect_axes(left_m, y_b, panel_w, panel_h, sharex=ax_a, sharey=ax_a)
    ax_c = add_rect_axes(left_m, y_c, panel_w, panel_h, sharex=ax_a, sharey=ax_a)

    right_x = left_m + panel_w + col_gap
    right_h = stack_h - legend_strip
    ax_d = add_rect_axes(right_x, bot_m, right_w, right_h)

    u_ticks = symmetric_ticks(u_half)
    v_ticks = symmetric_ticks(v_half)

    for ax, title in (
        (ax_a, f'(a) Source sketch ("{category}", {span_mm:.0f} mm)'),
        (ax_b, "(b) Plane contact marks"),
        (ax_c, f"(c) Unrolled cylinder contact marks"),
    ):
        ax.set_xlim(-u_half, u_half)
        ax.set_ylim(-v_half, v_half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(u_ticks)
        ax.set_yticks(v_ticks)
        ax.grid(True, color=COLOR_GRID, linewidth=0.5, alpha=0.65, zorder=0)
        ax.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9, alpha=0.8, zorder=1)
        ax.set_ylabel("v (mm)")
        ax.set_title(title, loc="left", pad=6, fontweight="bold", color="#0F172A")

    for stroke in source_curves:
        ax_a.plot(
            stroke[:, 0],
            stroke[:, 1],
            color=COLOR_SOURCE,
            linewidth=1.6,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )

    ax_b.scatter(
        plane["ink_mm"][:, 0],
        plane["ink_mm"][:, 1],
        s=2.5,
        color=COLOR_PLANE,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    ax_c.scatter(
        cyl["ink_mm"][:, 0],
        cyl["ink_mm"][:, 1],
        s=2.5,
        color=COLOR_CYLINDER,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )

    ax_a.tick_params(labelbottom=False)
    ax_b.tick_params(labelbottom=False)
    ax_c.set_xlabel("u (mm)  [arc on cylinder]")

    # Right panel: signed pen-axis tilt over time.
    t_max = float(max(plane["time_s"][-1], cyl["time_s"][-1]))
    y_lo = float(min(plane["tilt_deg"].min(), cyl["tilt_deg"].min()))
    y_hi = float(max(plane["tilt_deg"].max(), cyl["tilt_deg"].max()))
    y_span = max(y_hi - y_lo, 1.0)
    y_min = y_lo - 0.16 * y_span
    y_max = y_hi + 0.10 * y_span
    label_y = y_lo - 0.08 * y_span

    min_sep = max(0.55, 0.05 * t_max)
    last_label_x = -np.inf
    for idx, (t0, t1) in enumerate(cyl["draw_intervals"], start=1):
        ax_d.axvspan(t0, t1, color=COLOR_DRAW_SHADE, linewidth=0, zorder=0)
        center = 0.5 * (t0 + t1)
        if (t1 - t0) >= 0.25 and (center - last_label_x) >= min_sep:
            ax_d.text(
                center,
                label_y,
                f"S{idx}",
                ha="center",
                va="center",
                fontsize=8.0,
                color=COLOR_MUTED,
                zorder=2,
            )
            last_label_x = center

    ax_d.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
    ax_d.plot(
        plane["time_s"],
        plane["tilt_deg"],
        color=COLOR_PLANE,
        linewidth=1.8,
        label=f"Plane (range {format_deg(plane['draw_span'])})",
        zorder=3,
    )
    ax_d.plot(
        cyl["time_s"],
        cyl["tilt_deg"],
        color=COLOR_CYLINDER,
        linewidth=1.8,
        label=f"Cylinder (range {format_deg(cyl['draw_span'])})",
        zorder=4,
    )

    # Dedicated right margin inside ax_d for the measured cylinder drawing-phase span bracket.
    bracket_x = t_max + 0.48
    guide_start = t_max + 0.08
    guide_end = bracket_x + 0.14
    for y_val in (cyl["draw_min"], cyl["draw_max"]):
        ax_d.plot(
            [guide_start, guide_end],
            [y_val, y_val],
            color=COLOR_CYLINDER,
            linestyle=":",
            linewidth=0.9,
            alpha=0.85,
            zorder=2,
        )
    ax_d.annotate(
        "",
        xy=(bracket_x, cyl["draw_max"]),
        xytext=(bracket_x, cyl["draw_min"]),
        arrowprops=dict(arrowstyle="<->", color=COLOR_CYLINDER, linewidth=1.2, shrinkA=0, shrinkB=0),
        zorder=4,
    )
    ax_d.text(
        bracket_x + 0.22,
        cyl["draw_max"] * 0.63,
        f"Tilt range\n{format_deg(cyl['draw_span'])}",
        ha="left",
        va="center",
        fontsize=8.3,
        color=COLOR_CYLINDER,
        fontweight="bold",
        linespacing=1.25,
    )

    ax_d.set_xlim(-0.25, t_max + 2.25)
    ax_d.set_ylim(y_min, y_max)
    tick_step = 2 if t_max <= 16 else 5
    ax_d.set_xticks(np.arange(0, int(np.floor(t_max)) + 1, tick_step))
    ax_d.grid(True, axis="y", color=COLOR_GRID, linewidth=0.5, alpha=0.65, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel(r"Pen tilt (degrees)")

    handles, labels = ax_d.get_legend_handles_labels()
    handles.append(Patch(facecolor=COLOR_DRAW_SHADE, edgecolor="#CBD5E1", linewidth=0.6))
    labels.append("Drawing phase")
    ax_d.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0.0,
    )

    # Align panel (d) title baseline directly with panel (a) title baseline.
    title_y = (stack_top + 6.0 / 72.0) / fig_h
    fig.text(
        right_x / fig_w,
        title_y,
        "(d) Signed pen-axis tilt in cylinder cross-section",
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="#0F172A",
    )

    # Header and footer metadata.
    fig.text(
        left_m / fig_w,
        (fig_h - 0.22) / fig_h,
        "Pen tilt while drawing the same sketch on two surfaces",
        ha="left",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        left_m / fig_w,
        (fig_h - 0.49) / fig_h,
        (
            f'MuJoCo simulated expert, one paired trial \u2014 "{category}" '
            f"(key_id {key_id}, {n_strokes} strokes, {span_mm:.0f} mm span, R = {radius_mm:.0f} mm)"
        ),
        ha="left",
        va="top",
        fontsize=9.3,
        color=COLOR_MUTED,
    )
    fig.text(
        left_m / fig_w,
        0.18 / fig_h,
        (
            "Source adapted from Google Quick, Draw! (CC BY 4.0). "
            f"Each dot marks a simulated contact with normal force \u2265 {threshold_n:.2f} N."
        ),
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=COLOR_MUTED,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-dir", type=Path, default=DEFAULT_TRIAL_DIR)
    parser.add_argument("--output", type=Path, help="Defaults to <trial-dir>/comparison.png")
    args = parser.parse_args()

    output_path = args.output if args.output is not None else args.trial_dir / "comparison.png"
    build_figure(args.trial_dir, output_path)


if __name__ == "__main__":
    main()
