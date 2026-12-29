"""Regenerate the audit report and tolerance curves from the six archived runs."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bundle import BASE, FPS, load_run, write_json
from metrics import evaluate
from paths import DRAW, TRAVEL, lift


def layout(root, runs, training):
    """Only the first two columns contain inputs. Ink is a privileged diagnostic."""
    import pyarrow.parquet as pq
    from PIL import Image
    mapping = json.loads((training/"mapping.json").read_text("utf-8"))
    first = {}
    for shard in sorted((training/"lerobot"/"data").rglob("*.parquet")):
        subset = pq.read_table(shard, filters=[("frame_index", "=", 0)])
        for row in subset.to_pylist():
            idx = mapping[row["episode_index"]]["id"]
            first[idx] = [np.asarray(Image.open(BytesIO(row["observation.images."+cam]["bytes"])))
                          for cam in ("front","wrist")]
    fig = plt.figure(figsize=(13.6, 7.0), facecolor="white")
    fig.text(.043, .922, "Identical starting views, different drawing requests", weight="bold", fontsize=21)
    fig.text(.043, .862, "Two camera inputs at reset", color="#136d77", weight="bold", fontsize=13)
    fig.text(.521, .862, "Contact marks after expert execution", color="#84402e", weight="bold", fontsize=13)
    titles = ("Front camera", "Wrist camera", "Draw a fish", "Draw a smiley face")
    for j,title in enumerate(titles):
        fig.text(.043 + j*.239, .811, title, fontsize=12)
    for i,(a,b) in enumerate((("e000","e001"), ("e002","e005"))):
        bottom = .458-i*.361
        fig.text(.024,bottom+.159,("Plate","Cylinder")[i], ha="center", va="center",
                 rotation=90, fontsize=12, weight="bold")
        for col in range(4):
            ax = fig.add_axes([.043+col*.239,bottom,.222,.322])
            if col < 2:
                np.testing.assert_array_equal(first[a][col],first[b][col])
                ax.imshow(first[a][col])
                ax.axis("off")
            else:
                r = runs[(a,b)[col-2]]
                ax.set(xlim=(-38,38),ylim=(-28.5,28.5),xticks=[],yticks=[],aspect="equal",
                       facecolor="#f6f2e8")
                ax.spines[:].set_visible(False)
                ax.scatter(*(r["ink_uv"][r["mark"]]*1000).T, s=2.8, linewidths=0, color="#193b60")
    fig.text(.043,.037,"MuJoCo expert  /  The two right panels show unwrapped marks for diagnosis only.  /  Adapted from Google Quick, Draw! (CC BY 4.0)", fontsize=10)
    fig.savefig(root / "observations.png", dpi=140)
    plt.close(fig)


def sanity_checks(run):
    """Corrupt copies of a log for unit tests only. Never count them as rollouts."""
    score = evaluate(run)
    empty = dict(run, mark=np.zeros_like(run["mark"]), fn=np.zeros_like(run["fn"]))
    result = evaluate(empty)
    assert result["target_coverage_ratio"] == 0 and result["excess_ink_ratio"] is None
    assert result["target_to_ink_p95_mm"] is None and result["draw_force_in_band_ratio"] == 0
    false_ink = dict(run, mark=run["mark"].copy(), ink_uv=run["ink_uv"].copy())
    travel = np.repeat(run["phase"] == TRAVEL, int(run["sub"]))
    false_ink["mark"][travel] = True
    false_ink["ink_uv"][travel] = [.052, .030]
    bad = evaluate(false_ink)
    assert bad["excess_ink_ratio"] > score["excess_ink_ratio"]
    assert bad["travel_mark_ratio"] == 1. and bad["ink_cell_count"] == score["ink_cell_count"] + 1
    high = evaluate(dict(run, fn=run["fn"] * 5))
    assert high["target_coverage_ratio"] == score["target_coverage_ratio"] and high["overload_ms"] > 0
    drift = evaluate(dict(run, ink_uv=run["ink_uv"] + [.004, 0]))
    assert drift["target_coverage_ratio"] < score["target_coverage_ratio"]
    assert drift["draw_force_in_band_ratio"] == score["draw_force_in_band_ratio"]
    no_target = evaluate(dict(run, phase=np.full_like(run["phase"], TRAVEL)))
    assert no_target["target_coverage_ratio"] is None and no_target["excess_ink_ratio"] == 1
    dot = evaluate(dict(run, uv=np.zeros_like(run["uv"])))
    assert dot["point_targets"] == 3 and dot["target_coverage_ratio"] is None
    return ["no ink", "repeated stray mark", "overpressure", "4 mm offset", "no reference", "dots"]


def actual_axes(r):
    """Error at the actual loaded contact, separate from sampled reference normals."""
    valid = r["mark"] & np.repeat(r["phase"] == DRAW, int(r["sub"]))
    if not valid.any():
        return None
    _, n = lift(r["ink_uv"][valid], str(r["shape"]))
    n = n @ r["T_world_object"][0,:3,:3].T
    angles = np.rad2deg(np.arccos(np.clip((-n * r["axis"][valid]).sum(1), -1, 1)))
    return float(np.percentile(angles, 95))


def chart(root, runs, table):
    ids = ("e002", "e003", "e004")
    labels = ("Nominal height", "1.8 mm lower", "1.8 mm lower")
    subtitles = ("Force feedback", "Fixed preload", "Force feedback")
    colors = ("#126F88", "#A94129", "#6A49A8")
    plt.rcParams.update({"font.family": "Segoe UI" if Path("C:/Windows/Fonts/segoeui.ttf").exists()
                         else "DejaVu Sans", "text.color": "#163448", "axes.labelcolor": "#365166",
                         "xtick.color": "#365166", "ytick.color": "#365166", "font.size": 11})
    fig = plt.figure(figsize=(12, 7.05), facecolor="white")
    fig.text(.055,.925,"Does restoring contact restore drawing accuracy?",fontsize=21,weight="bold")
    fig.text(.055,.87,"Same fish, cylinder and planned path. Only the surface height and force feedback change.",
             fontsize=12)
    ax = fig.add_axes([.09,.167,.56,.58])
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlim(0,1)
    ax.set_ylim(-2,104)
    ax.set_ylabel("Target stroke length covered (%)")
    ax.set_xlabel("Allowed distance from a contact mark (mm)")
    ax.set_yticks([0,25,50,75,100])
    ax.grid(axis="y",color="#e7ecef")
    for x in (.15,.75):
        ax.axvline(x,color="#8a9aaa",lw=1,ls="--")
        ax.text(x,108,f"{x:.2f} mm",ha="center",color="#445a6b")
    for j,(eid,lab,sub,col) in enumerate(zip(ids,labels,subtitles,colors)):
        r = runs[eid]
        xs = np.linspace(0,1,101)
        ys = [100*evaluate(r, tolerance_mm=v)["target_coverage_ratio"] for v in xs]
        ax.plot(xs,ys,color=col,lw=2.7)
        for x in (.15,.75):
            y = ys[round(100*x)]
            ax.scatter(x,y,s=35,color=col,zorder=5)
            if x == .15 and y > 0:
                ax.text(x+.028,y-4,f"{y:.1f}%",color=col,ha="left",va="top",weight="bold")
        iy = .675-.225*j
        fig.text(.70,iy+.102, lab+"  /  "+sub,weight="bold",fontsize=11.5,color=col)
        mini = fig.add_axes([.69,iy-.055,.156,.135])
        mini.set(xlim=(-29,29),ylim=(-15,15))
        mini.set_aspect("equal")
        mini.axis("off")
        ink = r["ink_uv"][r["mark"]]*1000
        if len(ink):
            mini.scatter(*ink.T,s=1.8,c=col,linewidths=0)
        else:
            mini.text(0,0,"No marks",ha="center",va="center",color=col)
        fig.text(.858,iy+.02,f"{table[eid]['peak_force_N']:.2f} N",weight="bold",color=col,fontsize=14)
        fig.text(.858,iy-.017,"Peak force",fontsize=10)
    fig.text(.055,.028,"MuJoCo simulated expert   /   One paired example   /   Ink from contacts ≥ 0.15 N   /   Adapted from Google Quick, Draw! (CC BY 4.0)",fontsize=10)
    fig.savefig(root / "tolerance.png", dpi=170)
    plt.close(fig)


def audit(root):
    pairs = json.loads((root/"tasks.json").read_text("utf-8"))
    assert len({p["id"] for p in pairs}) == len(pairs) == 10
    for p in pairs:
        assert p["a"]["en"] != p["b"]["en"] and p["a"]["zh"] != p["b"]["zh"]
        assert set(p["change"]) == {k for k in ("pattern","carrier","region")
                                   if p["a"]["target"][k] != p["b"]["target"][k]}
    idx = json.loads((root/"index.json").read_text("utf-8"))
    table, runs = {}, {}
    for e in idx["episodes"]:
        folder = root/"runs"/e["id"]
        r = runs[e["id"]] = load_run(folder)
        assert e["status"] == "replayed" and len(r["fn"]) == e["frames"]*int(r["sub"])
        assert np.isclose(float(r["dt"])*int(r["sub"])*FPS, 1.)
        T = r["T_world_object"][0]
        world = r["contact_local"] @ T[:3,:3].T + T[:3,3]
        np.testing.assert_allclose(world, r["contact_world"], equal_nan=True, atol=1e-10)
        np.testing.assert_array_equal(r["mark"], r["fn"] >= .15)
        for field in ("qpos","action","ctrl","qvel","axis","fn"):
            assert np.isfinite(r[field]).all()
        scores = table[e["id"]] = evaluate(r)
        scores["coverage_at_0.15mm"] = evaluate(r, .15)["target_coverage_ratio"]
        scores["contact_normal_p95_deg"] = actual_axes(r)
        write_json(folder/"metrics.json", scores)
    for eid, r in runs.items():
        np.testing.assert_array_equal(r["qpos"][0], runs["e000"]["qpos"][0])
        np.testing.assert_array_equal(r["qvel"][0], runs["e000"]["qvel"][0])
    for eid in ("e003","e004"):
        np.testing.assert_array_equal(runs[eid]["qref"], runs["e002"]["qref"])
    probes = sanity_checks(runs["e002"])
    write_json(root/"audit.json", dict(checked_pairs=len(pairs), common_initial_state=True,
               same_cylinder_fish_reference=True, metric_unit_tests=probes, scores=table))
    chart(root, runs, table)
    print(f"Checked {len(runs)} runs, {len(pairs)} task pairs and {len(probes)} metric probes.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=BASE)
    ap.add_argument("--training", type=Path)
    args = ap.parse_args()
    audit(args.root)
    tr = args.training or args.root/"training"
    if (tr/"verified.json").exists():
        layout(args.root, {d.name: load_run(d) for d in (args.root/"runs").iterdir() if d.is_dir()}, tr)
