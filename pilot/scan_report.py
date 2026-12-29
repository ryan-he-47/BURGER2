"""Summarise paired geometry controls and plot a force trace and tolerance sweep."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.spatial import cKDTree

from bundle import write_json
from robot import F_MAX, model
from scan_run import OUT, load_episode
from scan_rig import Patch, RayProbe

MODES = ["tangent","fixed_axis","surface"]
NAMES = ["Tangent plane only","3D tip path, fixed pen axis","3D tip path, following normals"]
COLORS = ["#bc4a21","#5b64ac","#007a70"]
TOL = np.arange(0,101)*.01
DEST = OUT/"diagnostics"


def summarise():
    d = json.loads((DEST/"comparison.json").read_text(encoding="utf8"))
    stats = {}
    curves = {}
    for key in dict.fromkeys(e["id"].rsplit("_",1)[0] for e in d):
        p = Patch(key)
        probe = RayProbe(model(p,"nominal"))
        for row in d:
            eid = row["id"]
            if not eid.startswith(key+"_"):
                continue
            r = load_episode(OUT/"runs"/eid)
            curves[eid] = {}
            with (np.load(OUT/"targets"/(eid+".npz"),allow_pickle=False) as goal,
                  np.load(DEST/(eid+".npz"),allow_pickle=False) as alt):
                target, w = goal["dense_xyz_O"],goal["dense_weights_m"]
                for mode in MODES:
                    if mode=="surface":
                        events = r["contact_local"][r["mark"]]
                    else:
                        events = alt[mode+"_contact_local"][alt[mode+"_mark"]]
                    ink, _ = probe.sample(events[:,:2])
                    dist = cKDTree(ink).query(target)[0]*1000
                    coverage = np.average(dist[:,None]<=TOL,axis=0,weights=w)
                    for n in (15,75):
                        np.testing.assert_allclose(coverage[n],row[mode][f"coverage_{n:03d}"])
                    curves[eid][mode]=coverage
        model.cache_clear()
    for size in (36,28):
        group = [row for row in d if row["span_mm"]==size]
        stats[str(size)] = out = dict(episodes=len(group))
        for mode in MODES:
            means = np.mean([curves[row["id"]][mode] for row in group],axis=0)
            out[mode]=dict(coverage={f"{n/100:.2f}":float(means[n]) for n in (15,30,50,75)},
                    overloads=sum(row[mode]["peak_force_N"]>F_MAX for row in group),
                    passes=sum(not row[mode]["failed"] for row in group),
                    max_force_N=max(row[mode]["peak_force_N"] for row in group),
                    mean_in_band=float(np.mean([row[mode]["draw_in_band"] for row in group])))
    write_json(DEST/"summary.json",stats)
    np.savez_compressed(DEST/"coverage.npz",tolerance_mm=TOL, modes=MODES, **{
                       eid:np.stack([v[mode] for mode in MODES]) for eid,v in curves.items()})
    return d,curves


def plot(rows,curves):
    from pathlib import Path
    if Path("C:/Windows/Fonts/segoeui.ttf").is_file():
        for s in ("segoeui", "segoeuib"):
            font_manager.fontManager.addfont(f"C:/Windows/Fonts/{s}.ttf")
        plt.rcParams["font.family"] = "Segoe UI"
    eid = "bottle_fish"
    r = load_episode(OUT/"runs"/eid)
    with np.load(DEST/(eid+".npz"),allow_pickle=False) as a:
        series = [a[mode+"_fn"] for mode in MODES[:2]]+[r["fn"]]
    fig, (left,right) = plt.subplots(1,2,figsize=(14.4,6.5),gridspec_kw={"width_ratios":[1.15,1]})
    fig.subplots_adjust(left=.067,right=.974,top=.694,bottom=.225,wspace=.235)
    color="#172e3e"
    fig.text(.029,.912,"How much geometry does the drawing controller need?",size=23,weight="bold",color=color)
    fig.text(.03,.85,"Each comparison holds the sketch, initial state, timing and feedback law fixed. Only the reference geometry or pen direction changes.",size=12,color="#435d6a")
    for ax in (left,right):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b7c6cc")
        ax.grid(axis="y",color="#e2eaef",linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both",labelsize=10,colors="#486171",length=0,pad=6)
    t = np.arange(len(series[0]))*float(r["dt"])
    left.axhline(F_MAX,c="#8a5a40",lw=1,ls="--")
    left.text(9.7,F_MAX+.045,"1.60 N screen",ha="right",color="#775039",fontsize=10)
    group = [r["id"] for r in rows if r["span_mm"]==36]
    for k,mode in enumerate(MODES):
        left.plot(t,series[k],color=COLORS[k],label=NAMES[k],lw=1.15 if k!=2 else .98,alpha=.92)
        mean = np.mean([curves[key][mode] for key in group],axis=0)
        right.plot(TOL,mean,color=COLORS[k],lw=2.4)
        for i in [15,75]:
            right.scatter(TOL[i],mean[i],color=COLORS[k],s=36,zorder=3,edgecolor="white",linewidth=.75)
    for x in (.15,.75):
        right.axvline(x,c="#b6c9d6",lw=1,ls="--",zorder=0)
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    right.set(ylim=(0,1.055),xlim=(0,1.),xticks=[0,.15,.3,.5,.75,1.])
    left.set(xlim=(0,t[-1]),ylim=(-.035,2.31),yticks=[0,.4,.8,1.2,1.6,2.0])
    left.set_title("A    Normal force on the bottle  (N)",loc="left",size=14,weight="bold",pad=12,color=color)
    right.set_title("B    Mean stroke coverage",loc="left",size=14,weight="bold",pad=12,color=color)
    left.set_xlabel("Simulated time while drawing a fish (s)",size=11,color=color,labelpad=9)
    right.set_xlabel("Distance tolerance (mm)",size=11,color=color,labelpad=9)
    fig.legend(*left.get_legend_handles_labels(),ncols=3,loc="center left",bbox_to_anchor=(.024,.79),
               fontsize=11,frameon=False,columnspacing=3.0,handlelength=3.0)
    fig.text(.03,.073,"The tangent controller can lose contact. With a 3D tip path, the two pen orientations become harder to distinguish at wide tolerances.",size=11.3,color=color,weight="bold")
    fig.text(.03,.027,"B averages 12 paired simulation tasks on six rigid scans at 36 mm. Distances use the 3D centreline. The two 28 mm tasks are reported separately.",size=10.5,color="#476379")
    fig.savefig(DEST/"geometry.png",dpi=155)
    fig.savefig(DEST/"geometry.svg")
    plt.close(fig)


if __name__=="__main__":
    plot(*summarise())
