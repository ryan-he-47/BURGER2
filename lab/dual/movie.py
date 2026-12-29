"""Silent instrumented movies of verified physics logs. No scripted arm motion."""
import argparse
import os
import subprocess
import shutil
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rig import DT, SUB, OUT, ROOT
from view import ReplayView, find
from tasks import write_json
from paths import PHASES, DRAW

BG = "#0e1b26"
PANEL = "#192c3b"
MUTED = "#a7bfcd"
TEXT = "#f1f5f7"
AQUA = "#6de1ce"
AMBER = "#f8bc6b"
FPS = 25
STRIDE = 40  # Each frame has a visible simulation time. Fixed 2x playback.
STAGES = dict(rest="Ready", reach="Reach", close="Close gripper", clamp="Check grasp",
              raise_="Lift", hold="Hold", unwind="Withdraw pen", lower="Lower object",
              land="Set down", open="Open gripper", retreat="Retreat", restored="Released")
STAGES["raise"] = STAGES.pop("raise_")
STAGES.update(present="Present surface", restore="Return orientation")
STAGES["withdraw"] = "Withdraw pen"
PHASE = dict(approach="Approach", settle="Establish contact", draw="Draw", lift="Lift pen", travel="Move pen")


@lru_cache(maxsize=40)
def font(size, weight="regular"):
    files = dict(regular="segoeui.ttf", bold="segoeuib.ttf", mono="CascadiaMono.ttf")
    return ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"/files[weight]), size)


def label(d, xy, text, size=20, color=TEXT, weight="regular", anchor="lm"):
    d.text(xy, text, fill=color, font=font(size, weight), anchor=anchor)


def encode_cmd(path, w, h, fps, crf=18):
    exe = os.getenv("FFMPEG") or shutil.which("ffmpeg") or r"ffmpeg"
    return [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "3", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]


class Monitor:
    def __init__(self, view):
        self.v = v = view
        t = v.poses["T_WO"]
        self.roll = np.degrees(np.unwrap(np.arctan2(t[:, 2, 1], t[:, 2, 2])))
        c = t[:, :3, 3]-v.entry["cfg"]["radius_m"]*t[:, :3, 2]
        self.lift = (c[:, 2]-c[0, 2])*1000
        self.n = len(t)
        self.nstrokes = int(v.plan["stroke"].max()+1)
        self.refs = np.flatnonzero(v.plan["stage"]=="write")
        self.blank = self.base()

    def base(self):
        v = self.v
        im = Image.new("RGB", (1600, 900), BG)
        d = ImageDraw.Draw(im)
        e = v.entry
        app = e["asset"]=="ycb_apple"
        noun = "apple" if app else "bottle"
        prompt = f'Draw a {e["size"]} {e["category"]} in the {e["position"]} of the square on the {noun}.'
        label(d, (38, 30), "BURGER2    /    BIMANUAL SURFACE DRAWING", 17, AQUA, "bold")
        label(d, (36, 73), prompt, 34, TEXT, "bold")
        label(d, (1560, 33), "MuJoCo    /    2× playback", 20, MUTED, "regular", "rm")
        label(d, (1560, 72), "YCB apple" if app else "GSO bottle", 23, TEXT, "bold", "rm")
        d.rounded_rectangle((36, 642, 931, 850), 14, fill=PANEL)
        d.rounded_rectangle((949, 642, 1564, 850), 14, fill=PANEL)
        label(d, (57, 676), "Pen force", 20, TEXT, "bold")
        label(d, (57, 769), "Object roll", 20, TEXT, "bold")
        label(d, (975, 676), "PHASE", 15, MUTED, "bold")
        label(d, (975, 755), "LIFT", 15, MUTED, "bold")
        label(d, (1143, 755), "FINGER FORCES", 15, MUTED, "bold")
        label(d, (1380, 755), "SIM TIME", 15, MUTED, "bold")
        d.line((971, 726, 1543, 726), fill="#304757", width=1)
        for x in (210, 385, 560, 735, 910):
            d.line((x, 666, x, 821), fill="#2d4553", width=1)
            label(d, (x, 833), f'{(x-210)*self.n*DT/700:.0f}s', 13, MUTED, "mono", "mm")
        for y in (725, 782):
            d.line((210, y, 910, y), fill="#54707b")
        label(d, (38, 875), "Contact marks in object coordinates    /    State sampled at 500 Hz    /    Joint targets at 20 Hz",
              16, MUTED)
        label(d, (1560, 875), "Action replay verified", 16, AQUA, "bold", "rm")
        return im

    def make(self, i):
        v, a = self.v, self.v.a
        j = i//SUB
        stage = v.plan["stage"][j]
        status = STAGES.get(stage)
        if stage == "write":
            stroke = v.plan["stroke"][j]+1
            status = f'{PHASE[PHASES[v.plan["phase"][j]]]}   ·   Stroke {stroke} of {self.nstrokes}'
        im = self.blank.copy()
        d = ImageDraw.Draw(im)
        main = v.render(i, "wide", show_guide=False)
        at_end = stage in ("retreat", "restored")
        macro = stage == "write" or stage == "unwind"
        name = "patch" if at_end else ("macro" if macro else "hands")
        inset = v.render(i, name)
        for x, w, plot, title in ((36,896,main,"Scene camera"),
                                  (949,615,inset,{"macro":"Object-tracking camera", "patch":"Surface inspection",
                                                  "hands":"Grasp camera"}[name])):
            im.paste(ImageOps.fit(plot, (w, 513), method=Image.Resampling.LANCZOS), (x, 111))
            margin = int(font(17, "bold").getlength(title))+30
            d.rounded_rectangle((x+14, 125, x+14+margin, 159), 8, fill=BG)
            label(d, (x+29, 141), title, 17, TEXT, "bold")
        label(d, (975, 704), status, 24, AQUA, "bold")
        label(d, (975, 797), f"{self.lift[i]:.1f} mm", 25, TEXT, "mono")
        left, right = a["pad_N"][i]
        label(d, (1143, 797), f"{left:.1f} / {right:.1f} N", 23, TEXT, "mono")
        label(d, (1380, 797), f"{i*DT:05.2f} s", 24, TEXT, "mono")
        label(d, (57, 711), f'{a["fn"][i]:.2f} N', 24, AMBER, "mono")
        label(d, (57, 801), f"{self.roll[i]:+.1f}°", 24, AQUA, "mono")
        ids = np.unique(np.r_[np.arange(0, i, max(1, self.n//1450)), i])
        x = 210+ids*700/self.n
        d.line((x[-1], 664, x[-1], 820), fill="#7390a2", width=2)
        for seq, factor, offset, color in ((a["fn"], 42, 725, AMBER), (self.roll, 1.65, 782, AQUA)):
            y = offset - factor*seq[ids]
            if len(ids)>1:
                d.line(list(zip(x, y)), width=3, fill=color)
            d.ellipse((x[-1]-4,y[-1]-4,x[-1]+4,y[-1]+4), fill=color)
        return im


def movie(task, poster=False, root=OUT):
    entry = find(task, root)
    if not entry["accepted"]:
        raise ValueError("Do not present rejected trials as successful demos")
    dest = root/"demo"
    dest.mkdir(exist_ok=True)
    base = entry["asset"]+"_"+entry["category"].replace(" ", "_")+"_"+entry["mode"]
    with ReplayView(entry, root, w=912, h=548) as view:
        panel = Monitor(view)
        k = np.flatnonzero(view.plan["phase"] == DRAW)
        cover = k[int(.90*len(k))]*SUB
        panel.make(cover).save(dest/(base+".png"))
        for i, title in [(0, "before"), (panel.n-1, "after")]:
            pic = view.render(i, "patch")
            ImageOps.fit(pic, (512,512), method=Image.Resampling.LANCZOS).save(dest/(base+"_"+title+".png"))
        if poster:
            return
        indices = list(range(0, panel.n, STRIDE))
        tmp = dest/(base+".part.mp4")
        proc = subprocess.Popen(encode_cmd(tmp, 1600, 900, FPS), stdin=subprocess.PIPE)
        try:
            for k, i in enumerate(indices):
                proc.stdin.write(panel.make(i).tobytes())
                if k % 100 == 0:
                    print(base, k, "/", len(indices), flush=True)
        finally:
            proc.stdin.close()
            code = proc.wait()
        if code:
            raise RuntimeError(f"encoder exit {code}")
        tmp.replace(dest/(base+".mp4"))
        write_json(dest/(base+".json"), dict(id=entry["id"], fps=FPS, stride=STRIDE,
                   physics_dt_s=DT, frames=len(indices), first_physics_step=0,
                   source_sha256=entry["replay"], visible_ink="mark time < frame time",
                   note="Presentation only. Macro follows the measured scan frame. Inspection hides robot."))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("tasks", nargs="+")
    a.add_argument("--poster", action="store_true")
    opt = a.parse_args()
    for task in opt.tasks:
        movie(task, opt.poster)
