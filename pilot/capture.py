"""Capture paired MuJoCo control replays at real time. Requires FFmpeg with libx264."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera import View, W, H
from paths import ROOT, normalize

SIZE = (1600, 900)
FPS = 25
DARK = "#182f3e"
MUTED = "#475e6a"
ACCENT = "#b94519"
DEFAULT = ROOT.parent / "output" / "pilot" / "6591076297080832"


@lru_cache(None)
def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), size)


def compose(flat, curved, renderers, meta, sketch, phase, ordinal, timestamp, duration):
    page = Image.new("RGB", SIZE, "#f7f8f6")
    page.paste(curved.render(renderers[1], wide=True), (46, 132))
    page.paste(flat.render(renderers[0]), (728, 132))
    page.paste(curved.render(renderers[1]), (728, 496))
    draw = ImageDraw.Draw(page)

    def text(x, y, message, size, color=DARK, bold=False, anchor="lm"):
        draw.text((x, y), message, fill=color, font=font(size, bold), anchor=anchor)

    text(46, 36, "BURGER2     /     SIMULATED EXPERT", 19, ACCENT, True)
    text(44, 83, "One sketch, two surfaces", 48, DARK, True)
    # This small static source thumbnail is separate from all simulator cameras.
    text(876, 64, "Source sketch", 22, MUTED, anchor="rm")
    thumb = Image.new("RGB", (640, 376), "#f7f8f6")
    src = ImageDraw.Draw(thumb)
    for line in sketch:
        pts = line * [10200, -10200] + [320, 188]
        src.line(list(map(tuple, pts)), fill=DARK, width=11, joint="curve")
    page.paste(thumb.resize((160, 94), Image.Resampling.LANCZOS), (895, 18))
    draw.line((1088, 31, 1088, 100), fill="#bdc8cd", width=2)
    text(1124, 46, f"STROKE  {ordinal} / {meta['strokes']}", 19, MUTED, True)
    names = dict(approach="Lowering", settle="Preloading", draw="Drawing",
                 lift="Lifting", travel="Repositioning")
    text(1123, 83, names[phase], 28, DARK, True)
    text(1554, 64, f"{timestamp:05.2f} s", 36, DARK, True, "rm")
    text(46, 814, "Panda arm", 25, DARK, True)
    text(698, 814, "Fixed cylinder  /  spring-loaded pen", 22, MUTED, anchor="rm")
    for label, view, ypos in [("Plane", flat, 451), ("Cylinder", curved, 814)]:
        text(728, ypos, label, 25, DARK, True)
        angle = view.tilt if abs(view.tilt) >= .05 else 0.
        text(1554, ypos, f"Pen tilt   {angle:.1f}°", 24, ACCENT if view is curved else DARK,
             True, "rm")
    draw.line((46, 849, 1554, 849), fill="#ced7da", width=4)
    draw.line((46, 849, 46 + round(1508 * timestamp/duration), 849), fill=ACCENT, width=4)
    text(46, 875, f"MuJoCo {mj.__version__}    /    Contact marks at {meta['threshold_N']:.2f} N and above",
         18, MUTED)
    text(1554, 875, "Adapted from Google Quick, Draw! (CC BY 4.0)    /    MuJoCo Menagerie",
         18, MUTED, anchor="rm")
    return page


def capture(folder, ffmpeg, preview):
    with ExitStack() as stack:
        data = [stack.enter_context(np.load(folder/f"{s}.npz", allow_pickle=False))
                for s in ("plane", "cylinder")]
        flat, curved = (View(z) for z in data)
        renderers = [stack.enter_context(mj.Renderer(v.m, width=W, height=H,
                                                     max_geom=len(v.saved_force)+100))
                     for v in (flat, curved)]
        a, b = data
        for field in ("time_s", "phase", "stroke", "sub", "source_xyt_json"):
            if not np.array_equal(a[field], b[field]):
                raise ValueError(f"Paired capture needs identical {field}")
        meta = json.loads(str(a["metadata_json"]))
        sketch = normalize({"drawing": json.loads(str(a["source_xyt_json"]))})
        ts, sub = a["time_s"], int(a["sub"])
        phases, names, strokes = a["phase"], a["phase_names"], a["stroke"]
        duration = len(ts) * float(a["dt"])
        indices = np.rint(np.arange(0, duration, 1/FPS) / float(a["dt"])).astype(int)
        if preview is not None:
            if not 0 <= preview <= duration:
                raise ValueError("Preview time must fall within the recording")
            indices = [min(len(ts)-1, round(preview/float(a["dt"])))]
        else:
            video = folder / "simulation.mp4"
            process = stack.enter_context(subprocess.Popen(
                [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "-",
                 "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)],
                stdin=subprocess.PIPE))
        for frame, i in enumerate(indices):
            flat.advance(i)
            curved.advance(i)
            j = i // sub
            page = compose(flat, curved, renderers, meta, sketch, names[phases[j]],
                           strokes[j]+1, ts[i], duration)
            if preview is not None:
                page.save(folder/"preview.png")
                return
            if frame == int(.84*len(indices)):
                page.save(folder/"preview.png")
            process.stdin.write(page.tobytes())
            if frame % 50 == 0:
                print(f"Frame {frame+1}/{len(indices)} at {ts[i]:.2f} s", flush=True)
        for view in flat, curved:
            view.advance(len(ts)-1)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg could not encode the recording")
        print(video, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-dir", type=Path, default=DEFAULT)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--preview", type=float, help="Save one diagnostic frame at this time (s)")
    args = parser.parse_args()
    capture(args.trial_dir, args.ffmpeg, args.preview)
