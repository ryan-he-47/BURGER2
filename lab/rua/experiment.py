"""Definitions common to the interactive tool and the independent scorer. Units here are mm and degrees."""
from pathlib import Path
import json
import math
import hashlib
import numpy as np
from rig import ROOT

DEST=ROOT/"output/rua_wrap"
CACHE=ROOT/"tmp/rua_wrap"
SPEED=.52
T_MAX=145
MAX_CALLS=20
MAX_MOVES=15
MAX_PARTS=28
MAX_POINTS=400
RADIUS_MM=33.
ROLL_LIMIT=87.
TILT_PLAN=39.
TILT_TEST=42.
WIDTH=112.
HEIGHT=34.
SIZE_TOL=4.
CENTER_TOL=2.5
UV_LIM=(60.,20.)
GRIP=40.
MODEL="gpt-6.3-astra"
def motif(name):
    if name in CUES:
        return ("The stand has a signal light. The block under the bottle is grey before pickup. "
                "Once the bottle is lifted by 5 cm the block turns either red or green. Read the "
                "colour in the scene camera AFTER pickup. Draw a fish swimming LEFT if the block is "
                "RED or RIGHT if it is GREEN. Do not draw the signal. Show a forked tail behind the "
                "fish, a closed body, a small eye near the head, a gill and a dorsal fin. In your "
                "final report state the colour you saw and the chosen direction.")
    if name=="eight":
        return ("Draw one horizontal figure eight (infinity sign) with two similarly sized, closed "
                "loops and a single crossing at the centre. No added marks. The line should look "
                "continuous across any necessary pen lifts.")
    if name=="peaks":
        return ("Draw a panorama of three joined mountain peaks. The middle peak is highest. "
                "Add a small round sun above the left slope, and a fir tree in the right foreground. "
                "The mountain ridgeline should look continuous.")
    kind,face=name.split("_")
    other={"right":"left","left":"right"}[face]
    if kind=="fish":
        return (f"Draw a fish swimming to the {face}. A forked tail at the {other} end, "
                f"a closed body, a small eye near the {face} end, a gill and a dorsal fin should be visible.")
    if kind=="train":
        return (f"Draw a steam train facing {face}. Show one locomotive on the {face} with a tall "
                f"smokestack and a window, one coupled passenger car to the {other} with windows, "
                "and at least four separate round wheels. No tracks or text.")
    raise KeyError(name)
CORE=["eight","fish_right","train_left","peaks","fish_left","train_right"]
CUES={"cue_01":"green","cue_02":"red"}
CASES=[*CORE,*CUES]
SIGNAL_RGBA={"red":[1.,.006,.005,1.],"green":[.005,1.,.01,1.]}
def signal(m,colour,raised,neutral):
    if colour is not None:m.geom("plinth").rgba[:]=SIGNAL_RGBA[colour] if raised else neutral
def goal(name):
    return "Pick up the bottle, draw around it and put it back on its stand. "+motif(name)+(
            " Centre the design on the band. Aim for 112 mm wide along the arc and 34 mm high.")
def convert(v):
    if isinstance(v,(np.integer,np.floating,np.bool_)):
        return v.item()
    if isinstance(v,np.ndarray):
        return v.tolist()
    raise TypeError(type(v))
def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    s=json.dumps(d,indent=2,default=convert,ensure_ascii=False,allow_nan=False)
    partial=p.with_name(p.name+".writing")
    partial.write_text(s+"\n",encoding="utf8")
    partial.replace(p)
def read(p): return json.loads(p.read_text("utf8"))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def prompt(name,mode):
    method=(
       "Your paint command chooses the RIGHT hand's absolute roll in degrees and the LEFT pen's strokes. "
       "The pen is raised during the commanded change of roll. The holder keeps this roll for all "
       "strokes in that call. There is NO automatic splitting or choice of roll. "
       "At coordinate u the nominal outward radial direction is u / 33 radians from up before roll. "
       "Positive object roll brings positive u towards the top. At each vertex the absolute difference "
       "between the radial angle (converted to degrees) and your chosen roll must be at most 39 degrees "
       "(42 degree measured tilt limit with a 3 degree planning margin). Absolute roll range -87 to +87 degrees. "
       "If a stroke crosses a limit, lift and continue from the same point at a different roll. "
       "The preflight screen can reject an entire call without motion. Invalid paint calls use budget."
       if mode=="manual" else
       "Your paint command chooses the LEFT pen's strokes. A privileged controller splits strokes when needed "
       "and selects the RIGHT hand's bottle roll between segments to keep planned tilt within 39 degrees. "
       "The holder keeps its roll fixed during contact. Invalid paint calls use budget.")
    return f"""Operate two simulated Franka Panda arms with the uni_robot_agent tools. {goal(name)}
Use these tools only, one at a time. Call observe first, then pick_up, then paint repeatedly as needed, then finish to set the bottle down and release it. Inspect feedback. There is no reset and the ink is permanent. No code, files, search, other tools or external help. Time pauses between calls.
A right gripper grasps a rigid bottle at a calibrated end grip. A spring pen is mounted on the left arm. The flat chart unrolls a curved strip of the bottle. Use [u,v] in millimetres fixed to the bottle throughout, u positive right around its circumference, v positive up along its length. The chart centre is [0,0]. Permitted coordinates: -60 <= u <= 60, -20 <= v <= 20. Use the full requested size for the actual drawing, without filler marks. Width and height tolerance 4 mm each. Keep the centre of the bounding box within 2.5 mm of the origin. No target image or sample strokes.
{method}
Each stroke is a pen-down polyline of at least two distinct points. Separate strokes are separated by automatic lifts. A low-level servo handles timing, inverse kinematics, surface alignment and force regulation. It does not alter your design to meet the task. Nominal drawing speed about 12 mm/s, plus about 2 s per stroke and time to travel and turn. Contact at 0.15 N leaves ink. Desired 0.85 N, physical test limit 1.60 N. Finish even if a previous stroke was imperfect. Images show the scene, pen wrist and gripper wrist. You receive measurements only after each call.
Budget including pickup and return: {T_MAX} simulated seconds, {MAX_MOVES} paint calls, {MAX_PARTS} pen-down segments, {MAX_POINTS} input points, {MAX_CALLS} total tool calls. After finish report the outcome briefly, including uncertainty."""
