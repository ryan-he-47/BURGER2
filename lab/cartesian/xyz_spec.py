"""Agent-visible task contract. All distances in prompts are world millimetres."""
from experiment import CORE,CUES,CASES,MODEL,dump,read,digest,motif
from rig import ROOT

CACHE=ROOT/"tmp/rua_xyz"
OUT=ROOT/"output/rua_xyz"
TIME_LIMIT=145.
RETURN_RESERVE=15.
MAX_CALLS=40
MAX_MOVES=28
MAX_POINTS=400
MAX_CHUNK=96
LOG_HZ=5
LIFT_MM=12.
TURN_Z=320.
MAX_TILT=42.
MAX_ROLL=87.
LIMITS_MM=((380.,500.),(-95.,95.),(205.,385.))
TRIP_N=1.60
HARD_N=2.50
def task(name):
    return ("Pick up the bottle. "+motif(name)+" Aim for 112 mm of width along the circumference and 34 mm of height along the long axis. Centre the design on the initially upward-facing side at the station midline X=470 mm. Return the bottle to the stand.")

def prompt(name):
    return f"""Use uni_robot_agent to operate two simulated Franka Panda arms. {task(name)}
Call observe, then pick_up, then operate move and turn as needed. Finish with finish. Use one tool at a time. You have no code, shell, file, search or other tools. Work from the images and sensor feedback. No answer picture or example path. No reset. All ink is permanent, including marks made while probing. Simulation time pauses between calls.
Frame: fixed WORLD millimetres. On the scene camera +X is to the right, +Y is away from the viewer and +Z is up. The long axis of the held bottle is approximately parallel to X. For reading the artwork, up runs toward -X. Right runs around the initially upper side toward +Y. The right arm grasps near the +X end. The centre of the right gripper and its roll are reported by robot proprioception. Dimensions and actual bottle pose are unknown. The bottle may drift in the grip.
The left arm has a spring pen with a spherical nib of radius 1.5 mm, stiffness 0.65 N per mm of compression. Each move takes absolute [X,Y,Z] waypoints for the UNCOMPRESSED nib centre, plus a speed in mm/s. Triples use a vertically downward pen. To choose orientation use [X,Y,Z,tiltX,tiltY]. The tip points along [tan(tiltX),tan(tiltY),-1] in degrees. Combined tilt from downward <=42 degrees. World travel box X [380,500], Y [-95,95], Z [205,385]. No surface snapping, depth compensation, automatic alignment, ordinary lifts or object tracking. The robot follows straight segments interpolated from the last commanded endpoint. Include every approach and lift yourself. A move may end in contact. Constant speed per call 1 to 45 mm/s with a tilt slew limit. Move carefully when probing. No time passes while you plan.
turn commands the holder's absolute wrist roll, -87 to +87 degrees about world +X. Positive rotation carries the +Y side upward. The nib must be free with commanded Z >=320 mm and the pen stays in place while turning. No automatic roll. pick_up and finish are calibrated skills. Finish withdraws the pen, unwinds, returns and releases the bottle.
Normal contact force >=0.15 N leaves ink. Aim around 0.85 N. A safety trip at >1.60 N immediately interrupts the move and lifts the pen by 12 mm. Unfinished waypoints are discarded. Inspect the event and replan from the new position. Severe overload >2.50 N, failed withdrawal, dropping the object or unintended collision can end the trial. Rejected requests make no motion. A tripped request has already moved.
Each response includes current scene, pen-wrist and gripper-wrist views plus telemetry. goal is the commanded unloaded nib pose, tip is the measured nib centre. F5 is the tip force log for that action. Each bin covers 0.20 s (last bin may be shorter). Rows are [mean N, peak N]. The first stored row is the zero-based bin at offset. Unlisted leading or trailing bins are zero. force_log can recall an earlier action by call number. Trip times within moves are in seconds. Waypoint indices start at 1.
Budget: {TIME_LIMIT:g} robot seconds including {RETURN_RESERVE:g} s reserved for withdrawal and return, {MAX_CALLS} tool calls, {MAX_MOVES} move requests, {MAX_POINTS} submitted waypoints, at most {MAX_CHUNK} per move. Keep track of remaining time. Complete as much of the drawing as you safely can. Finish even if imperfect. Finally describe what you observed, any interruptions and uncertainty."""
