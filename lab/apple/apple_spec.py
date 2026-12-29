"""Predefined apple tasks and signed-in client instructions. All action distances are mm."""
from rig import ROOT
from experiment import MODEL,dump,read,digest
from xyz_spec import MAX_POINTS,MAX_CHUNK,TRIP_N,HARD_N,LIFT_MM,LOG_HZ

OUT=ROOT/"output/rua_apple"
CACHE=ROOT/"tmp/rua_apple"
HERE=ROOT/"lab/apple"
# These table locations are used only to construct the scene and check outcomes.
# They are never included in a prompt, schema, image caption or live observation.
PLACES={"smile":(464.,-14.),"worm":(481.,9.),"eight":(455.,14.)}
CASES=list(PLACES)
SIZES={"smile":(32.,32.),"worm":(38.,25.),"eight":(42.,26.)}
DESIGN={
    "smile":"a smiling face. Include a round outline, two separate eyes and a curved smile with upturned corners",
    "worm":"a small cartoon worm crawling toward the right. Give it a wavy or segmented body, a head on the right, a visible eye and two short feelers",
    "eight":"a horizontal infinity sign. Draw two similar closed loops with a single crossing at the centre"
}
TITLES={"smile":"Smiling face","worm":"Cartoon worm","eight":"Infinity sign"}
MAX_CALLS=50
TIME_LIMIT=145.
CLEAR_Z=330.
PARK_HAND=[562.,31.,226.,79.8,0.,0.,0.]
PARK_PEN=[383.,-70.,355.]
# Calibrated perspective cameras. x,y,z and focal length in pixels.
SENSOR={"top":([490.,0.,860.],1200.),"front":([490.,-760.,210.],1200.)}

def task(name):
    w,h=SIZES[name]
    return (f"Grasp the apple yourself with the right gripper, lift it at least 60 mm above its starting height and hold it in the air. "
       f"With the left pen, draw {DESIGN[name]}. Aim for {w:g} mm wide by {h:g} mm high, centred on the originally upper surface. "
       "Return the apple to its stand, open the fingers, and withdraw the hand clear.")

def prompt(name):
    return f"""Operate two simulated Franka Panda arms with uni_robot_agent. {task(name)}
Observe first. Use one tool at a time. You must choose the hand poses, opening, approach, squeeze, lift, pen motions, placement and release. No automatic pickup, object attachment, placement skill, reference path, reset or undo. The apple is a free rigid body. It can slip, roll or fall. All ink, including probe marks, is permanent. Avoid pressing on the stand, palm or fingers. Do not draw while supported by the stand. If a grasp misses, you may correct it with more actions in the same scene. If the task becomes impossible, report what happened. Finish with done and describe your evidence and uncertainty. No code, search, shell or file tools.
All coordinates are absolute WORLD millimetres. +X points right in the front camera, +Y away, +Z up. Read the drawing from above with +Y as artwork right and -X as artwork up. No apple dimensions, centre, pose or surface information is provided.
The four RGB images after a call are the overhead, front, pen wrist and holder wrist, in that order. The first two are fixed perspective cameras, 480 by 360 pixels. Border rulers show pixel indices, originating at the top left. Pinhole calibration, rounded to half a pixel:
  overhead u = 240 + 1200*(X-490)/(860-Z), v = 180 - 1200*Y/(860-Z)
  front    u = 240 + 1200*(X-490)/(760+Y), v = 180 - 1200*(Z-210)/(760+Y)
hand sends a single absolute target for the RIGHT gripper. Its TCP is halfway between the opposing pad centres, not the palm. In the default orientation fingers extend toward -X, the palm is on the +X side and jaws close along Y. Pads have about 17 mm of height and reach along X. Supply x,y,z,gap and speed_mm_s. The total requested jaw opening gap is 4 to 80 mm. When blocked the actual gap stays wider and each pad develops about 0.4 N per mm difference at rest. Use measured pad forces and gap to judge the grip. Finger readings are in order -Y side, +Y side at neutral orientation. Hand XYZ limits [415,610], [-85,85], [127,320]. Maximum translation speed 5..120 mm/s. Optional angles=[roll,pitch,yaw] in degrees around world X,Y,Z applied in that order, limits ±75, ±20, ±20. Omit to retain orientation. The hand interpolates to exactly your requested pose and gap, then holds for 0.20 s. No snapping. Move the pen free to commanded Z >= {CLEAR_Z:g} before hand motions.
move sends the LEFT pen through absolute [X,Y,Z] targets for the unloaded nib centre. Triples mean a vertical pen. Optional [X,Y,Z,tiltX,tiltY] means shaft direction proportional to [tan(tiltX),tan(tiltY),-1] in degrees, total tilt <=42 degrees. World pen limits X [380,500], Y [-95,95], Z [205,385]. Choose a holding pose that leaves the apple within pen reach. Supply all approaches and ordinary lifts yourself. One speed 1..45 mm/s per move. No surface tracking, pressure regulation or depth correction. Ink begins at 0.15 N normal force. The spring rate is 0.65 N/mm and nib radius 1.5 mm. Aim around 0.85 N. Above 1.60 N the controller cuts off the move, discards remaining targets and commands a 12 mm upward retreat. Read interrupted and replan. Severe overload above 2.50 N, failed retreat or unintended collision may stop the trial.
goal is the last unloaded nib target. tip is the measured nib centre. hand_goal=[X,Y,Z,gap,roll,pitch,yaw]. hand_tcp is measured. F5 reports pen normal force per 0.20 s bin as [mean N, peak N]. The last bin can be partial. Omitted leading and trailing bins are zero, offset is the first transmitted bin index starting at zero. force_log recalls a previous call. wait_still advances time with fixed commands and the pen clear. done holds current commands for 0.60 s then ends without moving either target. Time pauses between calls. Rejected requests make no motion. Keep within {MAX_CALLS} calls, {TIME_LIMIT:g} robot seconds and {MAX_POINTS} pen waypoints, at most {MAX_CHUNK} per move. Leave time and calls for a safe return. No further tool calls after done."""
