"""Individual same-side Panda sessions. No automated approach or release tools."""
import argparse,secrets,sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
import numpy as np
import mujoco as mj
from astra import (Toolkit,ToolSpec,ToolOutput,ImageAttachment,schema,bind_tools,
                   SerialToolExecutor,HttpMcpServer,client,array,MODEL as CLI_MODEL)
from apple_spec import (CASES,MODEL,prompt,task,MAX_CALLS,MAX_CHUNK,LOG_HZ,CACHE,dump,read,digest)
from apple_station import Station,Rejected
from apple_view import Camera
from quality import sha_array
assert CLI_MODEL==MODEL

def snapshot(s,path):
    sim=s.sim
    assert sum(s.steps)==sim.i
    actions=np.asarray(s.actions,np.float32).reshape(-1,15)
    values=dict(initial=s.init,action=actions,executed_steps=np.array(s.steps,np.int16),
                stage=np.array(s.phases,"U24"),call=np.array(s.tags,int),waypoint=np.array(s.way,int),
                target_fraction=np.array(s.fractions,float),target_mm_deg=np.array(s.goals,float).reshape(-1,5),
                hand_target=np.array(s.hposes,float).reshape(-1,7),final_qpos=sim.d.qpos,final_qvel=sim.d.qvel)
    temp=path/"trace.part.npz"
    np.savez_compressed(temp,**values)
    temp.replace(path/"trace.npz")
    dump(path/"state.json",dict(cfg=asdict(s.cfg),layout=asdict(s.layout),
            steps=sim.i,commands=len(actions),finished=s.ended,stop=s.halt,collisions=sim.violations,
            used_points=s.used,seconds=s.seconds,trips=s.trips,
            action_sha256=sha_array(actions),step_sha256=sha_array(values["executed_steps"]),
            live_sha256={k:sha_array(v[:sim.i]) for k,v in sim.a.items()}))

class Trial:
    def __init__(self,name,path,source="fixture"):
        self.s=Station(name);self.camera=Camera(self.s)
        self.name=name;self.path=path;self.prompt=prompt(name)
        self.calls=[]
        (path/"prompt.txt").write_text(self.prompt,encoding="utf8")
        dump(path/"params.json",dict(name=name,source=source,model=MODEL if source=="codex_chatgpt" else None,
                instruction=task(name),mode="world_hand_and_pen",log_hz=LOG_HZ,
                adapter="uni-robot-agent 0.2.0",python=sys.version.split()[0],numpy=np.__version__,mujoco=mj.__version__,
                prompt_sha256=digest(path/"prompt.txt")))
    def act(self,name,**args):
        s=self.s
        if s.ended or s.halt or len(self.calls)>=MAX_CALLS:
            return ToolOutput(success=False,error="Trial ended. Report the outcome now.")
        start=s.sim.i
        s.call=len(self.calls)+1
        event=error=obs=None
        try:
            if not self.calls and name!="observe":raise Rejected("Observe first.")
            if name=="hand":s.position(**args)
            elif name=="move":event=s.move(**args)
            elif name=="wait_still":s.wait(**args)
            elif name=="done":s.wait(.6,done=True)
            elif name=="force_log":
                k=args["call"]
                if type(k)!=int or k<1 or k>len(self.calls):raise Rejected("Invalid previous call number.")
                past=self.calls[k-1]
                if past["name"]=="force_log":raise Rejected("Refer to the original movement.")
                obs=dict(source_call=k,F5=past["obs"]["F5"],peak_N=past["obs"]["peak_N"],
                    duration_s=(past["end_step"]-past["begin_step"])*.002,interrupted=past["obs"].get("interrupted"))
            elif name!="observe":raise Rejected("Unknown action.")
        except Rejected as exc:
            error=str(exc)
            assert s.sim.i==start
        if obs is None:obs=s.feedback(start,event)
        obs.update(call=s.call,calls_left=MAX_CALLS-s.call)
        images=[];files=[]
        entry=dict(call=s.call,name=name,arguments=args,obs=obs,images=files,error=error,begin_step=start,end_step=s.sim.i)
        self.calls.append(entry)
        dump(self.path/"calls.json",self.calls)
        if s.sim.i>start:snapshot(s,self.path)
        print(s.call,name,round(s.seconds,3),obs.get("hand_tcp"),obs.get("finger_N"),"pen",obs["peak_N"],
            "ink",obs.get("ink_ms"),"TRIP" if event else "",error or s.halt or "",flush=True)
        if name!="force_log":
            for cam,data in self.camera.frames():
                file=f"obs_{s.call:02d}_{cam}.png"
                (self.path/file).write_bytes(data)
                files.append(file)
                images.append(ImageAttachment(data,name=cam+".png"))
        dump(self.path/"calls.json",self.calls)
        return ToolOutput(success=not error,error=error,obs=obs,images=images)
    def close(self):
        try:snapshot(self.s,self.path)
        finally:self.camera.close()

def toolkit(t,pool):
    num={"type":"number"}
    hh={k:num for k in ("x","y","z","gap","speed_mm_s")}
    motion=dict(points=array(array(num,3,5),1,MAX_CHUNK),speed_mm_s=num)
    specs=[
        ToolSpec("observe","Read the four cameras, TCPs, pad forces and measured jaw gap. Time stays still.",schema({}),True),
        ToolSpec("hand","Direct right gripper. Absolute TCP in world mm, total jaw gap in mm, speed in mm/s. Optional absolute [roll,pitch,yaw] in degrees. No grasp or return skill.",schema({**hh,"angles":array(num,3,3)},tuple(hh))),
        ToolSpec("move","Direct left pen. World XYZ targets in mm with optional tiltX and tiltY in degrees. Pen lifts are explicit. Includes F5 and any overload event.",schema(motion,tuple(motion))),
        ToolSpec("wait_still","Hold the current targets, pen clear, for 0.05 to 4 seconds.",schema({"seconds":num},("seconds",))),
        ToolSpec("force_log","Recall the pen force log of a prior call number.",schema({"call":{"type":"integer"}},("call",)),True),
        ToolSpec("done","Finish after a passive 0.60 second hold. Does not lift, release, place or move any target.",schema({}))]
    def dispatch(name,**args):return pool.submit(t.act,name,**args).result()
    kit=Toolkit()
    kit.register_tools(bind_tools(specs,provider_id="burger2",handlers={s.name:partial(dispatch,s.name) for s in specs}))
    dump(t.path/"schema.json",kit.get_tool_schemas())
    return kit

def run(name,attempt):
    from apple_lock import validate
    validate()
    for previous in CACHE.glob("live_"+name+"_*"):
        if (previous/"calls.json").exists() and read(previous/"calls.json"):
            raise ValueError(f"A session for {name} already started.")
    path=CACHE/f"live_{name}_{attempt}"
    path.mkdir(parents=True,exist_ok=False)
    print("Starting",path.name,flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        trial=pool.submit(Trial,name,path,"codex_chatgpt").result()
        kit=toolkit(trial,pool)
        token=secrets.token_urlsafe(32)
        server=HttpMcpServer(SerialToolExecutor(kit),auth_token=token)
        try:
            url=server.start()
            info=client(trial.prompt,url,token,timeout_s=2700)
            dump(path/"client.json",info)
            print("Client",info.get("exit_code"),info.get("wall_seconds"),info.get("usage"),flush=True)
            if info.get("exit_code")!=0 or not trial.calls:raise RuntimeError("Preserve the incomplete trial for review.")
        finally:
            try:server.stop()
            except TimeoutError as exc:print("Shutdown warning",exc)
            kit.close()
            pool.submit(trial.close).result()

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=CASES)
    cli.add_argument("--attempt",type=int,default=1)
    a=cli.parse_args()
    for n in a.names:run(n,a.attempt)
