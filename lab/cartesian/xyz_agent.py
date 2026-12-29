"""One live Cartesian tool environment per independent signed-in Codex client."""
import argparse,secrets,sys
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import mujoco as mj
from astra import (Toolkit,ToolSpec,ToolOutput,ImageAttachment,schema,bind_tools,
                   SerialToolExecutor,HttpMcpServer,client,array,MODEL as CLI_MODEL)
from xyz_spec import (CACHE,MODEL,CASES,CUES,MAX_CALLS,MAX_MOVES,MAX_CHUNK,LOG_HZ,
                      prompt,task,dump,digest)
from xyz_station import CartStation,Rejected
from xyz_images import CartesianCameras
from quality import sha_array
assert MODEL==CLI_MODEL

def snapshot(s,folder):
    sim=s.sim
    assert sum(s.steps)==sim.i
    a=np.asarray(s.actions,np.float32).reshape(-1,15)
    values=dict(initial=s.init,action=a,executed_steps=np.asarray(s.steps,np.int16),
        stage=np.asarray(s.phases,dtype="U24"),call=np.array(s.tags,int),
        waypoint=np.array(s.way,int),target_fraction=np.array(s.fractions,float),
        target_mm_deg=np.asarray(s.goals,float).reshape(-1,5),holder_roll_deg=np.array(s.rolls,float),
        final_qpos=sim.d.qpos,final_qvel=sim.d.qvel)
    temp=folder/"trace.part.npz"
    np.savez_compressed(temp,**values)
    temp.replace(folder/"trace.npz")
    dump(folder/"state.json",dict(cfg=asdict(s.cfg),layout=asdict(s.layout),
        picked=s.picked,finished=s.ended,stop=s.halt,steps=sim.i,commands=len(a),
        collisions=sim.violations,trips=s.trips,used_points=s.used,seconds=s.seconds,
        action_sha256=sha_array(a),step_sha256=sha_array(values["executed_steps"]),
        live_sha256={k:sha_array(v[:sim.i]) for k,v in sim.a.items()}))

class Trial:
    def __init__(self,name,folder,source="offline_fixture"):
        self.s=CartStation()
        self.calls=[]
        self.moves=0
        self.name=name
        self.folder=folder
        self.prompt=prompt(name)
        self.camera=CartesianCameras(self.s,CUES.get(name))
        (folder/"prompt.txt").write_text(self.prompt,encoding="utf8")
        dump(folder/"params.json",dict(name=name,model=MODEL,adapter="uni-robot-agent 0.2.0",
            instruction=task(name),signal=CUES.get(name),python=sys.version.split()[0],
            mujoco=mj.__version__,numpy=np.__version__,log_hz=LOG_HZ,
            prompt_sha256=digest(folder/"prompt.txt"),source=source,mode="world_xyz"))
    def act(self,name,**kwargs):
        s=self.s
        if len(self.calls)>=MAX_CALLS or ((s.ended or s.halt) and name!="force_log"):
            return ToolOutput(success=False,error="Trial ended. Report now.")
        s.call=len(self.calls)+1
        start=s.sim.i
        event=error=log=None
        try:
            if not self.calls and name!="observe":raise Rejected("Observe first.")
            if name=="pick_up":s.pick()
            elif name=="move":
                if self.moves>=MAX_MOVES:raise Rejected("No move requests left. Finish now.")
                self.moves+=1
                event=s.move(**kwargs)
            elif name=="turn":s.turn(**kwargs)
            elif name=="finish":event=s.finish()
            elif name=="force_log":
                k=kwargs["call"]
                if type(k)!=int or not 1<=k<=len(self.calls):raise Rejected("Use a valid previous integer call number.")
                past=self.calls[k-1]
                if past["name"]=="force_log":raise Rejected("Use the original motion call number.")
                log=dict(source_call=k,duration_s=(past["end_step"]-past["begin_step"])*.002,
                         F5=past["obs"]["F5"],peak_N=past["obs"]["peak_N"],
                         interrupted=past["obs"].get("interrupted"))
            elif name!="observe":raise Rejected("Unknown action.")
        except Rejected as exc:
            error=str(exc)
            assert s.sim.i==start,"rejected action changed live state"
        obs=s.feedback(start,event) if log is None else log
        obs.update(call=s.call,moves_left=MAX_MOVES-self.moves,calls_left=MAX_CALLS-s.call)
        files=[]
        record=dict(call=s.call,name=name,arguments=kwargs,begin_step=start,end_step=s.sim.i,
                    obs=obs,error=error,images=files)
        self.calls.append(record)
        dump(self.folder/"calls.json",self.calls)
        if s.sim.i>start:snapshot(s,self.folder)
        print(s.call,name,round(s.seconds,3),"peak",obs.get("peak_N"),"ink_ms",obs.get("ink_ms"),
              "TRIP" if event else "",error or s.halt or "",flush=True)
        images=[]
        if name!="force_log":
            for cam,buf in self.camera.frames():
                f=f"obs_{s.call:02d}_{cam}.png"
                (self.folder/f).write_bytes(buf)
                files.append(f)
                images.append(ImageAttachment(buf,name=cam+".png"))
        dump(self.folder/"calls.json",self.calls)
        return ToolOutput(success=not error,error=error,obs=obs,images=images)
    def close(self):
        try:snapshot(self.s,self.folder)
        finally:self.camera.__exit__(None,None,None)

def toolkit(t,pool):
    num={"type":"number"}
    fields=dict(points=array(array(num,3,5),1,MAX_CHUNK),speed_mm_s=num)
    specs=[ToolSpec("observe","Read scene, pen and gripper views and robot telemetry.",schema({}),True),
        ToolSpec("pick_up","Grasp, lift and present the bottle. No pen positioning.",schema({})),
        ToolSpec("move","Direct world motion of the unloaded nib centre in mm. Points are [X,Y,Z] or [X,Y,Z,tiltX,tiltY] in degrees. All segments including lifts are explicit. A force trip cancels the rest. Returns 5 Hz tip force log.",schema(fields,tuple(fields))),
        ToolSpec("turn","Absolute holder roll in degrees. First move pen to Z >= 320 mm, out of contact.",schema({"roll_deg":num},("roll_deg",))),
        ToolSpec("force_log","Recall a previous tool call's tip force log, one [mean, peak] in N per 0.20 seconds. No motion.",schema({"call":{"type":"integer"}},("call",)),True),
        ToolSpec("finish","Withdraw pen, unwind holder, set bottle on stand and release it. End the trial.",schema({}))]
    kit=Toolkit()
    def dispatch(name,**kwargs):return pool.submit(t.act,name,**kwargs).result()
    kit.register_tools(bind_tools(specs,provider_id="burger2",handlers={s.name:partial(dispatch,s.name) for s in specs}))
    dump(t.folder/"schema.json",kit.get_tool_schemas())
    return kit

def episode(name,attempt):
    folder=CACHE/f"xyz_{name}_{attempt}"
    folder.mkdir(parents=True,exist_ok=False)
    print("Starting",folder.name,flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t=pool.submit(Trial,name,folder,"codex_chatgpt").result()
        token=secrets.token_urlsafe(32)
        kit=toolkit(t,pool)
        server=HttpMcpServer(SerialToolExecutor(kit),auth_token=token)
        try:
            url=server.start()
            info=client(t.prompt,url,token,timeout_s=2400)
            dump(folder/"client.json",info)
            print("Client",info.get("exit_code"),info.get("status"),info.get("wall_seconds"),info.get("usage"),flush=True)
            if info.get("exit_code")!=0 or not t.calls:
                raise RuntimeError("No completed client. Preserve the attempt for review.")
        finally:
            try:server.stop()
            except TimeoutError as exc:print("Host shutdown warning",exc)
            kit.close()
            pool.submit(t.close).result()

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=CASES)
    cli.add_argument("--attempt",type=int,default=1)
    args=cli.parse_args()
    for name in args.names:episode(name,args.attempt)
