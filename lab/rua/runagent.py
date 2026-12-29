"""One fresh ChatGPT-authenticated Codex client per trial. The only MCP server is this simulation."""
import argparse,secrets,time,sys,platform
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version
from experiment import CACHE, CASES, CUES, MODEL, MAX_CALLS, MAX_MOVES, prompt, dump, goal, digest, np
from station_live import Station, Invalid, sha_array, asdict, mj
from cameras import LiveCameras
from astra import (Toolkit,ToolSpec,ToolOutput,ImageAttachment,schema,bind_tools,
                   SerialToolExecutor,HttpMcpServer,client,array,MODEL as CLI_MODEL)
assert CLI_MODEL==MODEL

def save_trace(s,folder):
    n=len(s.actions)
    act=np.asarray(s.actions,np.float32).reshape(-1,15)
    np.savez_compressed(folder/"trace.npz",initial=s.init,action=act,final_qpos=s.sim.d.qpos,
                        final_qvel=s.sim.d.qvel)
    plan={k:(v[:n] if hasattr(v,"shape") and v.ndim and len(v)==len(s.plan["stage"]) else v)
          for k,v in s.plan.items()}
    plan.update(action=act,pen_goal=np.asarray(s.pen_goals),pen_axis=np.asarray(s.axes),
                depth_correction=np.asarray(s.correction))
    np.savez_compressed(folder/"plan.npz",**plan)
    dump(folder/"state.json",dict(mode=s.mode,cfg=asdict(s.cfg),layout=asdict(s.layout),
        original_m=s.original,segments_m=s.parts,segments=s.meta,stopped=s.halt,picked=s.picked,
        finished=s.ended,violations=s.sim.violations,seconds=s.duration,commands=n,
        physics_steps=s.sim.i,action_sha256=sha_array(act),
        live_sha256={k:sha_array(v[:s.sim.i]) for k,v in s.sim.a.items()}))
class Trial:
    def __init__(self,mode,name,folder):
        self.s=Station(mode)
        self.camera=LiveCameras(self.s,CUES.get(name))
        self.calls=[]
        self.moves=0
        self.mode=mode
        self.name=name
        self.folder=folder
        self.prompt=prompt(name,mode)
        (folder/"prompt.txt").write_text(self.prompt,encoding="utf8")
        dump(folder/"params.json",dict(name=name,mode=mode,model=MODEL,adapter="uni-robot-agent 0.2.0",
            instruction=goal(name),signal=CUES.get(name),python=sys.version.split()[0],mujoco=mj.__version__,numpy=np.__version__,
            prompt_sha256=digest(folder/"prompt.txt"),platform=platform.system(),source="codex_chatgpt"))
    def act(self,name,**args):
        s=self.s
        if s.ended or len(self.calls)>=MAX_CALLS:
            return ToolOutput(success=False,error="Trial ended. Report now.")
        err=None
        start=s.sim.i
        s.call_no=len(self.calls)+1
        try:
            if not self.calls and name!="observe":
                raise Invalid("Observe before moving.")
            if name=="pick_up": s.pick()
            elif name=="paint":
                if self.moves>=MAX_MOVES: raise Invalid("No paint calls left. Finish now.")
                self.moves+=1
                s.paint(**args)
            elif name=="finish": s.finish()
        except Invalid as exc:
            err=str(exc)
            assert start==s.sim.i
        obs=s.feedback(start)
        obs.update(remaining_paint_calls=MAX_MOVES-self.moves,remaining_calls=MAX_CALLS-s.call_no)
        images=[]
        names=[]
        row=dict(call=s.call_no,name=name,arguments=args,begin_step=start,end_step=s.sim.i,
                 obs=obs,error=err,images=names)
        self.calls.append(row)
        dump(self.folder/"calls.json",self.calls)
        print(s.call_no,name,obs["time_s"],obs["segment_peak_N"],obs["segment_ink_ms"],err,obs["stop"],flush=True)
        for cam,buf in self.camera.frames():
            f=f"obs_{s.call_no:02d}_{cam}.png"
            (self.folder/f).write_bytes(buf)
            names.append(f)
            images.append(ImageAttachment(buf,name=cam+".png"))
        dump(self.folder/"calls.json",self.calls)
        return ToolOutput(success=not err,error=err,obs=obs,images=images)
    def close(self):
        try: save_trace(self.s,self.folder)
        finally: self.camera.__exit__(None,None,None)

def toolkit(t,pool):
    fields={"strokes":array(array(array({"type":"number"},2,2),2,400),1,12)}
    text="Trace 1 to 12 polylines in [u,v] mm. Lift between strokes. "
    if t.mode=="manual":
        fields["roll_deg"]={"type":"number"}
        text+="Specify one absolute bottle roll in degrees for all these strokes. No automatic splitting."
    else: text+="The holder plans roll changes and splits automatically."
    specs=[ToolSpec("observe","Read three views and measurements. No motion.",schema({}),True),
           ToolSpec("pick_up","Grasp the bottle with the right arm, lift and present it.",schema({})),
           ToolSpec("paint",text,schema(fields,tuple(fields))),
           ToolSpec("finish","Lift pen, return bottle to stand and release. End this trial.",schema({}))]
    kit=Toolkit()
    def dispatch(name,**args):
        return pool.submit(t.act,name,**args).result()
    kit.register_tools(bind_tools(specs,provider_id="burger2",handlers={s.name:partial(dispatch,s.name) for s in specs}))
    dump(t.folder/"schema.json",kit.get_tool_schemas())
    return kit

def episode(name,mode,attempt):
    folder=CACHE/f"{mode}_{name}_{attempt}"
    folder.mkdir(parents=True,exist_ok=False)
    print("Launching",folder.name,flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t=pool.submit(Trial,mode,name,folder).result()
        token=secrets.token_urlsafe(32)
        kit=toolkit(t,pool)
        server=HttpMcpServer(SerialToolExecutor(kit),auth_token=token)
        try:
            url=server.start()
            meta=client(t.prompt,url,token,timeout_s=1500)
            dump(folder/"client.json",meta)
            print("Client",meta.get("exit_code"),meta.get("status"),meta.get("wall_seconds"),meta.get("usage"),flush=True)
            if meta.get("exit_code")!=0 or not t.calls:
                raise RuntimeError("No completed client. Keep this attempt for the audit.")
        finally:
            try: server.stop()
            except TimeoutError as e: print("Host shutdown warning",e)
            kit.close()
            pool.submit(t.close).result()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="+",choices=CASES)
    p.add_argument("--mode",choices=["manual","assisted"],default="manual")
    p.add_argument("--attempt",type=int,default=1)
    args=p.parse_args()
    for name in args.names: episode(name,args.mode,args.attempt)
