"""A fresh subscription Codex session controls one URA MCP provider for one physics trial."""
import argparse
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from uni_robot_agent.tools.toolkit import Toolkit,ToolSpec,ToolOutput,ImageAttachment,schema,bind_tools
from uni_robot_agent.execution.serial import SerialToolExecutor
from uni_robot_agent.services.mcp.http import HttpMcpServer
from arena import Arena,OUT,png,write

MODEL="gpt-6.3-astra"
MOVE_CAP=8
CALL_CAP=14
def task(asset, target):
    name=asset.split("_")[-1]
    return f"Draw a {target.replace('_',' ')} on the {name}."

def array(element,lo,hi):
    return {"type":"array","items":element,"minItems":lo,"maxItems":hi}

def prompt(arena,mode,goal):
    half=arena.span*500
    action={"surface":"surface: give your own pen-down polylines in [u,v]. A privileged robot skill handles pen lifts, surface height, normal alignment, speed and contact force.",
            "cartesian":"cartesian: supply absolute unloaded tip waypoints [u,v,z] at a speed you choose. This executes straight segments starting at the previous command. Fixed tool direction near vertical. No automatic pen lifts, surface tracking or force control. Positive z goes up. At u=v=0, z=0 is surface height. The surface height varies elsewhere. The spring nib retracts under load."}[mode]
    return f"""Operate a simulated Panda with an attached spring pen. Task: {goal}
Use only the uni_robot_agent tools. Call observe first. Actually move the robot using the available tool, inspect results, then call finish. Use one tool at a time. No code, shell, files, search, or other tools. No reset. No simulated time passes between calls. Marks are permanent.
A rigid object is fixed. Coordinates in millimetres in a local patch frame. Origin at the desired center, u right and v up in the drawing plane, each in [-{half:g},{half:g}]. The cameras show front then wrist views from different angles. Aim for a clear centered drawing within this square. The initial tip is about 45 mm above it. Normal force >=0.15 N leaves ink. Aim for 0.85 N during strokes. Avoid >1.6 N. A collision or force >2.5 N ends the trial.
Action tool: {action}
You have 36 seconds of robot time, at most {MOVE_CAP} motion calls and {CALL_CAP} total calls. After finish or a stop, report briefly what the evidence shows."""
    
class Trial:
    def __init__(self,mode,asset,target,folder):
        self.a=Arena(asset,folder)
        self.mode,self.target=mode,target
        self.calls=[]
        self.done=False
        self.moves=0
        self.goal=task(asset,target)
        self.prompt=prompt(self.a,mode,self.goal)
        self.a.images("start")
        (folder/"prompt.txt").write_text(self.prompt,encoding="utf-8")

    def act(self,name,**args):
        a=self.a
        err=None
        start=len(a.fn)
        if self.done or len(self.calls)>=CALL_CAP:
            return ToolOutput(success=False,error="Trial ended. Report now.")
        if name=="finish":
            self.done=True
        elif name==self.mode:
            if self.moves>=MOVE_CAP or a.stop:
                err="Motion budget exhausted or stopped. Finish now."
            elif not self.calls:
                err="Observe before moving."
            else:
                self.moves+=1
                try:
                    getattr(a,name)(**args)
                except ValueError as e:
                    err=str(e)
        obs=a.observation(start)
        obs["remaining_motion_calls"]=MOVE_CAP-self.moves
        images=[]
        tag=f"obs_{len(self.calls):02d}"
        if name!="finish":
            images=[ImageAttachment(png(rgb),name=cam+".png")
                    for rgb,cam in zip(a.images(tag),("front","wrist"))]
        self.calls.append(dict(name=name,arguments=args,obs=obs,error=err,images=tag if images else None))
        write(a.folder/"tools.json",self.calls)
        print(name,obs["time_s"],obs["segment_peak_N"],obs["segment_ink_ms"],err,obs["stopped"],flush=True)
        return ToolOutput(success=not err,error=err,obs=obs,images=images)

    def save(self,meta):
        return self.a.save(dict(source="codex_chatgpt",model=MODEL,adapter="uni-robot-agent 0.2.0",mode=self.mode,
                            instruction=self.goal,motion_calls=self.moves,finish_called=self.done,client=meta))

def toolkit(trial,pool):
    num={"type":"number"}
    moves={
        "surface":ToolSpec("surface","Trace 1-12 strokes, each an ordered list of [u,v] mm pairs. At most 240 points total. Separate strokes are separated by pen lifts. Returns measured contact and current images.",
                    schema({"strokes":array(array(array(num,2,2),1,240),1,12)},("strokes",))),
        "cartesian":ToolSpec("cartesian","Move through ordered [u,v,z] mm triples, z range -12 to 50. An identical repeated waypoint holds for 0.05 s. Returns measured contact and current images. No auto-lifts.",
                    schema({"points":array(array(num,3,3),1,200),"speed_mm_s":{"type":"number","minimum":3,"maximum":50}},("points","speed_mm_s")))}
    specs=[ToolSpec("observe","Read tip position, force and two current camera frames.",schema({}),True),
            moves[trial.mode],ToolSpec("finish","End this trial irreversibly. No more motion.",schema({}))]
    kit=Toolkit()
    def dispatch(name,**args):
        return pool.submit(trial.act,name,**args).result()
    kit.register_tools(bind_tools(specs,provider_id="burger2",handlers={s.name:partial(dispatch,s.name) for s in specs}))
    write(trial.a.folder/"schema.json",kit.get_tool_schemas())
    return kit

def client(prompt,url,token,*,timeout_s=300):
    env={k:v for k,v in os.environ.items() if k.upper() not in
          ("OPENAI_API_KEY","CODEX_API_KEY","OPENAI_BASE_URL","DEEPSEEK_API_KEY","CODEX_THREAD_ID","CODEX_INTERNAL_ORIGINATOR_OVERRIDE")}
    env.update(BURGER2_MCP_TOKEN=token,NO_PROXY="127.0.0.1,localhost,"+env.get("NO_PROXY",""))
    exe=shutil.which("codex")
    if not exe:
        raise RuntimeError("Install the official Codex CLI and sign in via ChatGPT.")
    def run(cmd,**kw):
        return subprocess.run([exe,*cmd],env=env,text=True,encoding="utf8",errors="replace",capture_output=True,**kw)
    login=run(["login","status"],timeout=15)
    if login.returncode or "logged in using chatgpt" not in (login.stdout+login.stderr).lower():
        raise RuntimeError("This experiment requires an existing ChatGPT login. No API fallback.")
    meta={"cli":run(["--version"],timeout=10).stdout.strip(),"model_requested":MODEL,"auth":"ChatGPT","usage":{},"items":[]}
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="b2_empty_") as wd:
        args=["exec","--ephemeral","--no-subagents","--ignore-user-config","--skip-git-repo-check","--sandbox","read-only",
              "--disable","shell_tool","--color","never","--json","-m",MODEL,"-C",wd]
        for setting in ['web_search="disabled"','model_reasoning_effort="medium"',f'mcp_servers.uni_robot_agent.url="{url}"',
                      'mcp_servers.uni_robot_agent.bearer_token_env_var="BURGER2_MCP_TOKEN"',
                      'mcp_servers.uni_robot_agent.tool_timeout_sec=100','mcp_servers.uni_robot_agent.required=true',
                      'mcp_servers.uni_robot_agent.default_tools_approval_mode="approve"',
                      'mcp_servers.uni_robot_agent.supports_parallel_tool_calls=false']:
            args.extend(["-c",setting])
        try:
            proc=run(args+["-"],input=prompt,cwd=wd,timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {**meta,"status":"timeout"}
        meta["exit_code"]=proc.returncode
        for line in proc.stdout.splitlines():
            try:
                event=json.loads(line)
            except ValueError:
                continue
            if event.get("type")=="item.completed":
                item=event["item"]
                meta["items"].append(item.get("type"))
                if item.get("type")=="agent_message":
                    meta["final"]=item["text"][:1600]
            elif event.get("type")=="turn.completed":
                meta["usage"]=event.get("usage",{})
            elif event.get("type") in ("error","turn.failed"):
                print(str(event.get("message",event.get("error",""))).replace(token,"[removed]")[:380])
        if proc.returncode:
            print(proc.stderr.replace(token,"[removed]")[-950:])
    meta["wall_seconds"]=round(time.perf_counter()-start,2)
    return meta

def episode(mode,asset,target,suffix=""):
    folder=OUT/f"astra_{mode}_{asset}_{target}{suffix}"
    if (folder/"result.json").exists() or (folder/"tools.json").exists():
        raise FileExistsError(folder)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t=pool.submit(Trial,mode,asset,target,folder).result()
        token=secrets.token_urlsafe(32)
        kit=toolkit(t,pool)
        server=HttpMcpServer(SerialToolExecutor(kit),auth_token=token)
        try:
            url=server.start()
            meta=client(t.prompt,url,token)
            print(meta,flush=True)
            write(folder/"client.json",meta)
            if t.calls:
                result=pool.submit(t.save,meta).result()
                print(folder.name,result["termination"],result["measured"],flush=True)
            if meta.get("exit_code")!=0 or not t.calls:
                raise RuntimeError("No completed agent run. See status above.")
        finally:
            try:
                server.stop()
            except TimeoutError as e:
                print("Host shutdown warning:",e)
            kit.close()
            pool.submit(t.a.close).result()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["surface","cartesian"])
    parser.add_argument("asset")
    parser.add_argument("target")
    parser.add_argument("--suffix",default="")
    episode(**vars(parser.parse_args()))
