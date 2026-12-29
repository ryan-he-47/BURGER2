"""An explicit separate continuation from an exact replay of an eligible protective stop."""
import argparse,secrets,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mujoco as mj
from apple_agent import (Trial,toolkit,HttpMcpServer,SerialToolExecutor,client,snapshot)
from apple_station import Station
from apple_view import Camera
from apple_spec import (CASES,CACHE,OUT,HERE,MODEL,prompt,MAX_CALLS,read,dump,digest)
from apple_audit import folder_for
from apple_lock import validate

PALM="skin/support_hand"
LIMIT=1.0
def eligible(state,calls):
    return (state["stop"]=="Unexpected collision: "+PALM and set(state["collisions"])=={PALM}
        and state["collisions"][PALM]<=LIMIT and all(not c["obs"].get("ink_ms",0) for c in calls)
        and calls[-1]["name"]=="hand" and len(calls)<MAX_CALLS-1)

def continuation_text(name,prefix,peak):
    return prompt(name)+f"""

Continuation condition. A previous independent session of the same model issued {prefix} calls and paused on a light palm contact during the grasp approach (peak {peak:.4f} N). Its physical state, elapsed time and call count are preserved. No marks yet. There has been no automatic backoff. Start by calling observe. You decide how to proceed. For this continuation, only palm contact with the apple of at most {LIMIT:g} N per contact has been made nonterminal. The flag palm_touch and cumulative palm_peak_N report this contact. Avoid loading the palm. All other protections remain. No automatic grasp or retry."""

class ContactStation(Station):
    active=False
    def _tick(self,*args,**kwargs):
        event=super()._tick(*args,**kwargs)
        # Only the recorded light palm contact ceases to be terminal. Nothing changes in the dynamics.
        if self.active and self.halt=="Unexpected collision: "+PALM:
            history=self.sim.violations
            if set(history)=={PALM} and history[PALM]<=LIMIT:self.halt=None
        return event
    def feedback(self,start,event=None):
        result=super().feedback(start,event)
        if self.active:
            sim=self.sim
            result.update(palm_touch=bool(sim.i and sim.a["forbidden"][sim.i-1] and set(sim.violations)=={PALM}),
                palm_peak_N=round(sim.violations[PALM],4))
        return result

class Continuation(Trial):
    def __init__(self,name,path,source):
        previous=folder_for(name)
        state=read(previous/"state.json")
        calls=read(previous/"calls.json")
        if not eligible(state,calls):raise ValueError("Ineligible episode")
        self.s=ContactStation(name);self.camera=Camera(self.s)
        self.name=name;self.path=path;self.calls=[]
        self.prompt=continuation_text(name,len(calls),state["collisions"][PALM])
        (path/"prompt.txt").write_text(self.prompt,encoding="utf8")
        params=read(previous/"params.json")
        params.update(source=source,prompt_sha256=digest(path/"prompt.txt"),mode="palm_continuation")
        dump(path/"params.json",params)
        try:
            for c in calls:self.act(c["name"],**c["arguments"])
            snapshot(self.s,self.path)
            assert read(path/"state.json")==state
            assert read(path/"calls.json")==calls
            with np.load(previous/"trace.npz") as old,np.load(path/"trace.npz") as new:
                for k in old.files:assert np.array_equal(old[k],new[k]),k
            equal=[digest(previous/f)==digest(path/f) for c in calls for f in c["images"]]
            assert all(equal)
            proof=dict(id=name,prefix_calls=len(calls),prefix_steps=state["steps"],prefix_commands=state["commands"],
                 source_call_digest=digest(previous/"calls.json"),source_state_digest=digest(previous/"state.json"),
                 source_trace_digest=digest(previous/"trace.npz"),matching_views=sum(equal),all_steps_exact=True,
                 source_sha256=digest(HERE/"apple_resume.py"),note_sha256=digest(HERE/"RESUME.md"),
                 original_stop=state["stop"],peak_at_pause_N=state["collisions"][PALM],ceiling_N=LIMIT)
            dump(path/"resume.json",proof)
            self.s.active=True
            self.s.halt=None
        except Exception:
            self.camera.close()
            raise

def test(name):
    path=CACHE/"resume_test";path.mkdir(parents=True,exist_ok=True)
    t=Continuation(name,path,"fixture")
    try:
        t.act("observe")
        o=t.calls[-1]["obs"];print(o["palm_touch"],o["palm_peak_N"])
        x,y,z,gap,*_=o["hand_goal"]
        t.act("hand",x=x+4,y=y,z=z,gap=gap,speed_mm_s=12)
        after=t.calls[-1]["obs"]
        assert not after["palm_touch"] and not after["stop"]
        assert abs(after["hand_tcp"][0]-x-4)<.1
    finally:t.close()
    print("Exact prefix replay and explicit retreat checked.")

def run(name,attempt):
    validate()
    for previous in CACHE.glob("resume_"+name+"_*"):
        if (previous/"resume.json").exists() and len(read(previous/"calls.json"))>read(previous/"resume.json")["prefix_calls"]:
            raise ValueError("Continuation already reached the robot.")
    path=CACHE/f"resume_{name}_{attempt}";path.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t=pool.submit(Continuation,name,path,"codex_chatgpt").result()
        kit=toolkit(t,pool);token=secrets.token_urlsafe(32)
        server=HttpMcpServer(SerialToolExecutor(kit),auth_token=token)
        try:
            url=server.start()
            info=client(t.prompt,url,token,timeout_s=2700)
            dump(path/"client.json",info)
            print("Continuation client",info.get("exit_code"),info.get("wall_seconds"),info.get("usage"),flush=True)
            if info.get("exit_code")!=0 or len(t.calls)<=read(path/"resume.json")["prefix_calls"]:
                raise RuntimeError("Preserve the incomplete continuation for review.")
        finally:
            try:server.stop()
            except TimeoutError as exc:print("Shutdown warning",exc)
            kit.close();pool.submit(t.close).result()

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=CASES);cli.add_argument("--test",action="store_true")
    cli.add_argument("--attempt",type=int,default=1);a=cli.parse_args()
    if a.test:test(a.name)
    else:run(a.name,a.attempt)
