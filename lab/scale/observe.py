"""Causal three-camera observations plus explicitly separate 16-slot views."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageOps
from station import build, Layout, OUT
from rig import Setup, Patch, SUB, DT
from view import (ReplayView,load,guide,deposits,set_cam,put_dots,add,BOX,
                  IVORY,NAVY,CYAN,sha_array)
from tasks import read_json,write_json
from band import Band,AXIS
from band_movie import WrapDisplay
from movie import label,encode_cmd,BG,TEXT,AQUA,AMBER,PANEL,MUTED
from paths import DRAW,TRAVEL
from robot import model
from scan_rig import RayProbe

CAMS=("head","wrist","support_wrist")


class Session(ReplayView):
    def __init__(self,root,e,w=320,h=240):
        self.entry=e
        self.dataset_root=root
        self.w,self.h=w,h
        cfg=Setup(**e["cfg"])
        self.wrap="arc_mm" in e["spec"]
        self.p=p=Band() if self.wrap else Patch(cfg.asset)
        layout=Layout(**e["layout"]) if e["layout"] is not None else None
        self.m=m=build(cfg,p,layout,beauty=True)
        self.d=mj.MjData(m)
        self.a=load(e,"dynamics",root)
        self.poses=load(e,"poses",root)
        self.plan=load(e,"plan",root)
        assert e["replay"]["verified"]
        assert sha_array(self.a["qpos"])==e["replay"]["qpos_sha256"]
        assert sha_array(self.plan["action"])==e["replay"]["action_sha256"]
        self.steps,self.xyz,self.mats=deposits(load(e,"ink",root))
        if not self.wrap:
            self.guide=guide(RayProbe(model(p,"nominal")),p.span)
        self.col=IVORY if "apple" in cfg.asset else NAVY
        self.work=m.body("work").id
        self.opt=mj.MjvOption()
        self.opt.geomgroup[3],self.opt.geomgroup[5]=0,0
        m.geom("skin").group[0]=4
        self.opt.geomgroup[4]=1
        m.vis.global_.offwidth,m.vis.global_.offheight=w,h
        m.vis.map.znear=.0006
        m.vis.headlight.ambient[:]=.55
        m.vis.headlight.diffuse[:]=.18
        m.vis.headlight.specular[:]=.045
        m.light_diffuse[0]=[.41,.405,.40]
        m.light_diffuse[1]=[.24,.25,.28]
        m.vis.quality.numslices=26
        m.vis.quality.shadowsize=1536
        m.vis.quality.offsamples=4
        self.recolor()
        self.renderer=mj.Renderer(m,height=h,width=w,max_geom=max(4500,len(self.steps)+900))

    def render(self,i,cam,**kwargs):
        d,m=self.d,self.m
        d.qpos[:]=self.a["qpos"][i]
        d.qvel[:]=self.a["qvel"][i]
        t=self.poses["T_WO"][i]
        pos,R=t[:3,3],t[:3,:3]
        if cam=="wide":
            set_cam(m,"overview",[.47,-.15,.34],[-.18,-1.78,.93],[1.,-.10,0.],32)
        if cam=="hands":
            set_cam(m,"overview",[.494,0,.21],[-.13,-.38,.25],[.38,-.13,0.],35)
        if cam=="close":
            if self.wrap:
                set_cam(m,"overview",pos+R@AXIS,[-.03,-.087,.147],[1.,-.30,0.],29)
            else:
                set_cam(m,"overview",pos,[.095,.0,.119],[0.,1.,0.],25)
        mj.mj_forward(m,d)
        if abs(d.xpos[self.work]-pos).max()>1e-10 or abs(d.xmat[self.work]-R.ravel()).max()>1e-10:
            raise ValueError("render pose mismatch")
        self.renderer.update_scene(d,camera=cam if cam in CAMS else "overview",scene_option=self.opt)
        sc=self.renderer.scene
        if cam in ("wide","hands","head"):
            add(sc,BOX,[3.,.03,2.],[.5,1.,.66],[.62,.70,.78,1.])
            add(sc,BOX,[3.,2.,.005],[.5,0.,-.007],[.67,.72,.78,1.])
        # Shadow-map rounding is nondeterministic on this GPU. Keep it only in the film.
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW]=int(cam in ("wide","hands"))
        if not self.wrap:
            put_dots(sc,*self.guide,pos,R,.00031,CYAN)
        count=np.searchsorted(self.steps,i,side="left")
        put_dots(sc,self.xyz[:count],self.mats[:count],pos,R,.00048,self.col)
        return Image.fromarray(self.renderer.render()).convert("RGB")


def q16(q):
    """Masked pen gripper placeholder. Right gripper in metres of total opening."""
    return np.c_[q[:,:7],np.zeros(len(q)),q[:,8:15],q[:,15:17].sum(1)].astype(np.float32)


def export(root,e,dest):
    with Session(root,e) as v:
        a=v.a
        controls=v.plan["action"]
        states=q16(np.vstack([a["qpos"][::SUB],a["final_qpos"]]))
        cmds=np.c_[controls[:,:7],np.zeros(len(controls)),controls[:,7:14],2*controls[:,14]].astype(np.float32)
        np.testing.assert_array_equal(np.c_[cmds[:,:7],cmds[:,8:15],cmds[:,15]*.5],controls)
        mask=np.ones(16,bool)
        mask[7]=False
        data=dict(q16=states[:-1],next_q16=states[1:],command16=cmds,mask=mask)
        n=len(controls)
        calib={}
        for cam in CAMS:
            data[cam]=np.empty((n,240,320,3),np.uint8)
            calib["T_WC_"+cam]=np.tile(np.eye(4),(n,1,1))
            f=120/np.tan(.5*np.deg2rad(v.m.cam(cam).fovy[0]))
            calib["K_"+cam]=np.array([[f,0,159.5],[0,f,119.5],[0,0,1.]])
        for j in range(n):
            for cam in CAMS:
                data[cam][j]=v.render(j*SUB,cam)
                c=v.d.cam(cam)
                calib["T_WC_"+cam][j,:3,:3]=c.xmat.reshape(3,3)*[1.,-1.,-1.]
                calib["T_WC_"+cam][j,:3,3]=c.xpos
        for key in ("link0","support_link0"):
            T=np.eye(4)
            T[:3,:3]=v.d.body(key).xmat.reshape(3,3)
            T[:3,3]=v.d.body(key).xpos
            calib["T_WB_"+key]=T
        dest.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest/"sample.npz",**data)
        np.savez_compressed(dest/"calibration.npz",**calib)
        with np.load(dest/"sample.npz",allow_pickle=False) as saved:
            for k,x in data.items():
                np.testing.assert_array_equal(saved[k],x)
        np.testing.assert_allclose(calib["T_WC_head"],np.broadcast_to(calib["T_WC_head"][0],(n,4,4)))
        for cam in CAMS[1:]:
            T=calib["T_WC_"+cam]
            assert np.max(abs(T-T[0]))>.01
        row=dict(id=e["id"],n=n,views=CAMS,source=root.relative_to(OUT).as_posix(),
                 command_recovered=True,readback_equal=True,fp=e["replay"],
                 next_command_mae_rad=float(abs(states[1:,:7]-cmds[:,:7]).mean()),dt=SUB*DT)
        write_json(dest/"meta.json",row)
        print(e["id"],"three views",n,flush=True)


class Interruptions(WrapDisplay):
    def make(self,i):
        im=super().make(i)
        d=ImageDraw.Draw(im)
        v=self.v
        j=i//SUB
        s=v.plan["stroke"][j]
        if s>=0:
            part=v.entry["parts"][s]
            st=v.plan["phase"][j]
            title=f"Stroke {part['source_stroke']+1}/3     Segment {s+1}/{self.nstrokes}"
            if part["restart"]:
                title=("Reorient" if st==TRAVEL else "Resume")+"    "+title
            d.rounded_rectangle((43,561,540,607),8,fill=BG)
            label(d,(60,584),title,19,AQUA if part["restart"] else TEXT,"bold")
        d.rectangle([33,13,688,44],fill=BG)
        label(d,(38,30),"BURGER2    /    LIFT, TURN AND RESUME    /    42° TILT LIMIT",17,AQUA,"bold")
        d.rectangle([1180,809,1549,839],fill=PANEL)
        tilt=np.degrees(np.arccos(np.clip(-v.a["axis_W"][i,2],-1,1)))
        label(d,(1182,825),f"Pen tilt   {tilt:5.1f}°",18,MUTED,"mono")
        return im


def film(root,e,preview):
    dest=OUT/"demo"
    dest.mkdir(exist_ok=True,parents=True)
    assert e["accepted"]
    with Session(root,e,912,548) as v:
        v.entry["width_mm"]=e["spec"]["arc_mm"]
        monitor=Interruptions(v,3)
        ids=list(range(0,len(v.a["fn"]),60))
        marks=np.flatnonzero(v.plan["phase"]==DRAW)
        feature=round(marks[len(marks)*3//4]*SUB/60)
        sub=dest/"between.part.mp4"
        proc=None if preview else subprocess.Popen(encode_cmd(sub,1600,900,25,crf=17),stdin=subprocess.PIPE)
        try:
            for k,i in enumerate(ids):
                if preview and k not in (0,feature,len(ids)-1):
                    continue
                im=monitor.make(i)
                if k in (0,feature,len(ids)-1):
                    im.save(dest/("between"+(str(k) if k!=feature else "")+".png"))
                if proc:
                    proc.stdin.write(im.tobytes())
                if k%100==0:
                    print(k,len(ids),flush=True)
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("encoding failed")
        if proc:
            sub.replace(dest/"between.mp4")
            write_json(dest/"between.json",dict(episode=e["id"],frames=len(ids),fps=25,stride=60,
                       simulation_dt=DT,speed=3,source=e["replay"],parts=e["parts"],seams=e["metrics"]["seams"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("sample","preview","film"))
    cli.add_argument("--folder",default="same")
    cli.add_argument("--ids",nargs="+")
    args=cli.parse_args()
    root=OUT/args.folder
    ids=args.ids or (["bottle_fish","ycb_apple_worm"] if args.mode=="sample" else ["band_120"])
    for name in ids:
        e=read_json(root/"episodes"/name/"entry.json")
        if args.mode=="sample":
            export(root,e,OUT/"observations"/name)
        else:
            film(root,e,args.mode=="preview")
