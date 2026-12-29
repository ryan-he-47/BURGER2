"""Link verified experiments and derive an aligned post-handover diagnostic for offline inspection."""
from source import *
import numpy as np

TOP=OUT.parent
def videos():
    band=load(TOP/"demo/between.json")
    assert band["source"]["verified"] and len(band["seams"])==3
    clips=[dict(key="between",title="瓶身环绕画鱼",kind="同侧双臂",speed="3×",file="demo/between.mp4",
           poster="demo/between.png",seconds=band["frames"]/band["fps"],
           steps=[["开始绘制",1.6]]+[[f"第{i}次接笔",round(x["end_tick"]/60-.45,2)] for i,x in enumerate(band["parts"][:3],1)],
           note="鱼形横跨 120 mm 弧长。第一笔分成四段，三次离面转动均未落墨，实测接缝最大 0.064 mm。画布是瓶身的刚性圆柱带。")]
    cfg={"heart":("拿起后画心","SVG","原有的 125 条命令全部保留。夹起包装后插入 227 步保持与绘制，再接回原动作，最后额外检查一秒。"),
         "star":("画一颗五角星","Quick, Draw!","同任务留出示范 07。使用一张真人原稿，按空间路径重定时。微距画面只显示已经发生的接触。"),
         "fish":("画一条生成的鱼","自回归草图","小模型在本机生成的两笔鱼。原始抓放与心形示范相同，输入笔画改变后，执笔臂的运动随之改变。"),
         "upright":("竖持包装画星","跨格式复用","本机 LeRobot 第 925 集对应原始示范 14。包装竖立，笔从反面进入。原有 157 条命令保留，插入 345 步。")}
    checks=load(OUT/"film/verified.json")
    for key,(title,kind,note) in cfg.items():
        m=checks[key]
        assert fingerprint(OUT/f"film/{key}.mp4")==m["sha256"]
        run=OUT/m["source"]
        with np.load(run/"actions.npz") as x:
            ph=x["phase"]
            def start(s):return round(float(np.flatnonzero(ph==s)[0])*.05,2)
            steps=[["夹起",max(0.,round(start("stabilize")-1.55,2))],["落笔",start("touch")],
                   ["接回原动作",start("suffix")],["验收入篮",start("verify")]]
        clips.append(dict(key=key,title=title,kind=kind,speed="1×",file=f"insert/film/{key}.mp4",
             poster=f"insert/film/{key}_draw.png",seconds=m["seconds"],steps=steps,note=note))
    return clips

def conditions():
    rows=load(OUT/"audit.json")["core"]
    out={}
    for j in range(12):
        data=[x for x in rows if x["demo"]==j and x["category"]=="heart"]
        assert len(data)==4
        if any(x["status"]!="completed" for x in data):
            out[j]=dict(fail=data[0]["fail"][0])
            continue
        trace={}
        for x in data:
            run=OUT/x["simulation"]
            with np.load(run/"actions.npz") as a,np.load(run/"actual.npz") as d:
                start=int(np.flatnonzero(a["source_index"]==x["cut"])[0])*25
                frames=np.arange(start,len(d["qpos"]),25)
                height=d["p"][frames,2]
                held=(d["pad"][frames]>.002).all(1)
                trace[x["mode"]]=dict(height=np.round(height*1000,1).tolist(),pads=held.astype(int).tolist(),
                     passed=bool(x["passed"]),basket=bool(all(x["goals"])),off=x["release"]["contact_lost_s"],
                     slip=x["metrics"]["slip_mm"],open=x["release"]["open_index"]-x["cut"])
        out[j]=dict(trace=trace,cut=x["cut"],length=x["source_frames"],split=x["split"])
    return out

def main():
    data=dict(videos=videos(),rows=conditions())
    more=OUT/"auto/followup.json"
    if more.is_file():data["extra"]=load(more)["summary"]
    src=Path(__file__).with_name("hub.html").read_text(encoding="utf8")
    src=src.replace("/*RESULTS*/",json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    (TOP/"index.zh.html").write_text(src,encoding="utf8")
    print("Built",len(src),"characters",len(data["videos"]),"films",len(data["rows"]),"diagnostic rows")
if __name__=="__main__":main()
