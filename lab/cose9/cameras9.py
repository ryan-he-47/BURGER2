"""Contact sheet to pick one fixed presentation camera per object. No changes to trajectories."""
from movie9 import *
from view import set_cam

def sheet(eid):
    e=meta(RUN/"episodes"/eid/"entry.json")
    with Session(RUN,e,352,240) as v:
        ids=np.flatnonzero(v.plan["phase"]==DRAW)
        a=Image.new("RGB",(8*240,5*168),BG)
        for j,f in enumerate((.15,.45,.65,.83,.94)):
            i=ids[int(len(ids)*f)]*SUB
            t=v.poses["T_WO"][i]
            for k in range(8):
                ang=k*np.pi/4
                offset=t[:3,:3]@np.array([.107*np.cos(ang),.107*np.sin(ang),.123])
                set_cam(v.m,"overview",t[:3,3],offset,t[:3,1],17)
                im=v.render(i,"custom")
                a.paste(im.resize((240,164)),(k*240,j*168))
        a.save(TMP/(eid+"_views.png"))

if __name__=="__main__":
    sheet(sys.argv[1])
