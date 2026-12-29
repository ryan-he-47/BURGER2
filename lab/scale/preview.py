from station_check import *
from observe import Session
def preview():
    board=Image.new("RGB",(4*320,2*240))
    root=OUT/"same"
    for i,eid in enumerate(("bottle_fish","ycb_apple_worm")):
        e=read_json(root/"episodes"/eid/"entry.json")
        with Session(root,e) as v:
            frames=np.flatnonzero(v.plan["phase"]==DRAW)
            for j,k in enumerate((0,frames[0],frames[len(frames)//2],frames[-1])):
                board.paste(v.render(k*SUB,"support_wrist"),(320*j,240*i))
    board.save(OUT/"observations/wrist.png")
if __name__=="__main__":
    preview()
