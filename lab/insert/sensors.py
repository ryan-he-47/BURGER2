"""Causal RGB exemplars for public-facing data. No simulation overlays or reference graphics."""
from camera import *
CAMS=["agentview","robot0_eye_in_hand","pen"]
DSET=OUT/"dataset"
FILES={"heart02":"trial/heart/2_draw","star02":"trial/star/2_draw",
       "fish02":"trial/generated-fish/2_draw","star07":"trial/star/7_draw",
       "star14":"upright_slow/14_draw"}
RES=128

def calibration(view):
    # Fused mono camera of the MuJoCo renderer. OpenCV axes are right, down, forward.
    left,right=view.g.scene.camera
    pos=(left.pos.copy()+right.pos.copy())/2
    f=normalized(left.forward.copy())
    x=normalized(np.cross(f,left.up.copy()))
    y=normalized(np.cross(f,x))
    world=np.eye(4)
    world[:3,:3]=np.stack((x,y,f),axis=1)
    world[:3,3]=pos
    assert abs(left.frustum_center+right.frustum_center)<1.e-5
    fy=RES*left.frustum_near/(left.frustum_top-left.frustum_bottom)
    center=(RES-1)*.5
    K=np.array([[fy,0.,center],[0.,fy,center],[0.,0.,1.]])
    return K,world

def scan(view,k):
    rgb=[]
    world=[]
    intr=[]
    view.at(SUB*k)
    # Output observation at tick k can see only finished contacts preceding k.
    view.i-=1
    for cam in CAMS:
        im=view.photo("pen") if cam=="pen" else view.photo("native",cam)
        rgb.append(np.asarray(im))
        K,T=calibration(view)
        world.append(T)
        intr.append(K)
    return np.stack(rgb),np.stack(world),np.stack(intr)

def save(name,proof=False):
    folder=OUT/FILES[name]
    replay=load(folder/"replay.json")
    assert replay["peak_error"]<=2e-7 and replay["sustained_all"]
    dest=DSET/"rgb"
    dest.mkdir(parents=True,exist_ok=True)
    v=Film(folder,RES,RES)
    try:
        n=len(v.control["action"])-v.c.finish
        draw=np.flatnonzero(v.control["phase"]=="draw")
        selected=[0,v.info["cut"],int(draw[0]),int(draw[-1]),int(draw[-1]+22),n-1]
        frames=[]
        poses=[]
        intrinsics=[]
        grid=Image.new("RGB",(RES*len(selected),RES*3))
        for t in selected if proof else range(n):
            f,T,K=scan(v,t)
            if t in selected:
                for i,x in enumerate(f):
                    grid.paste(Image.fromarray(x),(RES*selected.index(t),RES*i))
            frames.append(f)
            poses.append(T)
            intrinsics.append(K)
        grid.save(dest/(name+"_grid.png"))
        if proof:return
        frames=np.stack(frames)
        poses=np.stack(poses)
        intrinsics=np.stack(intrinsics)
        assert frames.shape==(n,len(CAMS),RES,RES,3) and frames.dtype==np.uint8
        assert np.all(intrinsics==intrinsics[0])
        assert np.max(abs(poses[:,0]-poses[0,0]))<1e-6
        assert all(np.max(abs(poses[:,j]-poses[0,j]))>.05 for j in [1,2])
        assert np.max(abs(np.linalg.det(poses[:,:,:3,:3])-1.))<1.e-5
        np.savez_compressed(dest/(name+".npz"),rgb=frames)
        np.savez_compressed(dest/(name+"_cameras.npz"),K=intrinsics[0],T_WC=poses)
        dump(dest/(name+".json"),dict(cameras=CAMS,resolution=RES,frames=n,sim=FILES[name],
           sha256=fingerprint(dest/(name+".npz")),pose_digest=fingerprint(dest/(name+"_cameras.npz")),
           layout="N,Cameras,H,W,RGB",timing="before action k, include contact indices < 25*k",
           first_frame_sha256=hashlib.sha256(frames[0].tobytes()).hexdigest(),selected=selected))
        print(name,n,"RGB exported",flush=True)
    finally:v.close()

def paired():
    dest=DSET/"rgb"
    names=["heart02","star02","fish02"]
    base=None
    out=[]
    for name in names:
        z=load(dest/(name+".json"))
        assert z["sha256"]==fingerprint(dest/(name+".npz"))
        assert z["pose_digest"]==fingerprint(dest/(name+"_cameras.npz"))
        rgb=read_arrays(dest/(name+".npz"))["rgb"]
        ctrl=read_arrays(OUT/z["sim"]/"actions.npz")
        cmd=np.column_stack((ctrl["action"],ctrl["target"]))
        if base is not None:
            ref,a=base
            n=min(len(rgb),len(ref))
            first_cmd=int(np.flatnonzero((cmd[:n]!=a[:n]).any(1))[0])
            first_image=[]
            for k in range(3):
                diff=(ref[:n,k]!=rgb[:n,k]).any(axis=(1,2,3))
                step=int(np.flatnonzero(diff)[0]) if diff.any() else n
                first_image.append(step)
            assert min(first_image)>first_cmd,(name,first_cmd,first_image)
            out.append(dict(a=names[0],b=name,command=first_cmd,rgb=first_image))
        else:base=rgb,cmd
    dump(dest/"contrasts.json",out)
    print(out)
if __name__=="__main__":
    for arg in sys.argv[1:]:
        if arg=="paired":paired()
        elif arg!="--proof":save(arg,"--proof" in sys.argv)
