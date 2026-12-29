"""Decode all frames and match sample times, actual contact intervals, and lossless stills."""
from source import *
import sys
sys.path.insert(0,str(ROOT/"tmp/lr_av15"))
from PIL import Image
import av
import numpy as np
def check(name):
    f=OUT/"film"
    meta=load(f/(name+".json"))
    src=OUT/meta["run"]/"actual.npz"
    mp4=f/(name+".mp4")
    assert fingerprint(mp4)==meta["digest"] and fingerprint(src)==meta["data_sha256"]
    with np.load(src,allow_pickle=False) as arr:
        force=arr["n"]
        xy=arr["touch"]
    with np.load(f/(name+"_events.npz")) as events:
        sample=events["sample"]
        np.testing.assert_array_equal(sample,np.arange(24,len(force),25))
        np.testing.assert_array_equal(events["force_peak"],force.reshape(-1,25).max(1))
        np.testing.assert_array_equal(events["contacts_through_frame"],(force>=.035).cumsum()[sample])
        marks=events["deposits"]
        np.testing.assert_array_equal(marks[:,1:3],xy[marks[:,0].astype(int),:2])
        assert np.all(force[marks[:,0].astype(int)]>=.035)
        assert np.all(np.diff(marks[:,0])>0)
        assert int(marks[0,0])==meta["start_contact"]
    stills={v:k for k,v in meta["samples"].items()}
    mae={}
    with av.open(str(mp4)) as inp:
        assert len(inp.streams.audio)==0 and len(inp.streams.video)==1
        stream=inp.streams.video[0]
        assert float(stream.average_rate)==20. and stream.codec_context.name=="h264"
        total=0
        for i,frame in enumerate(inp.decode(video=0)):
            assert (frame.width,frame.height)==(1600,900)
            assert abs(float(frame.time)-i*.05)<1e-6
            total+=1
            if i in stills:
                reference=np.asarray(Image.open(f/(name+"_"+stills[i]+".png")).convert("RGB"),dtype=np.int16)
                mae[stills[i]]=float(abs(reference-frame.to_ndarray(format="rgb24")).mean())
    assert total==len(sample)==meta["frames"] and len(mae)==4 and max(mae.values())<6.
    print(name,total,round(max(mae.values()),3),flush=True)
    return dict(frames=total,fps=20,seconds=total/20,mae=mae,sha256=meta["digest"],
         deposits_from_measured_contacts=len(marks),source=meta["run"],max_contact_delay_steps=24)
if __name__=="__main__":
    dump(OUT/"film/verified.json",{k:check(k) for k in ("heart","star","fish","upright")})
