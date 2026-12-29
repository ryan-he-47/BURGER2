"""One locally re-imported episode as an HF Datasets Parquet file, plus lossless source map."""
from source import *
import sys,io
os.environ.update(HF_DATASETS_OFFLINE="1",HF_HUB_OFFLINE="1",HF_DATASETS_DISABLE_PROGRESS_BARS="1",
                  HF_HOME=str(DIR/"hf"),HF_DATASETS_CACHE=str(DIR/"hf/datasets"))
import numpy as np
import datasets as hf
from conversion import FILE,BRIDGE
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

UP=OUT/"upright_slow"
TABLE=UP/"episode_925.parquet"
RGB=OUT/"dataset/rgb/star14.npz"
KEYS=("observation.images.image","observation.images.image2","observation.images.pen")
PROMPT="Pick up the cream cheese. Draw a five-pointed star about 14 mm across on the exposed broad side near the free end. Then place the pack in the basket."
def png(x):
    buf=io.BytesIO()
    Image.fromarray(x).save(buf,format="PNG",compress_level=3)
    return dict(bytes=buf.getvalue(),path=None)

def write():
    v=load(UP/"summary.json")["draw"]
    assert v["passed"]
    shape=load(OUT/"dataset/rgb/star14.json")
    assert shape["sha256"]==fingerprint(RGB) and shape["sim"]==v["simulation"]
    rgb=np.load(RGB)["rgb"]
    n=len(rgb)
    assert n==v["source_frames"]+v["inserted"] and n==shape["frames"]
    d=np.load(UP/"14_draw/actual.npz")
    a=np.load(UP/"14_draw/actions.npz")
    q=d["qpos"][np.arange(n)*25][:,np.r_[0:9,58:66]]
    x=np.c_[a["action"][:n],a["target"][:n]]
    spec={k:hf.Image() for k in KEYS}
    spec.update({"observation.state":hf.Sequence(hf.Value("float32"),length=17),
        "action":hf.Sequence(hf.Value("float32"),length=14),"timestamp":hf.Value("float32"),
        "frame_index":hf.Value("int64"),"episode_index":hf.Value("int64"),"index":hf.Value("int64"),
        "task_index":hf.Value("int64"),"language_instruction":hf.Value("string")})
    schema=hf.Features(spec).arrow_schema
    with pq.ParquetWriter(TABLE,schema=schema,compression="zstd") as w:
        for start in range(0,n,32):
            ids=np.arange(start,min(n,start+32))
            cols={key:[png(rgb[i,k]) for i in ids] for k,key in enumerate(KEYS)}
            cols.update({"observation.state":q[ids].astype("f4").tolist(),"action":x[ids].astype("f4").tolist(),
                 "timestamp":(ids/20).astype("f4"),"frame_index":ids,"episode_index":np.zeros_like(ids),
                 "index":ids,"task_index":np.zeros_like(ids),"language_instruction":[PROMPT]*len(ids)})
            w.write_table(pa.Table.from_pydict(cols,schema=schema))
    print("written",len(rgb),TABLE.stat().st_size,flush=True)

def read():
    from hashlib import sha256
    local=np.load(BRIDGE)
    assert str(local["sha256"])==fingerprint(FILE)
    idx=np.load(UP/"episode_925.npz")["source_frame_index"]
    ds=hf.Dataset.from_parquet(str(TABLE),cache_dir=str(DIR/"hf/cache_925"),keep_in_memory=False)
    n=len(ds)
    assert n==len(idx) and (idx>=0).sum()==157
    rgb=np.load(RGB)["rgb"]
    q=np.load(UP/"14_draw/actual.npz")["qpos"][np.arange(n)*25][:,np.r_[0:9,58:66]]
    actions=[]
    for i,row in enumerate(ds):
        assert row["frame_index"]==i==row["index"] and abs(row["timestamp"]-i*.05)<2e-6
        assert row["language_instruction"]==PROMPT
        np.testing.assert_array_equal(row["observation.state"],q[i].astype("f4"))
        for k,key in enumerate(KEYS):
            np.testing.assert_array_equal(np.asarray(row[key]),rgb[i,k])
        actions.append(row["action"])
    x=np.asarray(actions,dtype=np.float32)
    np.testing.assert_array_equal(x[idx>=0,:7],local["action"])
    np.testing.assert_array_equal(idx[idx>=0],np.arange(157))
    np.savez_compressed(DIR/"table925_readback.npz",commands=x,table_sha256=fingerprint(TABLE))
    report=dict(source_episode=925,source_hdf5_demo=14,prompt=PROMPT,seconds_per_action=.05,
        hf_datasets=hf.__version__,parquet_sha256=fingerprint(TABLE),frames=n,rgb_decoded=3*n,
        source_actions_matched=157,inserted=int((idx<0).sum()),float32_action_sha256=sha256(x.tobytes()).hexdigest(),
        image_fields=KEYS,action_layout="OSC_POSE7 + radian q7",state_layout="q7 / fingers2 / pen-arm q7 / axial slide1",
        external_mapping="episode_925.npz",format="single HF Datasets Parquet, custom state and action dimensions")
    dump(UP/"parquet.json",report)
    print("HF readback OK",n,3*n,flush=True)

if __name__=="__main__":
    write()
    read()
