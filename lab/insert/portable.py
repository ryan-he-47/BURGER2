"""Portable review only. Copy the selected, inspectable outputs, never the working tree."""
from source import *
from zipfile import ZipFile,ZIP_DEFLATED
import re,shutil

TOP=OUT.parent
ZIP=TOP/"BURGER2-review.zip"
def build():
    static=["demo/between.mp4","demo/between.png","station_check.json",
        "pilot/joined.jsonl","pilot/summary.json","sketch/scores.json","sketch/ablation.json",
        "sketch/lift.json","sketch/physics/outcomes.jsonl","insert/audit.json",
        "insert/auto/followup.json","insert/film/verified.json","insert/upright_slow/parquet_replay.json"]
    for name in ("heart","fish","star","upright"):
        static.extend([f"insert/film/{name}.mp4",f"insert/film/{name}_draw.png"])
    for pat in ("pilot/photos/*/*.png","pilot/*/episodes/*/entry.json","sketch/physics/episodes/*/entry.json"):
        static.extend(p.relative_to(TOP).as_posix() for p in TOP.glob(pat))
    assert len(list((TOP/"sketch/physics/episodes").glob("*/entry.json")))==54
    h=(TOP/"index.zh.html").read_text(encoding="utf8")
    h=h[:h.index('<section id="data">')]+'''<section id="data"><div class="eyebrow">03 &nbsp; / &nbsp; 离线演示</div>
<h2>怎样理解这些结果</h2><div class="files"><div class="file"><b>动作来自仿真控制器</b>
<p>曲面双臂基线采用同侧 Panda。抓放改写保留 LIBERO 原臂，在侧方加装执笔臂。后者的两臂呈直角，命令接口也与前者不同。录像以命令回放的状态渲染，笔迹根据接触位置和阈值显示。没有真机或 VLA 新能力的验证。</p>
<a href="insert/film/verified.json">录像记录</a><a href="insert/audit.json">抓放台账</a></div>
<div class="file"><b>单场景的可行性验证</b><p>在一项奶油奶酪入篮任务上，从 8 条不同原始示范合成了 18 条通过检查的正例。新取的六条只测试五角星。不同图案、场景或物体仍需另行检验。</p>
<a href="insert/auto/followup.json">追加六条</a><a href="insert/upright_slow/parquet_replay.json">转换回放</a></div></div>
<p class="info">本地研究预览。Quick, Draw! 由 Google, Inc. 提供，使用 CC BY 4.0。原稿经过缩放、坐标变换与重定时。包含基于 LIBERO、YCB 和 Google Scanned Objects 的仿真渲染。原始资产及各自许可保留在来源项目。未打包原模型、完整训练集或权重。</p>
</section></main><footer>BURGER2　·　独立研究记录　·　离线预览版</footer>
'''+h[h.index("<script>"):]
    h=h.replace('<a href="../../lab/scale/transfer.md">布局与模型</a>','')
    files={"index.html":h,"inspect.html":(TOP/"inspect.html").read_text(encoding="utf8"),
           "sketch/explore.html":(TOP/"sketch/explore.html").read_text(encoding="utf8")}
    for page,url in [("inspect.html","index.html"),("sketch/explore.html","../index.html")]:
        files[page]=re.sub('<a href="(?:\\.\\./)+lab/[^"]+">[^<]+</a>','<a href="'+url+'">回到录像与诊断</a>',files[page])
    files["README.txt"]="解压完整目录，用桌面浏览器打开 index.html 即可。无需联网。请勿从压缩包内直接运行。此包仅供内部研究展示。\\n原始来源\\nhttps://github.com/googlecreativelab/quickdraw-dataset\\nhttps://creativecommons.org/licenses/by/4.0/\\nhttps://github.com/Lifelong-Robot-Learning/LIBERO\\nhttps://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets\\nhttps://research.google/resources/datasets/scanned-objects-google-research/\\nhttps://www.ycbbenchmarks.com/".replace("\\n","\n")
    def check(b):
        for x in (b"local_workspace",b":/Users/",b"Users\\",b"file://",b"../lab/",b"OPENAI_API_KEY"):
            assert x not in b,x
    tmp=TOP/"BURGER2-review.partial.zip"
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=4) as z:
        for name,txt in files.items():
            check(txt.encode())
            z.writestr(name,txt.encode())
        for name in static:
            src=TOP/name
            assert src.is_file() and src.resolve().is_relative_to(TOP.resolve())
            if src.suffix in (".json",".jsonl"):
                check(src.read_bytes())
            z.write(src,name)
    with ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        dst=DIR/"offline"/fingerprint(tmp)[:12]
        for name in z.namelist():
            assert (dst/name).resolve().is_relative_to(dst.resolve())
        z.extractall(dst)
    tmp.replace(ZIP)
    dump(DIR/"portable.json",dict(test=str(dst/"index.html"),sha256=fingerprint(ZIP),files=len(files)+len(static)))
    print("Verified",len(static)+len(files),"entries,",ZIP.stat().st_size,"bytes")
if __name__=="__main__":build()
