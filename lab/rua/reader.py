"""Render the English research record and a one-file reading copy without any data dependencies."""
import base64,re
from markdown_it import MarkdownIt
from experiment import DEST

CSS="""
*{box-sizing:border-box}
body{margin:0;background:#f4f6f5;color:#132d3e;font:18px/1.65 'Segoe UI',Arial,sans-serif}
main{max-width:1190px;width:93%;margin:22px auto 70px;padding:44px 56px 65px;background:#fff;border:1px solid #dce6e2;border-radius:16px}
nav{background:#0e1b26;font-weight:700;padding:16px 4%;color:#eef9f5;font-size:14px;letter-spacing:.08em}
nav a{float:right;color:#8be8d7}
h1,h2,h3{line-height:1.18;letter-spacing:-.025em;text-wrap:balance}
h1{font-size:clamp(32px,4.2vw,56px);margin:0 0 22px}
h2{font-size:clamp(26px,2.7vw,36px);margin:46px 0 16px;border-top:1px solid #dbe7e3;padding-top:32px}
h3{font-size:23px;margin:35px 0 12px}
p,li{max-width:880px}
p{margin:14px 0}
li{margin-bottom:9px}
main>p:first-of-type{color:#126e62;font-size:16px}
main>p.intro{font-size:22px;line-height:1.53}
img{width:100%;border-radius:10px;display:block;margin:24px auto}
p:has(>img){max-width:none}
a{color:#076e64;text-underline-offset:3px}
code{font: .9em Consolas,monospace;color:#08564c;background:#edf4f2;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
.table{overflow:auto;border:1px solid #d6e1de;margin:22px 0;border-radius:10px}
table{border-collapse:collapse;font-size:15px;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;border-bottom:1px solid #e1e7e5;padding:9px 11px;white-space:nowrap}
th{color:#e8f9f5;background:#183446}
tr:nth-child(even){background:#f3f6f5}
tr:last-child td{border-bottom:none}
footer{border-top:1px solid #d6e1de;padding-top:20px;margin-top:36px;color:#516b73;font-size:15px}
@media(max-width:720px){main{margin-top:12px;border:0;padding:22px 15px 34px;width:96%}body{font-size:16px}nav{font-size:12px}main>p.intro{font-size:19px}img{border-radius:4px}}
@media print{body,main{background:white;color:black;font-size:10pt}main{border:none;width:100%;padding:0;margin:0}nav{display:none}.table{overflow:visible}table{font-size:8.2pt}th,td{padding:4px 5px}th{background:#eee;color:#102939}h1{font-size:25pt}h2{font-size:17pt}h3{font-size:14pt}h1,h2,h3{break-after:avoid}.table,li,img{break-inside:avoid}img{max-height:220mm;object-fit:contain}main>p.intro{font-size:13pt}}
"""
def render(embedded):
    text=(DEST/"REPORT.md").read_text("utf8")
    if embedded:
        text=text.split("\n## Reproduction")[0]
        text="\n".join(line for line in text.splitlines() if not line.startswith("[Watch and inspect"))
        text=re.sub(r" \[Example prompt\].*$","",text,flags=re.M)
        text=re.sub(r" \[Time-resolved example\].*$","",text,flags=re.M)
        text=re.sub(r" \[Solver results\].*$","",text,flags=re.M)
    content=MarkdownIt("commonmark",{"html":False}).enable("table").render(text)
    content=content.replace("<table>",'<div class="table"><table>').replace("</table>","</table></div>")
    content=content.replace("<p>GPT-6.3",'<p class="intro">GPT-6.3',1)
    nav='<a href="index.html">Open trial explorer</a>'
    foot="The trial explorer includes the MP4 replays, original camera frames and model calls."
    if embedded:
        nav=""
        foot="Reading copy. The separate BURGER2-Astra-bimanual archive includes films, tool logs, camera frames and numerical checks."
        content=re.sub(r'<a href="(?!https?:)[^"]+">(.+?)</a>',r'\1',content)
        def image_data(match):
            src=DEST/match.group(1)
            assert src.suffix==".png" and src.is_file()
            return 'src="data:image/png;base64,'+base64.b64encode(src.read_bytes()).decode("ascii")+'"'
        content=re.sub(r'src="(.+?\.png)"',image_data,content)
    html=f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BURGER2 · GPT-6.3 Astra and bimanual drawing</title><style>{CSS}</style></head>
<body><nav>{nav}BURGER2 &nbsp; / &nbsp; EXPERIMENT NOTES</nav><main>{content}
<footer>{foot}</footer></main></body></html>"""
    dest=DEST.parent/"BURGER2-Astra-reading-copy.html" if embedded else DEST/"read.html"
    dest.write_text(html,encoding="utf8")
    print(dest.name,dest.stat().st_size)
if __name__=="__main__":
    for embedded in [False,True]:render(embedded)
