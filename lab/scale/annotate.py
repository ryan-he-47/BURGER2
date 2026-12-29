"""Resumable on-device annotation, grounded in the frozen task manifest."""
import argparse,json,re
from collections import Counter
from registry import lex,DEST,rows,json_lines,write_json,read_json,hash_file,ROOT

LANG=("zh","en")
ZPOS=dict(zip(lex.POSITIONS,["左下角","底部中央","右下角","左侧中部","正中央","右侧中部","左上角","顶部中央","右上角"]))
ZS=dict(zip(lex.SIZES,["小号","中号","大号"]))
STYLES={
    "en":["lead with the drawing verb","lead with the location","give a polite request",
          "give a short spoken command","mention the carrier first","give a direct instruction"],
    "zh":["直接给口语指令","先说物体与位置","用礼貌请求句","用简短的命令句","以‘麻烦’开头","以‘在’开头"]}
def prompt(t,lang,i,retry=False):
    a,c=lex.ASSETS[t["asset"]],lex.CATEGORIES[t["category"]]
    s,p=t["size"],t["position"]
    style=STYLES[lang][i%len(STYLES[lang])]
    if lang=="zh":
        text=(f"给绘画机器人写一句简洁自然的中文指令，{style}。必须包含以下原词并绑定正确角色。"
            f"承载物是{a['zh']}，定位框是物体上标出的正方形，框内位置是{ZPOS[p]}，要画一{c['zh_classifier']}{ZS[s]}的{c['zh']}。"
            "只画一个图案。保留‘标出的正方形’和大小词。只用画或画出，不加颜色、画法、工具、转动或其他动作。只输出原句。")
    else:
        text=(f"Give one natural English instruction to a drawing robot. Please {style}. "
            f"Use these exact terms with correct roles. Carrier: the {a['en']}. Frame on that object: the marked square. "
            f"Position inside that frame: {p}. Draw one motif only: a {s} {c['en']}. "
            "Use draw or sketch. Keep the size word and the position. No added details, tools, colours or other actions. Output only the instruction.")
    if retry:
        text+=(" 上次的句子未通过校验。可以照此句式修改语气，勿修改含义。" if lang=="zh"
               else " Your first wording failed. Preserve this meaning and vary only the tone. ")+lex.canonical(lang,t)
    return [dict(role="user",content=text)]

def inspect_prompt(t):
    return [dict(role="user",content=(
        "Review one synthetic robot drawing task. All objects are rigid and have a blank marked square. "
        "Classify potential textual ambiguity, not whether the art is realistic. A picture can match its carrier. "
        "Use one code first: SAME if the carrier and picture could be confused, FRAME if the picture could be confused "
        "with the square, OTHER for another concrete issue, CLEAR otherwise. Add a short English reason after a dash. "
        f"Carrier = {lex.ASSETS[t['asset']]['en']}. Picture = {lex.CATEGORIES[t['category']]['en']}.") )]

def parse_review(reply):
    m=re.match(r"^(SAME|FRAME|OTHER|CLEAR)\b",reply.strip(),flags=re.I)
    return m[1].upper() if m else "UNPARSED"

def guard(text,lang,t):
    errors=lex.validate(text,lang,t)
    if "\n" in text.strip() or len(text)>(80 if lang=="zh" else 175):
        errors.append("not_single_short_line")
    if lang=="zh" and re.search("[a-zA-Z]",text):
        errors.append("unexpected_latin")
    if lang=="en" and re.search("[\u3400-\u9fff]",text):
        errors.append("unexpected_cjk")
    return errors

def key(r,l):
    return r["id"]+"/"+l

def build(raw,panel,dest):
    results=[]
    for r in panel:
        rec=dict(id=r["id"],task=r["lex"],text={},method={},tries={})
        for lang in LANG:
            t=r["lex"]
            trials=[]
            k=key(r,lang)
            if k not in raw:
                raise ValueError("missing generation "+k)
            for name in [k,k+"/repair"]:
                if name not in raw:
                    break
                reply=raw[name]["reply"]
                errors=guard(reply,lang,t)
                trials.append(dict(key=name,errors=errors))
                if not errors:
                    break
            if errors:
                reply=lex.canonical(lang,t)
                if guard(reply,lang,t):
                    raise ValueError(("invalid fallback",t,reply,guard(reply,lang,t)))
                tag="template"
            else:
                tag="model" if len(trials)==1 else "repair"
            rec["text"][lang]=reply
            rec["method"][lang]=tag
            rec["tries"][lang]=trials
        rev=raw[key(r,"review")]["reply"]
        rec["opinion"]=parse_review(rev)
        rec["opinion_raw"]=rev
        results.append(rec)
    json_lines(dest/"annotations.jsonl",results)
    print("methods",Counter(k for r in results for k in r["method"].values()),
          "opinions",Counter(x["opinion"] for x in results),flush=True)
    return results

def run(batch,offline,baseline=False):
    import rewrite
    dest=DEST/("baseline_replication" if baseline else "anchored")
    request=prompt if baseline else rewrite.prompt
    review=inspect_prompt if baseline else rewrite.inspect_prompt
    panel=rows("tasks")
    manifest=read_json(DEST/"manifest.json")
    assert manifest["lexicon_hash"]==hash_file(ROOT/"lab/labels/scalelex/catalog.json")
    assert manifest["panel_hash"]==hash_file(DEST/"tasks.jsonl")
    cache=dest/"generations.jsonl"
    raw={item["key"]:item for item in rows(dest.name+"/generations")} if cache.is_file() else {}
    if offline:
        return build(raw,panel,dest)
    from local_model import Model
    net=None
    def fill(requests):
        nonlocal net
        todo=[]
        for k,msg in requests:
            if k in raw:
                if raw[k]["prompt"]!=msg:
                    raise RuntimeError("cached prompt changed: "+k)
            else:
                todo.append((k,msg))
        for j in range(0,len(todo),batch):
            part=todo[j:j+batch]
            if net is None:
                net=Model()
                if any(x["model"]!=net.meta["config_sha256"] for x in raw.values()):
                    raise RuntimeError("model changed")
            y=net.infer([q for _,q in part],budget=64)
            for (k,msg),reply in zip(part,y,strict=True):
                raw[k]=dict(key=k,prompt=msg,reply=reply,model=net.meta["config_sha256"])
            json_lines(cache,list(raw.values()))
            write_json(dest/"model.json",dict(**net.meta,greedy=True,thinking=False,batch=batch,
                                            max_new_tokens=64,requests=len(raw)))
            print(len(raw),y[0][:135],flush=True)
    for l in LANG:
        fill([(key(r,l),request(r["lex"],l,i)) for i,r in enumerate(panel)])
    fill([(key(r,"review"),review(r["lex"])) for r in panel])
    for l in LANG:
        fill([(key(r,l)+"/repair",request(r["lex"],l,i,True)) for i,r in enumerate(panel)
              if guard(raw[key(r,l)]["reply"],l,r["lex"])])
    return build(raw,panel,dest)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--batch",type=int,default=6)
    p.add_argument("--offline-check",action="store_true")
    p.add_argument("--baseline",action="store_true")
    a=p.parse_args()
    run(a.batch,a.offline_check,a.baseline)
