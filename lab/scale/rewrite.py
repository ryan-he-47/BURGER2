"""Few-shot instruction paraphrasing and a separate, explicitly non-binding pair classifier."""
from registry import lex,hash_bytes
import re
ZPOS=dict(zip(lex.POSITIONS,["左下角","底部中央","右下角","左侧中部","正中央","右侧中部","左上角","顶部中央","右上角"]))
ZS=dict(zip(lex.SIZES,["小号","中号","大号"]))
STYLES={
    "en":[
       "In the top center of the marked square on the bottle, sketch a small fish.",
       "On the bottle, draw a small fish in the top center of the marked square.",
       "Could you draw a small fish in the top center of the marked square on the bottle?",
       "Please sketch a small fish at the top center of the marked square on the bottle.",
       "At the top center of the marked square on the bottle, please draw a small fish.",
       "Sketch a small fish on the bottle, in the top center of the marked square."],
    "zh":[
       "在瓶子上标出的正方形顶部中央，画一条小号的鱼。",
       "麻烦在瓶子上标出的正方形顶部中央画一条小号的鱼。",
       "能在瓶子上标出的正方形顶部中央画条小号的鱼吗？",
       "请把一条小号的鱼画在瓶子上标出的正方形顶部中央。",
       "请在瓶子上标出的正方形顶部中央，绘制一条小号的鱼。",
       "帮我在瓶子上标出的正方形顶部中央画条小号的鱼。"]}
EX=dict(asset="bottle",category="fish",position="top center",size="small")

def style_no(t,l):
    # The style draw does not depend on corpus order or on one task label in isolation.
    seed="b2-2|"+l+"|"+"|".join(t[k] for k in sorted(t))
    return int(hash_bytes(seed.encode())[:8],16)%len(STYLES[l])

def prompt(t,lang,i,retry=False):
    n=(style_no(t,lang)+int(retry)*3)%len(STYLES[lang])
    edit=("Rewrite this robot command naturally. Keep the object, marked square, location, size and motif exactly as stated. Give only the command. "
          if lang=="en" else "请仿照下面的例子改写指令。物体、标出的正方形、位置、大小、图案不能变。只输出改写的句子。")
    return [dict(role="user",content=edit+lex.canonical(lang,EX)),
            dict(role="assistant",content=STYLES[lang][n]),
            dict(role="user",content=lex.canonical(lang,t))]

def inspect_prompt(t):
    toy=[("mug","cat","CLEAR"),("bottle","square","FRAME"),("apple","apple","SAME"),
         ("tall mug","coffee cup","SAME"),("yellow mug","square","FRAME"),("bottle","star","CLEAR")]
    def q(a,c):
        return f"Object: {a}. Drawing: {c}."
    brief="Classify a drawing task. If the drawing is a square, answer FRAME. If the drawing is the same type of object as its support, answer SAME. Otherwise answer CLEAR. One word only. "
    messages=[]
    for j,(a,c,label) in enumerate(toy):
        messages+=[dict(role="user",content=(brief if not j else "")+q(a,c)),dict(role="assistant",content=label)]
    return messages+[dict(role="user",content=q(lex.ASSETS[t["asset"]]["en"],lex.CATEGORIES[t["category"]]["en"]))]

def norm(text):
    return re.sub(r"[^a-z0-9\u3400-\u9fff]","",text.lower())

def skeleton(text,t,l):
    # Leave distinct prepositions / order visible, but strip variable nouns and article count.
    s=text.casefold().replace("高身马克杯","高马克杯")
    asset,cat=lex.ASSETS[t["asset"]][l],lex.CATEGORIES[t["category"]][l]
    size,pos=(t["size"],t["position"]) if l=="en" else (ZS[t["size"]],ZPOS[t["position"]])
    if l=="zh":
        s=s.replace("一"+lex.CATEGORIES[t["category"]]["zh_classifier"]+size,"@"+size)
        s=s.replace(lex.CATEGORIES[t["category"]]["zh_classifier"]+size,"@"+size)
    s=s.replace("marked square","FRAME").replace("标出的正方形","FRAME")
    for word,tag in [(pos,"POSITION"),(size,"SIZE")]:
        s=s.replace(word,tag)
    if asset==cat:
        if l=="zh":
            s=s.replace(asset+"上","ASSET上")
        else:
            s=s.replace("the "+asset,"the ASSET")
        return re.sub(r"[^a-zA-Z@\u3400-\u9fff]+","",s.replace(cat,"MOTIF"))
    for word,tag in sorted([(asset,"ASSET"),(cat,"MOTIF")],key=lambda x:-len(x[0])):
        s=s.replace(word,tag)
    return re.sub(r"[^a-zA-Z@\u3400-\u9fff]+","",s)
