"use strict";
const runs=window.BOTTLE_RUNS, $=id=>document.getElementById(id);
const names={eight:"Infinity",peaks:"Landscape",fish_right:"Fish →",fish_left:"← Fish",
             train_left:"← Train",train_right:"Train →",cue_01:"Signal A",cue_02:"Signal B"};
let active,layer="ink",currentCall;
const fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):"—";
const pct=x=>fmt(x*100,1)+"%";
const sign=x=>(x>0?"+":"")+fmt(x,Number.isInteger(x)?0:1)+"°";
const text=(el,s)=>{el.textContent=s};
function make(tag,s="",cls=""){let el=document.createElement(tag);if(s!=="")text(el,s);if(cls)el.className=cls;return el}
function button(s,fn){const b=make("button",s);b.type="button";b.onclick=fn;return b}
function press(nodes,i){Array.from(nodes).forEach((b,k)=>b.setAttribute("aria-pressed",k===i?"true":"false"))}
function badge(ok,good,bad){return make("span",ok?good:bad,ok?"badge":"badge warn")}
function degrees(r){return r.rolls.map(v=>Number(v.toFixed(2)))}
function renderPaper(){
  const mode=layer==="auto"?active.auto:active.manual, row=mode.row;
  const el=$("paper"),ctx=el.getContext("2d"),x=u=>768+12*u,y=v=>255-12*v;
  ctx.fillStyle="#f6f5ef";ctx.fillRect(0,0,el.width,el.height);
  ctx.strokeStyle="#e0e3da";ctx.lineWidth=2;
  for(let u=-60;u<=60;u+=10){ctx.beginPath();ctx.moveTo(x(u),0);ctx.lineTo(x(u),el.height);ctx.stroke()}
  for(let v=-20;v<=20;v+=10){ctx.beginPath();ctx.moveTo(0,y(v));ctx.lineTo(el.width,y(v));ctx.stroke()}
  const palette=["#143869","#be4d20","#007763","#854180","#805603","#005d85","#612d0c","#374980"];
  const rolls=degrees(mode),unique=Array.from(new Set(rolls));
  const key=$("key");key.replaceChildren();
  ctx.lineJoin="round";ctx.lineCap="round";
  function path(p,color,width){
    if(!p.length)return;
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
    ctx.moveTo(x(p[0][0]),y(p[0][1]));
    for(let i=1;i<p.length;i++)ctx.lineTo(x(p[i][0]),y(p[i][1]));
    if(p.length===1)ctx.lineTo(x(p[0][0])+.1,y(p[0][1]));
    ctx.stroke();
  }
  if(layer==="paths"){
    mode.paths.forEach(p=>path(p,"#763676",7));text(key,"Accepted pen paths in bottle coordinates");
  }else{
    mode.ink.forEach(g=>path(g.p,layer==="roll"?palette[unique.indexOf(rolls[g.segment])%palette.length]||"#333":"#133467",10.5));
    if(layer==="roll"){
      unique.forEach((v,i)=>{const label=make("span","● "+sign(v));label.style.color=palette[i%palette.length];key.append(label)});
    }else text(key,layer==="auto"?"Same paths with controller-selected rolls":"Contact samples above the 0.15 N threshold");
  }
  const stats=$("figures");stats.replaceChildren();
  let list=layer==="paths"?[["Points",row.points],["Width",fmt(row.plan_width_mm,1)+" mm"],["Height",fmt(row.plan_height_mm,1)+" mm"]]:
      [["Ink span",fmt(row.ink_arc_deg,1)+"°"],["Segments",row.segments],["Roll changes",row.turns]];
  for(let [label,value] of list){let cell=make("div");cell.append(make("span",label),make("strong",value));stats.append(cell)}
  text($("critique"),layer==="auto"?"The controller chooses a roll for each stroke. The model’s submitted geometry, order and pen lifts are retained.":(window.NOTES?.[active.id]?.reading??"The chart shows the bottle surface unrolled at equal scale."));
  el.setAttribute("aria-label",active.title+" · "+layer+". "+$("critique").textContent);
  Array.from($("layers").children).forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.layer===layer)));
}
const labels={observe:"Observe",pick_up:"Pick up",paint:"Paint",finish:"Return"};
const evidence=()=>"evidence/manual_"+active.id+"/";
function pickStep(i){
  let c=active.manual.calls[i],o=c.obs,a=c.arguments;currentCall=c;
  press($("steps").children,i);
  const grid=$("views");grid.replaceChildren();
  for(let j=0;j<c.images.length;j++){
    const f=make("figure"),link=make("a"),img=make("img"),desc=["Scene","Pen wrist","Gripper wrist"][j];
    link.href=evidence()+c.images[j];img.src=link.href;img.alt=desc+" after tool call "+c.call;
    link.target="_blank";link.rel="noopener";link.append(img);f.append(link,make("figcaption",desc));grid.append(f)
  }
  text($("step"),labels[c.name]+" · "+fmt(o.time_s)+" s");
  const lines=[];
  if(c.name==="paint")lines.push("Requested "+sign(a.roll_deg)+" for "+a.strokes.length+(a.strokes.length===1?" stroke.":" strokes."));
  lines.push("Measured roll "+sign(o.measured_roll_deg)+". Peak pen force "+fmt(o.segment_peak_N,3)+" N. Ink contact "+fmt(o.segment_ink_ms/1000,3)+" s.");
  if(c.error)lines.push("Rejected. "+c.error);
  if(o.stop)lines.push(o.stop);
  text($("observation"),lines.join(" "));
  text($("args"),JSON.stringify(a));
  $("seek").disabled=c.begin_step===c.end_step&&c.name!=="observe";
}
function choose(id){
  if(id==="all"||id==="stability")return;
  active=runs.find(r=>r.id===id)||runs[0];
  const m=active.manual,a=m.row,b=active.auto.row;
  press($("cases").children,runs.indexOf(active));
  text($("title"),active.title);text($("brief"),active.goal);
  $("status").replaceChildren(badge(a.layout_pass,"Size & centre pass","Layout failed"),badge(a.physical_pass,"Physical checks pass","Failed · "+a.failed.replaceAll("|",", ")));
  const v=$("film");v.pause();v.poster="films/"+active.id+".jpg";v.src="films/"+active.id+".mp4";$("movie").href=v.src;
  layer="ink";renderPaper();
  for(const [k,f] of Object.entries({raw:"calls.json",agent:"client.json",prompt:"prompt.txt",metric:"entry.json",drift:"drift.json"}))$(k).href=evidence()+f;
  const steps=$("steps");steps.replaceChildren();
  m.calls.forEach((c,i)=>steps.append(button(c.call+" · "+labels[c.name]+(c.name==="paint"?" "+sign(c.arguments.roll_deg):"")+(c.error?" !":""),()=>pickStep(i))));
  pickStep(active.id.startsWith("cue")?1:m.calls.findIndex(c=>c.name==="paint"));
  const tab=$("compareTable");tab.replaceChildren();
  const columns=[
    ["Roll changes",x=>x.turns],["Robot time",x=>fmt(x.duration_s)+" s"],
    ["Ink size (mm)",x=>fmt(x.ink_width_mm,1)+" × "+fmt(x.ink_height_mm,1)],
    ["Centre offset",x=>fmt(x.centre_error_mm)+" mm"],
    ["Path coverage",x=>pct(x.coverage_075)],["Peak force",x=>fmt(x.peak_force_N,3)+" N"],
    ["Peak pen tilt",x=>fmt(x.peak_contact_tilt_deg,1)+"°"],["Peak shift",x=>fmt(x.peak_shift_mm)+" mm"],
    ["Peak rotation in grip",x=>fmt(x.peak_slip_deg)+"°"],["Physical checks",x=>x.physical_pass?"Pass":x.failed.replaceAll("|",", ")]
  ];
  columns.forEach(([name,fn])=>{let tr=make("tr");tr.append(make("td",name),make("td",fn(a)),make("td",fn(b)));tab.append(tr)});
  text($("bound"),"At a fixed roll the nominal 42° tilt limit permits a 48.4 mm strip. Even the best such strip contains only "+pct(a.static_upper_fraction)+" of this path by chart length.");
  $("fraction").style.width=pct(a.static_upper_fraction);
  text($("park"),"With the pen arm parked, peak shift is "+fmt(a.parked_peak_mm)+" mm and peak rotation is "+fmt(a.parked_peak_deg)+"°. During the original run the shift peaks at "+fmt(a.peak_shift_mm)+" mm "+(a.shift_peak_stage==="lower"?"as the bottle is lowered":"in the "+a.shift_peak_stage+" phase")+". The nominal grip centre moves by up to "+fmt(a.grip_centre_peak_mm)+" mm.");
  $("timeseries").href=evidence()+"grip.npz";
  $("solverCard").hidden=!m.sensitivity;
  if(m.sensitivity){
    text($("solverIntro"),active.title+" · Each row uses the same holder commands. The original station uses 200. The two other settings change how the solver handles friction relative to normal contact.");
    $("solverTable").replaceChildren();
    for (const s of m.sensitivity){
      const tr=make("tr"),original=s.impratio===200;
      if(original)tr.className="original";
      tr.append(make("td",s.impratio+(original?" · original":"")),make("td",fmt(s.peak_shift_mm)+" mm"),make("td",fmt(s.peak_slip_deg)+"°"),make("td",fmt(s.peak_force_N,3)+" N"));
      const td=make("td");td.append(badge(s.physical_pass,"Pass",s.failed.replaceAll("|",", ")));tr.append(td);$("solverTable").append(tr)
    }
  }
  window.plotTrial(active);
  document.querySelectorAll("#summary tbody tr").forEach(tr=>tr.classList.toggle("current",tr.dataset.id===active.id));
}
const all=document.querySelector("#summary tbody");
for(const r of runs){
  $("cases").append(button(names[r.id],()=>{location.hash=r.id}));
  const a=r.manual.row,tr=make("tr"),td=make("td"),link=make("a",r.title);tr.dataset.id=r.id;link.href="#"+r.id;
  link.onclick=()=>{$("cases").scrollIntoView({block:"start"})};td.append(link);tr.append(td);
  for(const s of [fmt(a.duration_s,1)+" s",a.turns,fmt(a.ink_width_mm,1)+" mm",fmt(a.peak_force_N,3)+" N",fmt(a.peak_shift_mm)+" mm",fmt(a.peak_slip_deg)+"°"]){tr.append(make("td",s))}
  const end=make("td");end.append(badge(a.physical_pass,"Pass",a.failed.replaceAll("|",", ")));tr.append(end);all.append(tr)
}
$("seek").onclick=()=>{const v=$("film");v.currentTime=currentCall.begin_step*.002/5;v.scrollIntoView({block:"center"});v.play().catch(()=>{})};
Array.from($("layers").children).forEach(b=>{b.onclick=()=>{layer=b.dataset.layer;renderPaper()}});
window.addEventListener("hashchange",()=>choose(location.hash.slice(1)));
choose(runs.some(r=>r.id===location.hash.slice(1))?location.hash.slice(1):runs[0].id);
