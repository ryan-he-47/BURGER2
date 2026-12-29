"use strict";
const $=s=>document.getElementById(s), trials=window.appleTrials, film=$("film"), scrub=$("scrub");
const fmt=(x,d=2)=>x==null?"—":Number(x).toFixed(d), tag=c=>c.row.continuation?"extra":c.row.stop?"stop":"";
const counted=trials.filter(v=>!v.row.continuation);
const ok=r=>r.lift&&r.all_ink_held&&r.withdrawn&&r.pads_throughout_ink;
$("fraction").textContent=counted.filter(v=>ok(v.row)).length+" / "+counted.length;
const summaries={
  smile:"The palm brushed the apple at 0.118 N. The collision rule stopped the trial before either finger closed. No ink was deposited.",
  worm:"The gripper approached from the side. The apple stayed suspended as the pen traced the worm, its eye and two feelers.",
  eight:"The hand moved above the apple and descended with open jaws. The pen drew both loops in one uninterrupted contact.",
  smile_resume:"Separate follow-up. A new session resumed the stopped approach after light palm contact up to 1 N was allowed. Calls 1–3 are the original failure."
};
let trial,selected,cam=1,traceData=[],focusTimer=0;
const el=(node,content)=>{const e=document.createElement(node);e.textContent=content;return e};
const link=(item,n)=>"#"+item.id+(n?"/"+n:"");
for(const c of trials){
  let a=el("a","");a.append(el("em",""),document.createTextNode(c.title),el("span",c.row.continuation?"Continuation":c.row.stop?"Stopped":"First attempt"));
  a.className=tag(c);a.href=link(c);a.dataset.id=c.id;$("tabs").append(a);
}
function setFacts(id,list){
  $(id).replaceChildren(...list.map(([k,v])=>{let d=el("div","");d.className="metric";d.append(el("span",k),el("b",v));return d}));
}
function mapMode(raw){
  const last=trial.calls.at(-1);
  $("marks").src=raw?"evidence/"+trial.id+"/"+last.images[0]:"films/"+trial.id+"-ink.png";
  $("marks").alt=raw?"Overhead RGB image returned on the final call":"Ink from recorded contact samples";
  $("mapView").setAttribute("aria-pressed",String(!raw));$("topView").setAttribute("aria-pressed",String(raw));
  $("markNote").textContent=raw?"Last overhead image sent to Astra. Rotate it 90° clockwise to read the drawing in the requested orientation.":"Contact samples at or above 0.15 N on a 5 mm grid. Right is +Y and up is −X in the apple frame.";
}
$("mapView").onclick=()=>mapMode(false);$("topView").onclick=()=>mapMode(true);
function media(item){
  trial=item;
  const r=item.row, base="films/"+item.id, dir="evidence/"+item.id+"/";
  document.title=item.title+(r.continuation?" · Continuation":"")+" · BURGER2";
  for(const a of $("tabs").children)a.setAttribute("aria-current",a.dataset.id===item.id?"true":"false");
  film.pause();film.poster=base+".jpg";film.src=base+".mp4";film.load();
  mapMode(false);$("mp4").href=film.src;
  $("prom").href=dir+"prompt.txt";$("log").href=dir+"calls.json";
  $("qualifier").className=tag(item);$("qualifier").textContent=summaries[item.id];
  $("instruction").textContent=item.instruction;
  $("answer").textContent=item.statement||"No final text was captured.";
  $("speed").textContent=(r.duration_s<13?"Real time":"Hand 2×  ·  Pen 5×")+"  ·  Simulation replay, with a one-second final hold.";
  setFacts("metrics",[
    ["Peak lift",fmt(r.peak_lift_mm,1)+" mm"],
    ["Ink while held",r.ink_samples?fmt(100*r.qualified_fraction,1)+"%":"No ink"],
    ["Ink span",r.ink_samples?fmt(r.ink_span_x_mm,1)+" × "+fmt(r.ink_span_y_mm,1)+" mm":"—"],
    ["Placement error",r.return_ok?fmt(r.final_error_mm)+" mm":"No return"],
    ["Hand withdrawn",r.withdrawn?"Yes":"No"]]);
  setFacts("stats",[
    ["Longest qualifying lift",fmt(r.longest_qualified_s)+" s"],
    ["Ink time",fmt(r.ink_time_s)+" s"],
    ["Max. pen load",fmt(r.max_force_N)+" N"],
    ["Hand targets",r.hand_commands],
    ["Pen waypoints",r.waypoints],
    ["Pen safety lifts",r.load_trips]]);
  $("duration").textContent=fmt(r.duration_s)+" s";
  scrub.max=item.steps.at(-1);cam=1;
  $("call").replaceChildren();$("hand").replaceChildren();
  for(const c of item.calls){
    const a=c.arguments,o=c.obs,prefix=r.continuation&&c.call<=r.prefix_calls;
    const name={hand:"Hand target",observe:"Observe",move:"Pen path",done:"Final hold",force_log:"Force log",wait_still:"Wait"}[c.name];
    const label=String(c.call).padStart(2,"0")+" · "+name+" · "+fmt(c.end_step/500)+" s"+(prefix?" · Original":"");
    $("call").add(new Option(label,c.call));
    if(c.name!=="hand")continue;
    const tr=document.createElement("tr");
    const cell=el("td",""),a1=el("a",String(c.call).padStart(2,"0")+(o.stop?" · Stop":""));
    a1.href=link(item,c.call);cell.append(a1);tr.append(cell);
    if(o.stop)tr.className="alert";
    for(const v of [a.x,a.y,a.z,a.gap,fmt(o.gap_mm),...o.finger_N.map(x=>fmt(x))])tr.append(el("td",v));
    tr.dataset.n=c.call;tr.onclick=()=>choose(c.call);$("hand").append(tr);
  }
  drawPlots();tick(0);
}
function showCamera(){
  let has=selected.images.length>0;
  $("photo").hidden=!has;
  if(has){
    $("sensor").src="evidence/"+trial.id+"/"+selected.images[cam];
    $("photo").href=$("sensor").src;
  }
  for(const b of $("cams").children){b.setAttribute("aria-pressed",+b.dataset.cam===cam?"true":"false");b.disabled=!has}
  $("when").textContent=has?"Camera sent after call "+selected.call+" at "+fmt(selected.end_step/500)+" s. Open the image for the original resolution.":"This call returned numbers only.";
}
["Overhead","Front","Pen wrist","Hand wrist"].forEach((name,i)=>{
  let b=el("button",name);b.dataset.cam=i;b.onclick=()=>{cam=i;showCamera()};$("cams").append(b)
});
function readCall(c){
  selected=c;
  $("call").value=String(c.call);$("prev").disabled=c.call===1;$("next").disabled=c.call===trial.calls.length;
  $("seek").disabled=c.begin_step===c.end_step;$("seek").textContent=$("seek").disabled?"No motion":"Play from this call";
  for(const tr of $("hand").children)tr.classList.toggle("active",+tr.dataset.n===c.call);
  const out=JSON.stringify({tool:c.name,arguments:c.arguments,observation:c.obs,error:c.error},null,2);
  $("json").textContent=out.replace(/\[\s*([-.\d]+(?:,\s*[-.\d]+)*)\s*\]/g,(_,nums)=>"["+nums.replace(/,\s*/g,", ")+"]");
  $("json").scrollTop=0;showCamera();
}
function choose(n){location.hash=link(trial,n)}
$("prev").onclick=()=>choose(selected.call-1);$("next").onclick=()=>choose(selected.call+1);
$("call").onchange=e=>choose(+e.target.value);
function route(){
  const [id,no]=location.hash.slice(1).split("/");
  const item=trials.find(x=>x.id===id)||trials.find(x=>x.id==="worm")||trials[0];
  if(item!==trial)media(item);
  readCall(item.calls[Number(no)-1]||item.calls[(item.row.confirmation_call||item.calls.length)-1]);
}
function findIndex(list,step){
  let a=0,b=list.length-1;
  while(a<b){let m=(a+b)>>1;if(list[m]<step)a=m+1;else b=m}
  return a;
}
function drawPlots(){
  $("traces").replaceChildren();
  traceData=[
    ["Apple rise","rise","mm",60,100,"#1e548b"],
    ["Weaker pad","weak","N",.5,12,"#0c7667"],
    ["Pen force","force","N",1.6,2,"#a94c26"]
  ].map(([name,k,unit,gate,max,color])=>{
    const v=trial[k],points=trial.steps.map((step,j)=>(j?"L":"M")+fmt(1000*step/scrub.max,2)+" "+fmt(49-46*Math.max(0,v[j])/max,2)).join(" ");
    const block=el("div","");block.className="trace";block.style.color=color;
    const y=49-46*gate/max;
    block.innerHTML='<div>'+name+'<b></b></div><svg aria-hidden="true" viewBox="0 0 1000 51" preserveAspectRatio="none"><line x2="1000" y1="'+y+'" y2="'+y+'" stroke-dasharray="4 5"/><path d="'+points+'" fill="none" stroke="'+color+'" stroke-width="1.8"/><line y2="51" class="at"/></svg>';
    const svg=block.querySelector("svg");
    svg.onclick=e=>{let b=svg.getBoundingClientRect();seek((e.clientX-b.x)/b.width*scrub.max)};
    $("traces").append(block);
    return {v,unit,txt:block.querySelector("b"),bar:block.querySelector(".at")};
  });
}
function tick(step){
  const j=findIndex(trial.steps,step),x=1000*step/scrub.max;
  scrub.value=step;
  $("clock").textContent=fmt(step/500)+" s · Robot time";
  for(const z of traceData){z.txt.textContent=fmt(z.v[j])+" "+z.unit;z.bar.setAttribute("x1",x);z.bar.setAttribute("x2",x)}
}
function seek(step,run=false){
  film.pause();
  const i=findIndex(trial.frames,step);film.currentTime=i/25;tick(trial.frames[i]);
  if(run){film.scrollIntoView({block:"center"});film.play().catch(()=>{});}
}
scrub.oninput=()=>seek(+scrub.value);
$("seek").onclick=()=>seek(selected.begin_step,true);
function sync(){
  const i=Math.min(trial.frames.length-1,Math.max(0,Math.floor(film.currentTime*25+.001)));
  tick(trial.frames[i]);
}
film.ontimeupdate=sync;film.onseeked=sync;film.onpause=()=>{cancelAnimationFrame(focusTimer);sync()};
film.onplay=()=>{cancelAnimationFrame(focusTimer);function update(){sync();if(!film.paused)focusTimer=requestAnimationFrame(update)}update()};
window.addEventListener("hashchange",route);
route();
