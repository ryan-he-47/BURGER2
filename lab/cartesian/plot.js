"use strict";
const $=id=>document.getElementById(id),runs=window.xyzRuns;
const short={eight:"Infinity",peaks:"Panorama",train_right:"Train →",train_left:"← Train",fish_right:"Fish →",fish_left:"← Fish",cue_01:"Signal A",cue_02:"Signal B"};
const fmt=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):"—";
const el=(t,v)=>{const a=document.createElement(t);if(v!==undefined)a.textContent=v;return a};
let r,index,source;
function plot(){
 if(!source)return;
 const a=source.begin_step,b=source.end_step,n=b-a,dur=n*.002;
 const box=$("force"),w=box.clientWidth,h=box.clientHeight,ctx=box.getContext("2d");
 box.width=w*2;box.height=h*2;ctx.scale(2,2);ctx.fillStyle="#fff";ctx.fillRect(0,0,w,h);
 ctx.font=(w<500?11:13)+"px Segoe UI, sans-serif";ctx.textBaseline="middle";
 if(!n){ctx.textAlign="center";ctx.fillStyle="#3a5361";ctx.fillText("No robot time elapsed.",w/2,h/2);return}
 const up=Math.max(2,Math.ceil(source.obs.peak_N*2)/2),x=i=>39+(w-62)*i/n,y=N=>h-28-N*(h-46)/up;
 const line=(x0,y0,x1,y1,c,l=1)=>{ctx.strokeStyle=c;ctx.lineWidth=l;ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.stroke()};
 ctx.textAlign="right";
 for(let f of [0,.4,.8,1.2,1.6,up]){
   line(x(0),y(f),x(n),y(f),"#e1eae9");
   ctx.fillStyle=f===1.6?"#ae3048":"#456270";ctx.fillText(fmt(f,1),33,y(f));
 }
 ctx.textAlign="center";
 let ticks=w<550?4:8;
 for(let j=0;j<=ticks;j++){
   const px=x(j*n/ticks);line(px,y(up),px,y(0),"#e1eae9");
   ctx.fillStyle="#455d67";ctx.fillText(fmt(dur*j/ticks,dur>10?1:2),px,h-11);
 }
 ctx.setLineDash([6,4]);line(x(0),y(1.6),x(n),y(1.6),"#ac324a",1.8);ctx.setLineDash([]);
 ctx.strokeStyle="#173d5d";ctx.lineWidth=1.55;ctx.beginPath();
 for(let i=0;i<n;i++){
   const z=y(r.force_mN[a+i]/1000);
   if(!i)ctx.moveTo(x(i),z);else ctx.lineTo(x(i),z)
 }
 ctx.stroke();
 const f=source.obs.F5;
 f.N.forEach(([mean,peak],k)=>{
    const i=(k+f.offset)*100;
    for(const [v,col] of [[peak,"#c2601d"],[mean,"#038276"]]){
      const pos=(i+Math.min(i+100,n))/2;
      ctx.beginPath();ctx.fillStyle=col;ctx.arc(x(pos),y(v),w<540?2:3,0,Math.PI*2);ctx.fill();
    }
 });
 const trip=source.obs.interrupted;
 if(trip)line(x(trip.step-a),y(up),x(trip.step-a),y(0),"#ac324a",2);
}
function pick(i){
 index=i;const c=r.calls[i];$("call").selectedIndex=i;
 $("permalink").href="#"+r.id+"/"+c.call;
 $("prev").disabled=i<=0;$("next").disabled=i>=r.calls.length-1;
 source=c.name==="force_log"&&c.obs.source_call?r.calls[c.obs.source_call-1]:c;
 const u=source.obs,trip=u.interrupted;
 $("jump").disabled=source.begin_step===source.end_step;
 $("result").textContent="Call "+c.call+" · "+c.name+"   /   "+fmt(c.begin_step*.002,3)+"–"+fmt(c.end_step*.002,3)+" s   /   "+
      (c.error?"Rejected · "+c.error:(trip?"Interrupted · ":"")+"Peak "+fmt(u.peak_N,3)+" N   /   "+u.ink_ms+" ms of ink");
 $("images").replaceChildren();
 c.images.forEach((path,j)=>{
   const fig=el("figure"),link=el("a"),view=el("img"),name=["Scene","Pen wrist","Holder wrist"][j];
   link.href="evidence/"+r.id+"/"+path;link.target="_blank";link.rel="noopener";
   view.src=link.href;view.alt=name+" after call "+c.call;link.append(view);fig.append(link,el("figcaption",name));$("images").append(fig)
 });
 $("json").textContent=JSON.stringify({tool:c.name,arguments:c.arguments,error:c.error,observations:c.obs},null,2);
 $("times").textContent=(source===c?"":"Recalled from call "+source.call+". ")+"Seconds from start of action. The agent received "+u.F5.bins+" bins, with leading and trailing zero bins compressed. Only the audit uses the 500 Hz trace.";
 const rec=r.trips.find(v=>v.call===source.call);
 let desc=c.error?"The request left the simulation unchanged.":c.name==="turn"?"The gripper turned while the pen remained raised.":c.name==="finish"?"Check the return and release status in the table below.":(u.ink_ms?"Force was high enough to leave ink.":"No mark was recorded.");
 $("after").replaceChildren();
 if(rec){
    desc="Trip at "+fmt(rec.move_t_s,3)+" s on waypoint "+rec.waypoint+". The measured nib centre was ["+rec.tip_at_trip.map(v=>fmt(v,2)).join(", ")+"] mm. "+
         (rec.free?"The safety lift unloaded the pen. ":"The pen did not unload. ")+
         (rec.first_ink_gap_mm===null?"No later move deposited ink.":"Next ink in call "+rec.first_ink_later_move_call+", "+fmt(rec.first_ink_gap_mm,2)+" mm from the original contact in the bottle frame.")
    const k=rec.next_move_call,m=rec.first_ink_later_move_call;
    for(const [n,t] of [[k,k===m?"Next move and ink":"Next admitted move"],[m!==k?m:null,"Next ink"]]){
      if(n){const b=el("button",t+" · "+n+" →");b.onclick=()=>pick(n-1);$("after").append(b)}
    }
 }
 $("summary").textContent=desc;$("summary").className=trip?"alert":"";
 renderMotion(r,source);
 plot()
}
function choose(spec){
 const [id,number]=spec.split("/");
 r=runs.find(v=>v.id===id)||runs[0];
 let a=r.row;
 $("title").textContent=r.title;$("goal").textContent=a.instruction;
 $("statement").textContent=r.final;
 const prefix="evidence/"+r.id+"/";
 $("raw").href=prefix+"calls.json";$("trace").href=prefix+"sensors.npz";$("prompt").href=prefix+"prompt.txt";
 for(const key of ["xyz","chart"])$(key).src="assets/"+r.id+"-"+key+".png";
 const v=$("film");v.pause();v.poster="films/"+r.id+".jpg";v.src="films/"+r.id+".mp4";$("mp4").href=v.src;
 $("extent").textContent=a.width_mm===null?"No ink":fmt(a.width_mm,1)+" × "+fmt(a.height_mm,1)+" mm";
 Array.from($("tabs").children).forEach((b,j)=>b.setAttribute("aria-pressed",String(r===runs[j])));
 $("numbers").replaceChildren();
 for(const [key,val] of [["Robot time",fmt(a.duration_s,2)+" s"],["Ink contact",fmt(a.ink_time_s,2)+" s"],["Peak force",fmt(a.peak_force_N,3)+" N"],["Interruptions",a.trip_count],["Over 1.60 N",a.above_limit_ms+" ms"]]){
    const box=el("div");box.append(el("small",key),el("b",val));$("numbers").append(box)
 }
 $("reading").textContent=(window.inspection[r.id]||"")+(a.stop?" Stopped. "+a.stop:"");
 $("events").replaceChildren();$("call").replaceChildren();
 r.calls.forEach((c,j)=>{
   const hit=c.obs.interrupted&&c.name!=="force_log";
   const label=c.call+"  /  "+c.name+"  ·  "+fmt(c.end_step*.002,2)+" s"+(hit?"  ·  Trip":c.error?"  ·  Rejected":"");
   $("call").append(new Option(label,j));
   if(hit){const b=el("button","Trip · "+c.call);b.onclick=()=>pick(j);$("events").append(b)}
 });
 const start=r.trips.length?r.trips[0].call-1:r.calls.findIndex(c=>c.obs.ink_ms>0);
 const explicit=Number(number)-1;
 if(Number.isInteger(explicit)&&r.calls[explicit]){
   pick(explicit);
   requestAnimationFrame(()=>$("call").scrollIntoView({block:"start"}));
 }else pick(start<0?Math.max(0,r.calls.findIndex(c=>c.name==="move")):start);
 document.querySelectorAll("#table tr").forEach(tr=>tr.classList.toggle("selected",tr.dataset.id===r.id))
}
for(const v of runs){
 const b=el("button",short[v.id]);b.onclick=()=>location.hash=v.id;$("tabs").append(b);
 const t=el("tr"),c=el("td"),a=el("a",v.title);
 t.dataset.id=v.id;a.href="#"+v.id;a.onclick=()=>$("tabs").scrollIntoView({block:"start"});c.append(a);t.append(c);
 let z=v.row;
 for(const value of [z.moves,z.turns,fmt(z.ink_time_s)+" s",fmt(z.width_mm,1),fmt(z.height_mm,1),z.layout_pass?"Pass":"Miss",z.mesh_angle_p95_deg===null?"—":fmt(z.mesh_angle_p95_deg,1)+"°",fmt(z.peak_force_N,3),z.trip_count,z.nearby_contacts,z.release_ok?"Yes":"No"]){t.append(el("td",value))}
 $("table").append(t)
}
$("prev").onclick=()=>pick(index-1);$("next").onclick=()=>pick(index+1);
$("call").onchange=()=>pick($("call").selectedIndex);
$("jump").onclick=()=>{
 const v=$("film");
 v.currentTime=(source.obs.interrupted?Math.max(source.begin_step,source.obs.interrupted.step-1100):source.begin_step)*.002/5;
 v.scrollIntoView({block:"center"});v.play().catch(()=>{});
};
window.addEventListener("hashchange",()=>choose(location.hash.slice(1)));window.addEventListener("resize",plot);choose(location.hash.slice(1));
