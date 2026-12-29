"use strict";
window.plotTrial=(()=>{
  const get=id=>document.getElementById(id),bar=get("moment"),plot=get("chart");
  let trial,curves,chan,info,K,unit,guide,left,right,where;
  const navy="#103f5b",gold="#bc6313",rose="#b0374a",pale="#eff6f5",grey="#7e9397",forest="#007768";
  const channels={
    shift_mm:{unit:"mm",max:7.0,ticks:[0,1,2,3,4,5,6,7],
      keys:[["grip_mm","Nominal grip point",grey],["com_mm","Centre of mass",forest],["parked_shift_mm","Pen parked",gold],["shift_mm","Chart origin",navy]],
      caption:"All displacements are measured in the gripper frame from the same clamping instant. The shift limit applies to the bottle chart origin. The parked-pen trace tracks that same origin."},
    angle_deg:{unit:"°",max:8,ticks:[0,2,4,6,8],
      keys:[["parked_angle_deg","Pen parked",gold],["angle_deg","Drawing",navy]],
      caption:"Rotation relative to the gripper measures a change in the grasp. It excludes the holder’s intended rotation of the whole bottle."},
    tip_N:{unit:"N",max:2,ticks:[0,.4,.8,1.2,1.6,2],
      keys:[["tip_N","Pen normal force",navy]],
      caption:"The normal force target is 0.85 N. The scoring limit is 1.60 N. The parked pen never touches the bottle."}
  };
  const nt=(x,n=2)=>x.toFixed(n);
  const signal=v=>nt(v,chan==="tip_N"?3:2)+(unit==="°"?"":" ")+unit;
  function paint(){
    if(!trial)return;
    const w=plot.clientWidth,h=plot.clientHeight,px=Math.max(2,window.devicePixelRatio||1);
    if(w<60||h<40)return;
    plot.width=Math.round(w*px);plot.height=Math.round(h*px);
    const g=plot.getContext("2d");g.scale(px,px);
    const top=14,bottom=h-30;
    left=w<600?32:41;right=w-19;
    const seconds=trial.manual.row.duration_s;
    const x=s=>left+(right-left)*s/seconds, y=v=>bottom-(bottom-top)*v/info.max;
    g.fillStyle="white";g.fillRect(0,0,w,h);
    g.fillStyle=pale;g.fillRect(x(curves.write_s[0]),top,x(curves.write_s[1])-x(curves.write_s[0]),bottom-top);
    g.font=(w<600?"11":"13")+"px 'Segoe UI',sans-serif";g.textBaseline="middle";
    function line(x0,y0,x1,y1,stroke,width=1){
      g.beginPath();g.moveTo(x0,y0);g.lineTo(x1,y1);g.lineWidth=width;g.strokeStyle=stroke;g.stroke();
    }
    g.textAlign="right";
    info.ticks.forEach(v=>{
      line(left,y(v),right,y(v),"#d7e3e1");
      g.fillStyle=v===guide.threshold?rose:"#4a616d";g.fillText(String(v),left-6,y(v));
    });
    g.textAlign="center";
    const interval=seconds>100?(w<600?30:15):(w<600?20:10);
    for(let t=0;t<=seconds;t+=interval){
      line(x(t),top,x(t),bottom,"#d7e3e1");g.fillStyle="#4a616d";g.fillText(t+" s",x(t),bottom+16);
    }
    g.setLineDash([7,4]);line(left,y(guide.threshold),right,y(guide.threshold),rose,1.5);g.setLineDash([]);
    info.keys.forEach(([key,name,c])=>{
      const data=curves.values[key];
      g.strokeStyle=c;g.lineWidth=(key===chan?2:1.6);g.lineJoin="round";g.beginPath();
      data.forEach((value,k)=>{
        const t=curves.start_s+k*curves.stride_s,l=x(t),r=x(Math.min(curves.stop_s,t+curves.stride_s)),v=y(value);
        if(k===0)g.moveTo(l,v);else g.lineTo(l,v);
        g.lineTo(r,v);
      });
      g.stroke()
    });
    if(guide.first_s!==null){
      const t=guide.first_s;
      g.beginPath();g.arc(x(t),y(guide.threshold),4.5,0,Math.PI*2);
      g.fillStyle=rose;g.fill();g.strokeStyle="white";g.lineWidth=1.25;g.stroke()
    }
    const idx=Number(bar.value),t=curves.start_s+idx*curves.stride_s;
    where=t;
    line(x(t),top,x(t),bottom,"#273c46",1.25);
    for(const [key,name,c] of info.keys){
      g.fillStyle=c;g.beginPath();g.arc(x(t),y(curves.values[key][idx]),3.5,0,Math.PI*2);g.fill();
    }
    const readout=[nt(t,3)+"–"+nt(Math.min(t+curves.stride_s,curves.stop_s),3)+" s"];
    for (const [key,name,c] of info.keys.slice().reverse())readout.push(name+" "+signal(curves.values[key][idx]));
    get("traceReadout").textContent=readout.join("   ·   ");
    bar.setAttribute("aria-valuetext",readout.join(", "));
  }
  function select(key){
    chan=key;info=channels[key];guide=curves.stats[key];unit=info.unit;
    get("traceLabel").textContent=trial.title+"   /   "+unit;
    get("explain").textContent=info.caption+" Peak "+signal(guide.max_value)+" at "+nt(guide.peak_s,3)+" s. "+
       (guide.first_s===null?"No crossing of the limit.":"First violation at "+nt(guide.first_s,3)+" s. Total time above the limit "+(guide.above_ms<1000?guide.above_ms+" ms":nt(guide.above_ms/1000,3)+" s")+".");
    const legend=get("legend");legend.replaceChildren();
    for(const [name,colour] of [...info.keys.slice().reverse().map(([k,n,c])=>[n,c]),["Limit "+signal(guide.threshold),rose]]){
      const el=document.createElement("span");el.style.color=colour===grey?"#5c7174":colour;el.textContent="━  "+name;legend.append(el)
    }
    Array.from(get("channels").children).forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.channel===key)));
    bar.max=curves.values[key].length-1;
    bar.value=Math.floor(((guide.first_s??guide.peak_s)-curves.start_s)/curves.stride_s+1e-9);
    paint();
  }
  bar.oninput=paint;
  plot.onclick=e=>{
    const t=(e.clientX-plot.getBoundingClientRect().left-left)/(right-left)*trial.manual.row.duration_s;
    bar.value=Math.floor((t-curves.start_s)/curves.stride_s);
    paint();
  };
  get("viewMoment").onclick=()=>{
    const v=get("film");
    v.currentTime=Math.max(0,where-2.0)/5;
    v.scrollIntoView({block:"center"});v.play().catch(()=>{});
  };
  Array.from(get("channels").children).forEach(b=>b.onclick=()=>select(b.dataset.channel));
  window.addEventListener("resize",paint);
  return r=>{trial=r;curves=r.manual.curves;select("shift_mm")};
})();
