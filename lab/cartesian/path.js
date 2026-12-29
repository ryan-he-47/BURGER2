/* Review only. Orthographic projection of absolute world commands and measured nib centres. */
const renderMotion=(()=>{
 const byId=id=>document.getElementById(id),card=byId("pathCard"),board=byId("path");
 const keys=[...document.querySelectorAll("#angles button")],ctx=board.getContext("2d");
 const views=[[.62,.48],[0,Math.PI/2],[Math.PI/2,0],[0,0]];
 const blue="#174e79",wet="#008269",alarm="#b42d4b",gold="#b65308",grey="#6e7790";
 let az=views[0][0],el=views[0][1],record,call,grab=null,selected=0;
 function repaint(){
   if(!record||card.hidden)return;
   keys.forEach((b,j)=>b.setAttribute("aria-pressed",String(j===selected)));
   const w=board.clientWidth,h=board.clientHeight;
   if(!w||!h)return;
   board.width=w*2;board.height=h*2;ctx.scale(2,2);
   ctx.fillStyle="#f5f9fa";ctx.fillRect(0,0,w,h);
   ctx.font="12px Segoe UI, Arial";ctx.lineJoin="round";ctx.lineCap="round";
   function project(p){
     return [p[0]*Math.cos(az)+p[1]*Math.sin(az),
       (p[0]*Math.sin(az)-p[1]*Math.cos(az))*Math.sin(el)-p[2]*Math.cos(el)];
   }
   const a=call.arguments.points.map(p=>p.slice(0,3)),path=[record.start,...a],trip=call.obs.interrupted;
   const measured=record.tip_mm,pts=[...path,...measured].map(project);
   const x=pts.map(u=>u[0]),y=pts.map(u=>u[1]);
   const mx=Math.max(...x),lx=Math.min(...x),my=Math.max(...y),ly=Math.min(...y);
   const scale=Math.min((w-66)/Math.max(6,mx-lx),(h-76)/Math.max(6,my-ly));
   const xy=p=>{const [u,v]=project(p);return [w/2+(u-(mx+lx)/2)*scale,h/2-4+(v-(my+ly)/2)*scale]};
   const line=(u,v,c,size=2,dash=[])=>{ctx.strokeStyle=c;ctx.lineWidth=size;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(...u);ctx.lineTo(...v);ctx.stroke();ctx.setLineDash([])};
   const dot=(p,color,r=2)=>{ctx.fillStyle=color;ctx.beginPath();ctx.arc(...p,r,0,2*Math.PI);ctx.fill()};
   const mm=[.1,.2,.5,1,2,5,10,20,50,100,200].filter(i=>i*scale<=Math.min(w/5,68)).pop()||.1;
   ctx.strokeStyle="#dee9eb";
   const step=mm*scale;
   for(let i=w/2%step;i<w;i+=step)line([i,0],[i,h],"#e2ebed",.8);
   for(let j=h/2%step;j<h;j+=step)line([0,j],[w,j],"#e2ebed",.8);
   ctx.textAlign="right";ctx.fillStyle="#314757";
   ctx.fillText(mm+" mm",w-14,h-16);
   line([w-14-step,h-9],[w-14,h-9],"#314757",2.5);
   for(let j=1;j<path.length;j++){
     let a=xy(path[j-1]),b=xy(path[j]);
     if(trip&&j===trip.waypoint){
       const split=xy(trip.interrupted_goal);line(a,split,grey,2.5,[6,5]);a=split;
     }
     const c=trip&&j>=trip.waypoint?alarm:grey;
     line(a,b,c,2.5,[6,5]);dot(b,c,3.1)
   }
   for(let i=1;i<measured.length;i++){
     const hot=record.wet[i-1],lift=trip&&record.sample_step[i-1]>=trip.step;
     const a=xy(measured[i-1]),b=xy(measured[i]);
     if(lift)line(a,b,gold,hot?6:3);
     if(!lift||hot)line(a,b,hot?wet:blue,hot?3.4:2.1);
     if(hot)dot(a,wet,1.6);
   }
   dot(xy(measured[0]),blue,4);
   dot(xy(measured.at(-1)),"#fff",5);
   dot(xy(measured.at(-1)),trip?gold:blue,3);
   if(trip){
     const p=xy(trip.tip_at_trip);dot(p,alarm,7);dot(p,"#fff",3)
   }
   const origin=[44,h-43];
   ctx.textAlign="center";ctx.textBaseline="middle";
   for(const [i,name] of ["X","Y","Z"].entries()){
     const a=project([+(i===0),+(i===1),+(i===2)]);
     if(Math.hypot(...a)<.1)continue;
     const c=["#8b3550","#166d53","#325e9a"][i],pt=k=>origin.map((n,j)=>n+k*a[j]);
     line(origin,pt(25),c,1.6);dot(pt(25),c);ctx.fillStyle=c;ctx.fillText(name,...pt(35))
   }
 }
 keys.forEach((k,j)=>k.onclick=()=>{selected=j;[az,el]=views[j];repaint()});
 board.onpointerdown=e=>{board.setPointerCapture(e.pointerId);grab=[e.clientX,e.clientY,az,el]};
 board.onpointermove=e=>{
   if(!grab)return;
   selected=-1;az=grab[2]-(e.clientX-grab[0])*.009;el=Math.max(-Math.PI/2,Math.min(Math.PI/2,grab[3]+(e.clientY-grab[1])*.009));repaint()
 };
 board.onlostpointercapture=()=>grab=null;
 window.addEventListener("resize",repaint);
 return function(r,c){
   record=r.motion[String(c.call)];call=c;
   card.hidden=!record;
   if(!record)return;
   const a=c.arguments,n=a.points.length,trip=c.obs.interrupted;
   const z=a.points.map(p=>p[2]),t=a.points.filter(p=>p.length===5).length;
   byId("waypoints").textContent=n+" target"+(n>1?"s":"")+" · "+a.speed_mm_s+" mm/s · Target Z "+Math.min(...z).toFixed(2)+" to "+Math.max(...z).toFixed(2)+" mm · "+t+" with tilt specified"+(trip?" · Trip on the way to target "+trip.waypoint:"");
   for(const item of document.querySelectorAll(".stopkey"))item.hidden=!trip;
   repaint()
 }
})();
