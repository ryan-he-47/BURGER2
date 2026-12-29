/* Offline Chrome check of the packaged viewer, navigation, interruption and film controls. */
const {chromium}=require(process.env.PLAYWRIGHT_HOME||"playwright");
const {pathToFileURL}=require("node:url");
const assert=require("node:assert/strict"),path=require("node:path"),fs=require("node:fs");
const root=path.resolve(process.env.RUA_RELEASE||"output/rua_xyz");
const trial=process.argv.includes("--partial");
const cache=path.resolve("tmp/rua_xyz");
(async()=>{
 const browser=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--disable-background-networking","--disable-extensions","--disable-gpu"]});
 try{
 const page=await browser.newPage({viewport:{width:1380,height:975},offline:true});
 page.setDefaultTimeout(15000);
 const errors=[];
 page.on("pageerror",e=>errors.push(e.message));
 page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
 page.on("request",req=>{if(!req.url().startsWith("file:")) errors.push(req.url())});
 await page.goto(pathToFileURL(path.join(root,"index.html")).href);
 const total=await page.locator("#tabs button").count();
 if(!trial)assert.equal(total,8);
 assert(total);
 const checks=[];
 for(const [w,h] of [[1380,975],[390,844]]){
  await page.setViewportSize({width:w,height:h});
  for(let j=0;j<total;j++){
   await page.locator("#tabs button").nth(j).click();
   await page.waitForFunction(k=>document.querySelectorAll("#tabs button")[k].getAttribute("aria-pressed")==="true",j);
   await page.waitForFunction(()=>document.querySelector("video").readyState>0&&[...document.images].every(a=>a.naturalWidth));
   const info=await page.evaluate(k=>{
     const v=document.querySelector("video"),r=window.xyzRuns[k],steps=document.querySelector("#call");
     return {id:r.id,seconds:v.duration,videoWidth:v.videoWidth,overflow:document.documentElement.scrollWidth-innerWidth,
        calls:steps.length,trips:document.querySelectorAll("#events button").length,expected:r.trips.length,duration:r.row.duration_s,
        hrefs:[...document.querySelectorAll("a")].map(n=>n.getAttribute("href"))}
   },j);
   assert.equal(info.videoWidth,1600);assert.equal(info.overflow,0);assert.equal(info.trips,info.expected);
   assert(Math.abs(info.seconds-info.duration/5)<.041);
   if(!trial)for(const a of info.hrefs)if(!a.startsWith("#"))assert(fs.existsSync(a.startsWith("file:")?new URL(a):path.join(root,a)),a);
   delete info.hrefs;
   const motion=await page.evaluate(k=>Object.keys(window.xyzRuns[k].motion).map(Number),j);
   if(motion.length){
     await page.locator("#call").selectOption({index:motion[Math.min(motion.length-1,2)]-1});
     assert(await page.locator("#path").isVisible());
     const paths=[];
     for(const view of [1,2,3,0]){
       await page.locator("#angles button").nth(view).click();
       assert.equal(await page.locator("#angles button").nth(view).getAttribute("aria-pressed"),"true");
       paths.push(await page.locator("#path").evaluate(c=>c.toDataURL().length));
     }
     assert(new Set(paths).size>1);
     const box=await page.locator("#path").boundingBox();
     await page.mouse.move(box.x+110,box.y+110);
     await page.mouse.down();await page.mouse.move(box.x+150,box.y+150,{steps:5});await page.mouse.up();
     assert.equal(await page.locator('#angles button[aria-pressed="true"]').count(),0);
     await page.locator("#angles button").first().click();
     if(j===0)await page.locator("#pathCard").screenshot({path:path.join(cache,"xyz_"+w+".png")});
   }
   if(j===0){
     await page.evaluate(()=>scrollTo(0,0));
     await page.screenshot({path:path.join(cache,"top_"+w+".png")});
     await page.locator("#result").evaluate(a=>a.scrollIntoView({block:"center"}));
     await page.screenshot({path:path.join(cache,"log_"+w+".png")});
   }
   for(let t=0;t<info.trips;t++){
     await page.locator("#events button").nth(t).click();
     const record=await page.evaluate(([j,t])=>{
       const e=window.xyzRuns[j].trips[t];
       return {idx:document.querySelector("#call").selectedIndex+1,trip:e.call,next:e.next_move_call,
        summary:document.querySelector("#summary").textContent,buttons:document.querySelectorAll("#after button").length}
     },[j,t]);
     assert.equal(record.idx,record.trip);assert(record.summary.includes("Trip at"));
     if(record.next){
       assert(record.buttons);
       await page.locator("#after button").first().click();
       assert.equal(await page.locator("#call").evaluate(s=>s.selectedIndex+1),record.next);
     }
   }
   const count=await page.evaluate(j=>{
     const r=window.xyzRuns[j],s=document.querySelector("#call");
     let k=0;
     for(const [i,c] of r.calls.entries()){
       s.selectedIndex=i;s.dispatchEvent(new Event("change"));
       const a=JSON.parse(document.querySelector("#json").textContent);
       if(a.tool!==c.name||a.observations.call!==c.call||document.querySelectorAll("#images img").length!==c.images.length)throw Error("Log mismatch");
       if(document.querySelector("#pathCard").hidden===Boolean(r.motion[c.call]))throw Error("Path visibility mismatch");
       if(document.documentElement.scrollWidth>innerWidth)throw Error("Responsive overflow");
       k++;
     }return k;
   },j);
   assert.equal(count,info.calls);
   await page.locator("#call").selectOption({index:1});
   await page.locator("#prev").click();assert(await page.locator("#prev").isDisabled());
   await page.locator("#next").click();
   if(!await page.locator("#jump").isDisabled()){
     await page.locator("#jump").click();
     await page.waitForFunction(()=>document.querySelector("video").currentTime>0);
     await page.evaluate(()=>document.querySelector("video").pause());
   }
   checks.push({width:w,...info});
  }
 }
 assert.deepEqual(errors,[]);
 await page.goto(pathToFileURL(path.join(root,"index.html")).href+"#eight/14");
 await page.waitForFunction(()=>document.querySelector("#call").selectedIndex===13);
 assert.equal(await page.locator("#permalink").getAttribute("href"),"#eight/14");
 assert.deepEqual(errors,[]);
 fs.writeFileSync(path.join(cache,trial?"partial_check.json":"web-check.json"),JSON.stringify({offline:true,checks,errors},null,2));
 console.log("Passed",checks.length,"offline case and viewport checks.");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
