/* Exercise the site as a collection of local files, including its media and controls. */
const {chromium}=require(process.env.PLAYWRIGHT_HOME||"playwright");
const {pathToFileURL,fileURLToPath}=require("node:url");
const assert=require("node:assert/strict"),path=require("node:path"),fs=require("node:fs");
const root=path.resolve(process.argv[2]||"output/rua_apple"),cache=path.resolve("tmp/rua_apple");
const rows=JSON.parse(fs.readFileSync(path.join(root,"scores.json"),"utf-8"));
const checks=[];
(async()=>{
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--disable-background-networking","--disable-extensions","--disable-gpu"]});
 try {
  const errors=[];
  for(const [width,height] of [[1380,975],[390,844]]){
   const p=await b.newPage({viewport:{width,height},offline:true});
   p.setDefaultTimeout(12000);p.on("pageerror",e=>errors.push(e.message));p.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
   await p.goto(pathToFileURL(path.join(root,"index.html")).href);
   assert.deepEqual(errors,[]);assert.equal(await p.locator("#fraction").innerText(),"2 / 3");
   assert.equal(await p.locator("#tabs > [aria-current=true]").getAttribute("data-id"),"worm");
   await p.waitForFunction(()=>[...document.images].every(x=>x.complete&&x.naturalWidth));
   await p.screenshot({path:path.join(cache,"screen-"+width+".png"),fullPage:width>500});
   for(const r of rows){
    const id=r.id, tab=p.locator('[data-id="'+id+'"]');await tab.click();
    await p.waitForFunction(k=>document.querySelector("#film").src.endsWith(k+".mp4")&&document.querySelector("#film").videoWidth===1600,id);
    await p.waitForFunction(k=>document.querySelector("#marks").src.endsWith(k+"-ink.png")&&[...document.images].every(x=>x.complete&&x.naturalWidth),id);
    const dims=await p.evaluate(()=>[document.documentElement.scrollWidth,document.documentElement.clientWidth]);
    assert.equal(dims[0],dims[1],id+":"+dims);
    assert.equal(await p.locator("#hand tr").count(),r.hand_commands);
    assert.equal(await p.locator("#call option").count(),r.tools);
    assert.equal(await p.locator("#call").inputValue(),String(r.confirmation_call||r.tools));
    await p.click("#topView");
    await p.waitForFunction(()=>{const im=document.querySelector("#marks");return im.src.endsWith("_top.png")&&im.complete&&im.naturalWidth===480});
    await p.click("#mapView");
    await p.waitForFunction(()=>{const im=document.querySelector("#marks");return im.src.endsWith("-ink.png")&&im.complete&&im.naturalWidth===540});
    await p.locator("#hand a").first().click();
    await p.waitForFunction(k=>location.hash==="#"+k+"/2"&&document.querySelector("#call").value==="2",id);
    const c=JSON.parse(await p.innerText("#json"));
    assert.equal(c.tool,"hand");assert.equal(c.arguments.gap,80);
    for(let j=0;j<4;j++){
     await p.locator('#cams button').nth(j).click();
     await p.waitForFunction(n=>{const v=document.querySelector("#sensor");return v.complete&&v.naturalWidth===n},j<2?480:320);
     assert((await p.getAttribute("#sensor","src")).endsWith(["_top.png","_front.png","_wrist.png","_support_wrist.png"][j]));
    }
    await p.click("#next");await p.waitForFunction(()=>document.querySelector("#call").value==="3");
    if(r.continuation)assert((await p.innerText("#json")).includes("Unexpected collision"));
    await p.click("#seek");await p.waitForFunction(()=>{let v=document.querySelector("video");return !v.paused&&v.currentTime>.1&&v.readyState>=2});
    await p.locator("#film").evaluate(v=>v.pause());
    await p.locator("#scrub").evaluate(el=>{el.value=Math.round(+el.max*.6);el.dispatchEvent(new Event("input"))});
    await p.waitForFunction(()=>{const v=document.querySelector("video");return !v.seeking&&v.currentTime>.4});
    const current=await p.locator("#scrub").evaluate(x=>x.value/x.max);assert(Math.abs(current-.6)<.02);
    await p.locator("#call").selectOption(String(r.tools));
    await p.waitForFunction(k=>document.querySelector("#next").disabled&&location.hash.endsWith("/"+k),r.tools);
    for(const loc of await p.locator("a").evaluateAll(xs=>xs.map(a=>a.href))){
       assert(loc.startsWith("file:")&&fs.existsSync(fileURLToPath(loc)),loc);
    }
    checks.push({id,width,video_decode:true,controls:true,cameras:4,calls:r.tools,no_page_overflow:true});
   }
   await p.close();
  }
  assert.deepEqual(errors,[]);
  fs.writeFileSync(path.join(cache,"web-check.json"),JSON.stringify({offline:true,checks,errors},null,2)+"\n");
  console.log(checks.length,"desktop and phone checks passed.");
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
