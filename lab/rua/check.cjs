/* Offline integration test for the new viewer, using local Chrome and no web requests. */
const {chromium}=require(process.env.PLAYWRIGHT_HOME||"playwright")
const {pathToFileURL}=require("node:url")
const assert=require("node:assert/strict")
const path=require("node:path"),fs=require("node:fs")
const root=path.resolve(process.env.RUA_RELEASE||"output/rua_wrap")
const trial=process.argv.includes("--partial")
;(async()=>{
 const b=await chromium.launch({executablePath:"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--disable-background-networking","--disable-extensions","--disable-gpu"]})
 try{
 const page=await b.newPage({viewport:{width:1380,height:975},offline:true})
 page.setDefaultTimeout(14000)
 const problems=[]
 page.on("pageerror",e=>problems.push(e.message))
 page.on("requestfailed",req=>{if(!req.url().endsWith(".mp4")||!req.failure()?.errorText.includes("ABORTED"))problems.push(req.url().slice(-130))})
 await page.goto(pathToFileURL(path.join(root,"index.html")).href)
 await page.waitForFunction(()=>document.querySelector("video").readyState>0)
 const n=await page.locator("#cases button").count()
 if(!trial)assert.equal(n,8)
 const logs=[]
 for(const [w,h] of [[1380,975],[390,844]]){
  await page.setViewportSize({width:w,height:h})
  for(let i=0;i<n;i++){
    await page.locator("#cases button").nth(i).click()
    await page.waitForFunction(i=>document.querySelectorAll("#cases button")[i].getAttribute("aria-pressed")==="true",i)
    await page.waitForFunction(()=>document.querySelector("video").readyState>0&&Array.from(document.images).every(x=>x.naturalWidth))
    const result=await page.evaluate(()=>{
      const all=(s)=>Array.from(document.querySelectorAll(s))
      const film=document.querySelector("video")
      return {title:document.querySelector("#title").textContent,duration:film.duration,width:film.videoWidth,
       overflow:document.documentElement.scrollWidth-window.innerWidth,
       count:all("#steps button").length,links:all("a").map(x=>x.getAttribute("href"))}
    })
    assert.equal(result.width,1600)
    assert.equal(result.overflow,0)
    if(!trial){
      for(const v of result.links)if(!v.startsWith("#"))assert(fs.existsSync(v.startsWith("file:")?new URL(v):path.join(root,v)),v)
    }
    if(i===0||i===3)await page.screenshot({path:path.join("tmp/rua_wrap","browser_"+w+"_"+i+".png")})
    const layers=[]
    for(const kind of ["paths","roll","auto","ink"]){
      await page.locator('[data-layer="'+kind+'"]').click()
      layers.push(await page.locator("#paper").evaluate(el=>el.toDataURL().length))
    }
    assert(new Set(layers).size>=3)
    if(!trial){
      assert.equal(await page.locator("#solverTable tr").count(),3)
      assert.equal(await page.locator("#solverTable tr.original").count(),1)
    }
    const traces=[]
    for(const field of ["tip_N","angle_deg","shift_mm"]){
      await page.locator('[data-channel="'+field+'"]').click()
      traces.push(await page.locator("#traceReadout").textContent())
      assert((await page.locator("#explain").textContent()).includes("Peak"))
    }
    assert.equal(new Set(traces).size,3)
    if(i===4){
      await page.locator("#chart").click({position:{x:w===1380?390:120,y:80}})
      assert.notEqual(await page.locator("#traceReadout").textContent(),traces[2])
      await page.locator("#chart").evaluate(c=>c.closest("section").scrollIntoView({block:"center",behavior:"instant"}))
      await page.screenshot({path:path.join("tmp/rua_wrap","trace_"+w+".png")})
      await page.locator("#viewMoment").click()
      await page.waitForFunction(()=>document.querySelector("video").currentTime>1&&!document.querySelector("video").paused)
      await page.locator("video").evaluate(x=>x.pause())
    }
    const total=result.count
    for(const j of (w===1380?Array.from({length:total},(_,j)=>j):[0,1,total-1])){
      await page.locator("#steps button").nth(j).click()
      await page.waitForFunction(()=>Array.from(document.images).length===3&&Array.from(document.images).every(x=>x.complete&&x.naturalWidth===320))
    }
    if(i===0||i===n-1){
      await page.locator("#steps button").nth(2).click()
      await page.locator("#seek").click()
      await page.waitForFunction(()=>document.querySelector("video").currentTime>0.4&&!document.querySelector("video").paused)
      await page.locator("video").evaluate(x=>x.pause())
    }
    delete result.links;logs.push({viewport:w,chart_channels:traces.length,...result})
  }
  console.log(w,n,"films, contact layers, grip plots and camera records checked")
 }
 if(!trial){
  for(const file of [path.join(root,"read.html"),path.resolve("output/BURGER2-Astra-reading-copy.html")]){
   const compact=file.endsWith("reading-copy.html")
   await page.goto(pathToFileURL(file).href)
   await page.waitForFunction(()=>document.images.length===3&&Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0))
   assert.equal(await page.locator("table").count(),3)
   const refs=await page.locator("a").evaluateAll(links=>links.map(a=>a.href))
   for(const url of refs){
    if(url.startsWith("https://"))continue
    assert(!compact)
    assert(fs.existsSync(new URL(url)),url)
   }
   for(const width of [390,1380]){
    await page.setViewportSize({width,height:920})
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
    if(compact)await page.screenshot({path:path.join("tmp/rua_wrap","notes_"+width+".png")})
   }
   console.log(path.basename(file),"reader, figures and links checked")
  }
 }
 assert.deepEqual(problems,[])
 fs.writeFileSync(path.join("tmp/rua_wrap",trial?"web-preview.json":"web-check.json"),JSON.stringify(logs,null,2))
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
