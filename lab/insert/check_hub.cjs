// Headless, offline test of generated files only, using a fresh temporary profile.
const {chromium}=require("playwright");
const {pathToFileURL,fileURLToPath}=require("node:url");
const path=require("node:path"),fs=require("node:fs"),assert=require("node:assert/strict");
(async()=>{
 const executablePath=process.env.BURGER_CHROME||"C:/Program Files/Google/Chrome/Application/chrome.exe";
 const browser=await chromium.launch({headless:true,...(fs.existsSync(executablePath)?{executablePath}:{})});
 try{
  const page=await browser.newPage({viewport:{width:1366,height:960},offline:true});
  page.setDefaultTimeout(9000);
  const issues=[];
  page.on("pageerror",e=>issues.push(String(e)));
  page.on("requestfailed",r=>{if(!String(r.failure()?.errorText).includes("ERR_ABORTED"))issues.push(r.url())});
  const portable=process.argv.includes("--archive");
  const main=portable?JSON.parse(fs.readFileSync("tmp/insert/portable.json","utf8")).test:path.resolve(__dirname,"../../output/scale/index.zh.html");
  await page.goto(pathToFileURL(main).href);
  await page.waitForFunction(()=>document.querySelector('video').readyState>=1);
  assert.equal(await page.locator("#list button").count(),5);
  if(!portable)await page.screenshot({path:"tmp/insert/review/hub.png",fullPage:true});
  const times=[];
  for(let i=0;i<5;i++){
    await page.locator("#list button").nth(i).click();
    await page.waitForFunction(()=>document.querySelector('video').readyState>=1);
    const info=await page.locator("video").evaluate(v=>[v.videoWidth,v.videoHeight,v.duration,v.poster,v.currentSrc]);
    assert.equal(info[0]/info[1],16/9);
    assert(fs.existsSync(fileURLToPath(info[3]))&&fs.existsSync(fileURLToPath(info[4])));
    const button=page.locator("#chapters button").nth(1);
    const s=parseFloat((await button.innerText()).match(/([\d.]+)s/)[1]);
    await button.click();
    await page.waitForFunction(t=>{const v=document.querySelector("video");return Math.abs(v.currentTime-t)<1.2 && v.readyState>=2 && !v.paused},s);
    await page.locator("video").evaluate(v=>v.pause());
    times.push(info[2]);
  }
  for(let i=0;i<12;i++){
    await page.selectOption("#episode",String(i));
    if([6,8,11].includes(i))assert(await page.locator("#trace").isHidden());
    else{assert(await page.locator("#trace").isVisible());assert.equal(await page.locator("#legend .row").count(),4)}
  }
  await page.selectOption("#episode","9");
  await page.locator("#position").focus();
  await page.keyboard.press("Home");
  assert((await page.locator("#now").innerText()).includes("0.00"));
  await page.keyboard.press("End");
  assert((await page.locator("#legend").innerText()).includes("未双触"));
  await page.setViewportSize({width:390,height:844});
  await page.locator("#list button").first().click();
  await page.waitForFunction(()=>document.querySelector('video').readyState>=1);
  if(!portable)await page.screenshot({path:"tmp/insert/review/phone.png",fullPage:true});
  for(const width of [360,390,640,800,1024,1280,1440]){
    await page.setViewportSize({width,height:895});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1),"overflow "+width);
  }
  const files=await page.locator("a").evaluateAll(links=>links.filter(a=>a.protocol==="file:"&&!a.hash).map(a=>a.href));
  const missing=files.filter(x=>!fs.existsSync(fileURLToPath(x)));
  if(portable){
    for(const child of ["inspect.html","sketch/explore.html"]){
      await page.goto(pathToFileURL(path.resolve(path.dirname(main),child)).href);
      await page.evaluate(()=>document.querySelectorAll("img").forEach(im=>im.loading="eager"));
      await page.waitForFunction(()=>Array.from(document.images).every(im=>im.naturalWidth>0));
      const links=await page.locator("a").evaluateAll(a=>a.filter(x=>x.protocol==="file:"&&!x.hash).map(x=>x.href));
      missing.push(...links.filter(x=>!fs.existsSync(fileURLToPath(x))));
      if(child==="inspect.html"){assert.equal(await page.locator("#grid figure").count(),32);await page.locator("#row button").last().click()}
      else assert(await page.locator("canvas").count()>0);
    }
  }
  console.log(JSON.stringify({times,files:files.length,issues,missing}));
  assert.deepEqual(issues,[]);
  assert.deepEqual(missing,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
