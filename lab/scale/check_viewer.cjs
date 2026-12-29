// Offline test of this project's generated static artifact. No user browser profile.
const { chromium }=require("playwright");
const { pathToFileURL }=require("node:url");
const path=require("node:path"), fs=require("node:fs"), assert=require("node:assert/strict");
(async()=>{
 const executablePath=process.env.BURGER_CHROME||"C:/Program Files/Google/Chrome/Application/chrome.exe";
 const browser=await chromium.launch({headless:true,...(fs.existsSync(executablePath)?{executablePath}:{})});
 try{
  const page=await browser.newPage({viewport:{width:1296,height:900},offline:true});
  const issues=[];
  page.on("pageerror",err=>issues.push(err.message));
  page.on("requestfailed",req=>issues.push(req.url()));
  await page.goto(pathToFileURL(path.resolve(__dirname,"../../output/scale/inspect.html")).href);
  assert.equal(await page.locator("#pairs figure").count(),4);
  assert.equal(await page.locator("#grid figure").count(),32);
  await page.waitForFunction(()=>Array.from(document.querySelectorAll("#pairs img")).every(x=>x.naturalWidth));
  await page.screenshot({path:"tmp/sc_desktop.png"});
  await page.locator("#row button").last().click();
  assert((await page.locator("#pairs").innerText()).includes("苹果"));
  await page.selectOption("#lang","en");
  assert((await page.locator("#pairs").innerText()).includes("apple"));
  await page.locator("#mode button").last().click();
  assert.equal(await page.locator("canvas").count(),36);
  await page.selectOption("#status","failed_physics");
  assert.equal(await page.locator("#grid figure").count(),2);
  await page.selectOption("#rig","same");
  assert.equal(await page.locator("#grid figure").count(),0);
  await page.selectOption("#status","");
  assert.equal(await page.locator("#grid figure").count(),12);
  await page.setViewportSize({width:390,height:844});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.screenshot({path:"tmp/sc_mobile.png"});
  assert.deepEqual(issues,[]);
  console.log("32 cards, paired scenes, language/rig/status filters and desktop/mobile checks passed");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
