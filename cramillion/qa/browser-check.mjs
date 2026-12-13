// Run with PLAYWRIGHT_MODULE (file URL) and CHROMIUM_PATH set to installed tools.
import assert from 'node:assert/strict';
async function fill(p,label,value){const input=p.getByRole('textbox',{name:label,exact:true});if(!await input.isVisible())await p.getByRole('button',{name:'Use device keyboard',exact:true}).click();await input.fill(value);}
async function surface(p){await p.getByRole('button',{name:'Open menu',exact:true}).click();await p.getByRole('button',{name:'Return to surface',exact:true}).click();}
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true});
try {
 const context=await browser.newContext({viewport:{width:1440,height:1000}}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.clock.install();
 await page.goto('http://127.0.0.1:4190/cramillion/');
 await page.getByRole('heading',{name:'Cramillion',exact:true}).waitFor();
 await page.screenshot({path:'cramillion/qa/home.png',fullPage:true});
 for(const course of ['Calculus BC 10 units','Chemistry 9 units','US History 9 units']){
  await page.getByRole('button',{name:course,exact:false}).click();
  await page.getByRole('button',{name:'Study',exact:true}).click();
  await page.getByRole('button',{name:'Flashcards',exact:true}).click();
  await page.getByRole('button',{name:'Reveal answer',exact:true}).click();
  await page.getByRole('button',{name:'I know this',exact:true}).click();
  await page.getByRole('button',{name:'Free response',exact:true}).click();
  await page.getByRole('button',{name:'Open rubric & worked answer',exact:true}).click();
  await page.getByRole('button',{name:'← Back',exact:true}).click();
  await page.getByRole('button',{name:'Dive',exact:true}).click();
  await page.getByRole('button',{name:'Standard dive',exact:false}).click();
  const choices=page.locator('.choices button');
  if(await choices.count()){await choices.first().click();await page.getByRole('button',{name:'Check answer',exact:true}).click();}
  else{await fill(page,'Your answer','1');await page.getByRole('button',{name:'Check answer',exact:true}).click();}
  await page.getByRole('button',{name:'Continue descent',exact:true}).click();
  await page.getByRole('button',{name:'Surface & review',exact:true}).click();
  await page.getByRole('heading',{name:'Your dive log'}).waitFor();
  await surface(page);
 }
 await page.getByRole('button',{name:'Calculus BC 10 units',exact:false}).click();await page.getByRole('button',{name:'Dive modes',exact:true}).click();
 for(const mode of ['Survival','Timed challenge','Endless dive','Daily dive']){
  await page.getByRole('button',{name:mode,exact:false}).click();
  if(mode==='Timed challenge'){await page.clock.fastForward(181000);await page.clock.resume();await page.getByRole('heading',{name:'Your dive log'}).waitFor();}
  else{if(await page.locator('.choices button').count()){await page.locator('.choices button').first().click();await page.getByRole('button',{name:'Check answer',exact:true}).click();}else{await fill(page,'Your answer','1');await page.getByRole('button',{name:'Check answer',exact:true}).click();}await page.getByRole('button',{name:'Surface & review',exact:true}).click();}
  await page.getByRole('button',{name:'Choose mode',exact:true}).click();
 }
 await page.getByRole('button',{name:'Live dive race',exact:false}).click();await page.getByRole('heading',{name:'Race the same questions',exact:true}).waitFor();
 await page.setViewportSize({width:320,height:800});
 const nickname=page.getByRole('textbox',{name:'Nickname',exact:true});assert.ok((await nickname.boundingBox()).width>=200);assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);await page.screenshot({path:'cramillion/qa/race-mobile.png',fullPage:true});
 await page.setViewportSize({width:1440,height:1000});await surface(page);
 await page.getByRole('button',{name:'Open settings',exact:true}).click();await page.getByLabel('Reduce motion').check();await page.getByRole('button',{name:'Back to the ocean',exact:true}).click();
 await page.setViewportSize({width:320,height:800});await page.screenshot({path:'cramillion/qa/mobile.png',fullPage:true});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
 await page.getByRole('button',{name:'Chemistry 9 units',exact:false}).click();await page.getByRole('button',{name:'Dive modes',exact:true}).click();await page.getByRole('button',{name:'Standard dive',exact:false}).click();await page.screenshot({path:'cramillion/qa/dive.png',fullPage:true});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
 // An activated, scoped worker must retain solo modules after a network loss.
 await page.evaluate(async()=>{await navigator.serviceWorker.ready;});await page.reload();await context.setOffline(true);await page.reload();await page.getByRole('heading',{name:'Cramillion',exact:true}).waitFor();
 assert.deepEqual(errors,[]);console.log('PASS: courses, guides, flashcards, free response, solo modes, settings, mobile width, offline cache; no page errors.');
} finally {await browser.close();}
