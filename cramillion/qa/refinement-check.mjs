import assert from 'node:assert/strict';
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined});
try{
 const context=await browser.newContext({viewport:{width:1280,height:950},serviceWorkers:'block'}),page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:4190/cramillion/');
 await page.getByRole('button',{name:'Calculus BC 10 units',exact:true}).click();await page.getByRole('button',{name:/Change units/}).click();await page.getByRole('button',{name:'Clear selection',exact:true}).click();await page.getByLabel('Unit 1: Limits and continuity',{exact:true}).check();await page.getByRole('button',{name:'Practice',exact:true}).click();await page.getByRole('combobox',{name:'Practice topic',exact:true}).selectOption('1.6');await page.getByRole('button',{name:'Begin practice',exact:true}).click();
 assert.ok(await page.locator('.question munder').count());assert.ok(await page.locator('.question mfrac').count());
 const text=await page.locator('.question').textContent(),a=Number(text.match(/→\s*(\d+)/)?.[1]);assert.ok(a>0);
 const field=page.locator('.inline-math');await page.getByRole('button',{name:'Fraction',exact:true}).click();
 // Incomplete structures cannot be submitted and focus returns to the first slot.
 await page.getByRole('button',{name:'Check answer',exact:true}).click();await page.getByText('Fill the highlighted box before diving.',{exact:true}).waitFor();
 await field.pressSequentially(String(6*a));await page.getByRole('button',{name:'Next box',exact:true}).click();await field.pressSequentially('3');
 assert.equal(await page.locator('.mfrac').count(),1);assert.equal(await page.locator('input[aria-label="Your answer"]').inputValue(),`(${6*a})/(3)`);
 await page.getByRole('button',{name:'Check answer',exact:true}).click();await page.getByText('ONE IN A KRILLION',{exact:true}).waitFor();
 await page.getByRole('button',{name:'Show solution',exact:true}).click();assert.equal(await page.locator('.step-list>li').count(),1);
 while(await page.getByRole('button',{name:'Next step',exact:true}).count())await page.getByRole('button',{name:'Next step',exact:true}).click();
 await page.getByRole('button',{name:'Show answer',exact:true}).click();assert.equal((await page.locator('.solution-answer').textContent()).replace(/\s/g,''),`Answer${2*a}`);
 await page.screenshot({path:'cramillion/qa/worked-solution.png',fullPage:true});
 await page.getByRole('button',{name:'Continue descent',exact:true}).click();await page.locator('#descent').waitFor({state:'visible'});await page.locator('#descent').waitFor({state:'hidden'});
 // Fraction, power, and root templates support selectable slots and physical input.
 await page.getByRole('button',{name:'Exponent',exact:true}).click();await field.pressSequentially('2');await page.getByRole('button',{name:'Next box',exact:true}).click();await page.getByRole('button',{name:'Clear answer',exact:true}).click();await page.getByRole('button',{name:'Square root',exact:true}).click();await field.pressSequentially('9');assert.ok(await page.locator('.mroot').count());
 const checks=await page.evaluate(async()=>{
  const {templates,instantiate}=await import('/cramillion/content/templates.js');const {richText,solutionView}=await import('/cramillion/lib/presentation.js');let rendered=0;
  for(const t of templates){const q=instantiate(t,'format-check'),box=document.createElement('div');box.append(richText(q.prompt));if(box.querySelector('math'))rendered++;box.append(solutionView(q));if(box.textContent.includes('[object Object]'))throw Error(q.id);}
  const attack=document.createElement('div');attack.append(richText('<img src=x onerror=alert(1)>'));return{rendered,injected:attack.querySelectorAll('img,script').length};
 });assert.ok(checks.rendered>60);assert.equal(checks.injected,0);
 await page.setViewportSize({width:320,height:800});await page.screenshot({path:'cramillion/qa/structured-input-mobile.png',fullPage:true});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
 assert.deepEqual(errors,[]);console.log(`PASS: MathML limits/fractions, structured keyboard slots, equivalent-answer grading, progressive explanations, descent transition, ${checks.rendered} formatted families, injection-safe rendering, and 320px layout.`);
}finally{await browser.close();}
