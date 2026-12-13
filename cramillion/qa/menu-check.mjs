import assert from 'node:assert/strict';
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined});
try{
 const context=await browser.newContext({viewport:{width:1280,height:950},serviceWorkers:'block'}),page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 const menu=page.getByRole('dialog',{name:'Menu',exact:true});
 const open=()=>page.getByRole('button',{name:'Open menu',exact:true}).click();
 await page.goto('http://127.0.0.1:4190/cramillion/');
 await open();assert.equal(await menu.locator('.activity-nav button').count(),3);await menu.getByRole('combobox',{name:'Course',exact:true}).selectOption('chem');
 await page.keyboard.press('Escape');assert.equal(await menu.isVisible(),false);assert.equal(await page.getByRole('button',{name:'Calculus BC 10 units',exact:true}).getAttribute('aria-pressed'),'true');
 assert.equal(await page.evaluate(()=>document.activeElement.getAttribute('aria-label')),'Open menu');
 // Choosing a course and unit is committed only by an activity route.
 await open();await menu.getByRole('combobox',{name:'Course',exact:true}).selectOption('chem');await menu.locator('.menu-unit-picker summary').click();await menu.getByLabel('Select all units',{exact:true}).uncheck();
 assert.equal(await menu.getByRole('button',{name:'Dive',exact:true}).isEnabled(),false);await menu.getByLabel('Unit 3: Properties of substances and mixtures',{exact:true}).check();
 await menu.getByRole('button',{name:'Dive',exact:true}).click();await page.getByRole('heading',{name:'Dive',exact:true}).waitFor();assert.equal(await page.locator('.page-context').innerText(),'Chemistry');assert.match(await page.locator('.context-button').innerText(),/Unit 3/);
 await page.screenshot({path:'cramillion/qa/intentional-dive.png',fullPage:true});
 await page.getByRole('button',{name:'Standard dive',exact:false}).click();const prompt=await page.locator('.question').textContent();
 await page.getByRole('button',{name:'Use device keyboard',exact:true}).click();await page.getByRole('textbox',{name:'Your answer',exact:true}).fill('123');
 // Utilities and dismissed draft selections preserve the exact active question/input.
 await open();await menu.getByRole('button',{name:'Resume dive',exact:true}).waitFor();await menu.getByRole('combobox',{name:'Course',exact:true}).selectOption('calc');await menu.getByRole('button',{name:'Krill collection',exact:true}).click();
 await page.getByRole('dialog',{name:'Krill collection',exact:true}).waitFor();assert.equal(await page.getByLabel('Arcade sounds',{exact:true}).isVisible(),false);await page.getByRole('button',{name:'Back to the ocean',exact:true}).click();assert.equal(await page.locator('.question').textContent(),prompt);assert.equal(await page.getByRole('textbox',{name:'Your answer',exact:true}).inputValue(),'123');
 await open();assert.equal(await menu.getByRole('combobox',{name:'Course',exact:true}).inputValue(),'chem');await page.screenshot({path:'cramillion/qa/menu-active.png'});await menu.getByRole('button',{name:'Resume dive',exact:true}).click();assert.equal(await page.getByRole('textbox',{name:'Your answer',exact:true}).inputValue(),'123');
 await open();await menu.getByRole('button',{name:'Coverage log',exact:true}).click();await page.getByRole('dialog',{name:'Content review',exact:true}).waitFor();await page.getByRole('button',{name:'Back to the ocean',exact:true}).click();assert.equal(await page.locator('.question').textContent(),prompt);
 await open();await menu.getByRole('button',{name:'Return to surface',exact:true}).click();
 await page.getByRole('button',{name:'Calculus BC 10 units',exact:true}).click();await page.getByRole('heading',{name:'AP CALCULUS BC REVIEW',exact:true}).waitFor();assert.equal(await page.getByRole('heading',{name:'Cramillion',exact:true}).count(),1);
 await page.getByRole('button',{name:'Chemistry 9 units',exact:true}).click();await page.getByRole('button',{name:'Unit 3 · Change units',exact:true}).waitFor();await page.reload();await page.getByRole('heading',{name:'AP CHEMISTRY REVIEW',exact:true}).waitFor();await page.getByRole('button',{name:'Unit 3 · Change units',exact:true}).waitFor();
 // A configuration screen also keeps uncommitted changes local.
 await page.getByRole('button',{name:'Unit 3 · Change units',exact:true}).click();await page.getByLabel('Unit 3: Properties of substances and mixtures',{exact:true}).uncheck();
 await page.getByRole('button',{name:'← Back',exact:true}).click();await page.getByRole('button',{name:'Unit 3 · Change units',exact:true}).waitFor();
 await open();await page.screenshot({path:'cramillion/qa/menu-rebuilt.png'});await page.setViewportSize({width:320,height:800});await page.screenshot({path:'cramillion/qa/menu-mobile.png'});
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);const bounds=await menu.boundingBox();assert.ok(bounds.x>=0&&bounds.width<=320&&bounds.height<=800);
 await menu.locator('.menu-unit-picker summary').click();await menu.getByLabel('Unit 1: Atomic structure and properties',{exact:true}).check();await menu.getByRole('button',{name:'Study',exact:true}).click();await page.getByRole('heading',{name:'Study',exact:true}).waitFor();assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
 await page.getByRole('button',{name:'← Back',exact:true}).click();await page.getByRole('button',{name:'Practice',exact:true}).click();await page.getByText('Questions are drawn from your selected units.',{exact:false}).waitFor();
 assert.deepEqual(errors,[]);console.log('PASS: grouped menu, transactional course/unit selection, active-dive resume, utility safety, remembered course focus, keyboard dismissal, all activity routes, and 320px layout.');
}finally{await browser.close();}
