import assert from 'node:assert/strict';
async function fill(p,value){const input=p.getByRole('textbox',{name:'Race answer',exact:true});if(!await input.isVisible())await p.getByRole('button',{name:'Use device keyboard',exact:true}).click();await input.fill(value);}
import { templates, instantiate } from '../content/templates.js';
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const courseName={calc:'Calculus BC 10 units',chem:'Chemistry 9 units',apush:'US History 9 units'}[process.env.COURSE||'calc'];
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true});
try{
 const contexts=await Promise.all([0,1].map(()=>browser.newContext({serviceWorkers:'block'}))),pages=await Promise.all(contexts.map(c=>c.newPage()));
 const errors=[];
 for(const page of pages){
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/cramillion/config.js',route=>route.fulfill({contentType:'text/javascript',body:"export const config={multiplayerOrigin:'http://127.0.0.1:8787',preview:true};"}));
  await page.addInitScript(()=>{const Original=window.WebSocket;window.WebSocket=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{const data=JSON.parse(e.data);if(data.type==='state')window.raceState=data;});}};});
  await page.goto('http://127.0.0.1:4190/cramillion/');await page.getByRole('button',{name:courseName,exact:false}).click();await page.getByRole('button',{name:'Dive modes',exact:true}).click();await page.getByRole('button',{name:'Live dive race',exact:false}).click();
 }
 const [host,guest]=pages;
 await host.getByRole('textbox',{name:'Nickname',exact:true}).fill('<b>Captain</b>');await host.getByRole('button',{name:'Create room',exact:true}).click();await host.locator('.room-code').waitFor();
 const code=await host.locator('.room-code').innerText();assert.match(code,/^[A-HJ-NP-Z2-9]{6}$/);
 await guest.getByRole('textbox',{name:'Nickname',exact:true}).fill('Guest');await guest.getByRole('textbox',{name:'Room code',exact:true}).fill(code);await guest.getByRole('button',{name:'Join room',exact:true}).click();
 await host.getByRole('button',{name:'Start race',exact:true}).waitFor({state:'visible'});await host.getByRole('button',{name:'Start race',exact:true}).click();
 await Promise.all(pages.map(p=>p.locator('.question-panel').waitFor()));
 const states=await Promise.all(pages.map(p=>p.evaluate(()=>window.raceState)));assert.deepEqual(states[0].questions,states[1].questions);assert.ok(!('answer' in states[0].questions[0]));assert.ok(!('solutions' in states[0]));assert.equal(await host.locator('.racer-name b').count(),0);
 const hasDraft=await guest.locator('.math-editor').count();if(hasDraft)await fill(guest,'123');
 for(let i=0;i<10;i++){
  const q=states[0].questions[i];
  if(q.choices)await host.getByRole('button',{name:q.choices.find(c=>c.id==='0').label,exact:true}).click();
  else{const instance=instantiate(templates.find(t=>t.id===q.templateId),q.seed),answer=instance.answer.sigFigs?instance.answer.value.toPrecision(instance.answer.sigFigs):String(instance.answer.value);await fill(host,answer);await host.getByRole('button',{name:'Submit answer',exact:true}).click();}await host.waitForFunction(i=>window.raceState.answered===i+1,i);
 }
 // Opponent updates must not discard an answer currently being typed.
 if(hasDraft)assert.equal(await guest.getByRole('textbox',{name:'Race answer',exact:true}).inputValue(),'123');
 // A reload resumes the original player without adding a seat.
 await guest.reload();await guest.getByRole('button',{name:courseName,exact:false}).click();await guest.getByRole('button',{name:'Dive modes',exact:true}).click();await guest.getByRole('button',{name:'Live dive race',exact:false}).click();await guest.getByRole('button',{name:`Resume ${code}`,exact:true}).click();await guest.locator('.question-panel').waitFor();
 for(let i=0;i<10;i++){
  const q=states[0].questions[i];
  if(q.choices)await guest.getByRole('button',{name:q.choices.find(c=>c.id==='0').label,exact:true}).click();
  else{const instance=instantiate(templates.find(t=>t.id===q.templateId),q.seed),answer=instance.answer.sigFigs?instance.answer.value.toPrecision(instance.answer.sigFigs):String(instance.answer.value);await fill(guest,answer);await guest.getByRole('button',{name:'Submit answer',exact:true}).click();}await guest.waitForFunction(i=>window.raceState.answered===i+1,i);
 }
 await Promise.all(pages.map(p=>p.getByRole('heading',{name:'A shared finish!',exact:true}).waitFor()));
 const final=await guest.evaluate(()=>window.raceState);assert.equal(final.players.length,2);assert.equal(final.solutions.length,10);assert.ok(final.players.every(p=>p.depth===10000));assert.deepEqual(errors,[]);
 console.log('PASS: live room codes, two independent clients, identical payloads without answers, server grading, typed-answer preservation, reconnect, ties, and final solutions.');
}finally{await browser.close();}
