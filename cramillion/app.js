import { courses, CONTENT_VERSION } from './content/catalog.js';
import { guideFor } from './content/guides.js';
import { recallCards } from './content/study-material.js';
import { questionBankCoverage } from './content/question-bank.coverage.js';
import { createQuestionBankClient } from './lib/question-bank-client.js';
import { config } from './config.js';
import { load, save, record, totals, skins, accessories, boatStyles, trailStyles, importMathillion } from './lib/progress.js';
import {createOcean} from './lib/ocean-world.js';
import {pixelLogo,icon} from './lib/brand.js';
import {buildMenu} from './lib/navigation.js';
import {richText,solutionView} from './lib/presentation.js';
import {createMathInput} from './lib/math-input.js';
import { diagramView } from './lib/diagrams.js';
import { bankTableView, bankPlotView, bankMediaViews } from './lib/question-visuals.js';
import { tone } from './lib/audio.js';
import { mountRooms, leaveRoom } from './lib/rooms-client.js';
import { launchOpen, launchCountdown } from './lib/launch.js';

const $ = id => document.getElementById(id), main = $('main');
export function el(tag, attrs = {}, ...children) {
 const node = document.createElement(tag);
 for (const [key,value] of Object.entries(attrs)) {
  if (key.startsWith('on')) node.addEventListener(key.slice(2),value);
  else if (key.startsWith('aria-') && typeof value==='boolean') node.setAttribute(key,String(value));
  else if (value !== false && value != null) node.setAttribute(key,value === true ? '' : String(value));
 }
 for (const child of children.flat(Infinity)) if (child !== undefined && child !== null) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
 return node;
}
const button = (text, fn, attrs={}) => el('button',{type:'button',onclick:fn,...attrs},text);
let storage; try { storage = window.localStorage; } catch { storage = { getItem:()=>null, setItem:()=>{throw Error('unavailable');} }; }
const navigationKey='cramillion-navigation-v1';
let savedNavigation;try{savedNavigation=JSON.parse(storage.getItem(navigationKey))||{};}catch{savedNavigation={};}
const courseSelections=new Map(courses.map(c=>{const raw=savedNavigation?.units?.[c.id];const valid=Array.isArray(raw)?[...new Set(raw)].filter(n=>Number.isInteger(n)&&n>0&&n<=c.units.length).sort((a,b)=>a-b):[];return[c.id,valid.length?valid:c.units.map(u=>u.number)];}));
const touchedCourses=new Set(Array.isArray(savedNavigation?.touched)?savedNavigation.touched:[savedNavigation?.courseId].filter(Boolean));
let profile = load(storage), course = courses.find(c=>c.id===savedNavigation?.courseId)||courses[0], selected = [...courseSelections.get(course.id)], view = 'home', run = null, timer = null, depth = 0, settingsFocus,descent=null,descentTimer=null,bankClient=null;
let launchTimer;
const reducedMedia = matchMedia('(prefers-reduced-motion: reduce)');
const reduced = () => reducedMedia.matches || profile.settings.reducedMotion;
let noticeTimer;
function notify(text) { $('notice').textContent=text; $('notice').hidden=false; clearTimeout(noticeTimer); noticeTimer=setTimeout(()=>$('notice').hidden=true,6500); }
function persist() { if (!save(storage,profile)) notify('Browser storage is unavailable. You can keep studying, but progress will last only for this session.'); }
function announce(text) { $('announcement').textContent=text; }
function show(...nodes) { main.replaceChildren(...nodes.flat().filter(n=>n!==null&&n!==undefined)); main.focus(); window.scrollTo(0,0); document.body.classList.toggle('reduce-motion',reduced());document.body.classList.toggle('high-contrast',profile.settings.highContrast); document.body.classList.toggle('surface',view==='home'); document.body.dataset.view=view;main.className=`view-${view}`; }
function unitsLabel(c=course,list=selected){const label=c.format==='portfolio'?'sections':'units';return list.length===c.units.length?`All ${label}`:list.length===1?`${c.format==='portfolio'?'Section':'Unit'} ${list[0]}`:`${list.length} ${label}`;}
function bankQuestionCount(c=course,list=selected,topic=''){
 let count=0;for(const unit of list){const topics=questionBankCoverage.topics?.[c.id]?.[unit]||{};if(topic)count+=topics[topic]?.mcq||0;else for(const item of Object.values(topics))count+=item.mcq||0;}return count;
}
function standardLength(c=course,list=selected){return Math.min(7,bankQuestionCount(c,list));}
function applyContext(c,units=null){
 courseSelections.set(course.id,[...selected]);course=c;selected=units?[...units]:[...courseSelections.get(c.id)];courseSelections.set(c.id,[...selected]);
 touchedCourses.add(c.id);savedNavigation={courseId:c.id,units:Object.fromEntries(courseSelections),touched:[...touchedCourses]};
 try{storage.setItem(navigationKey,JSON.stringify(savedNavigation));}catch{/* Study preferences are optional. */}
 document.documentElement.style.setProperty('--accent',c.tint);
}
function header(title,back=home){
 const context=['units','study','practice-menu','play'].includes(view);
 const short=title.startsWith(`${course.short}: `)?title.slice(course.short.length+2):title;
 return [el('div',{class:'page-back'},button('← Back',back,{class:'back'})),el('header',{class:'page-heading-row'},el('div',{},context?el('p',{class:'page-context'},course.short):null,el('h1',{class:'page-title'},short[0].toUpperCase()+short.slice(1))),context&&view!=='units'?button(`${unitsLabel()} · Change focus`,openFocusSelector,{class:'context-button'}):null)];
}
let selectorFocus, focusCourse, focusUnits;
function home() {
 clearInterval(launchTimer);
 clearInterval(timer);clearTimeout(descentTimer);descent=null;$('descent').hidden=true;view='home';depth=0;
 course=course||courses[0];if(!selected.length)selected=course.units.map(u=>u.number);document.documentElement.style.setProperty('--accent','#48dcec');
 const locked=!['127.0.0.1','localhost'].includes(location.hostname)&&!launchOpen();
 const topbar=document.querySelector('.topbar');topbar.hidden=locked;topbar.inert=locked;
 if(locked){
  view='blocked';const countdown=el('strong',{class:'launch-countdown',role:'timer'},launchCountdown());
  show(el('section',{class:'panel launch-panel'},el('h1',{'aria-label':'Cramillion'},pixelLogo()),el('p',{class:'launch-label'},'The ocean opens in'),countdown,el('p',{class:'launch-date'},'December 13 · 4:30 PM PST'),el('div',{class:'launch-install'},el('strong',{},'Add Cramillion to your home screen'),el('p',{},'iPhone or iPad: Share → Add to Home Screen'),el('p',{},'Android: browser menu → Install app or Add to Home screen'),el('p',{},'Desktop Chrome or Edge: use the install icon in the address bar'))));
  launchTimer=setInterval(()=>{if(launchOpen()){clearInterval(launchTimer);home();}else countdown.textContent=launchCountdown();},1000);
  return;
 }
 const logo=el('h1',{'aria-label':'Cramillion'},pixelLogo());
 show(el('section',{class:'hero'},logo),el('div',{class:'home-spacer','aria-hidden':true}),
 el('section',{class:'startbox'},
  el('div',{class:'home-session'},el('span',{},el('strong',{},course.name),el('small',{},`${unitsLabel()} · Standard dive · ${standardLength()} questions`)),button('Choose course & focus',openFocusSelector,{class:'home-course-switch','aria-haspopup':'dialog','aria-controls':'focus-dialog'})),
  el('div',{id:'walkthrough-coach',class:'walkthrough-coach',hidden:true}),
  button('▼ BEGIN DESCENT ▼',()=>{if(walkthroughActive&&walkthroughStep===4)finishWalkthrough();start('standard');},{class:'primary begin-descent'}),
  el('div',{class:'surface-actions'},button('Study',()=>studyView()),button('Practice',practiceMenu),button('Dive modes',playView))));
 renderWalkthrough();
}
let focusStage='course';
function renderFocusSelector(){
 const pickingCourse=focusStage==='course';$('focus-dialog').dataset.stage=focusStage;
 $('focus-title').textContent=pickingCourse?'Choose a course':focusCourse.format==='portfolio'?'Choose sections':'Choose units';
 $('focus-current').textContent=pickingCourse?'Select an AP subject.':`${focusCourse.name} · ${focusUnits.length} of ${focusCourse.units.length} ${focusCourse.format==='portfolio'?'sections':'units'}`;
 $('focus-course-list').hidden=!pickingCourse;$('focus-back').hidden=pickingCourse;
 $('focus-units-heading').hidden=pickingCourse;$('focus-unit-list').hidden=pickingCourse;$('focus-apply').hidden=pickingCourse;
 if(pickingCourse){$('focus-course-list').replaceChildren(...courses.map(c=>button(c.name,()=>{
   focusCourse=c;const saved=savedNavigation?.units?.[c.id];focusUnits=c.id===course.id?[...selected]:touchedCourses.has(c.id)&&Array.isArray(saved)?saved.filter(n=>Number.isInteger(n)&&n>0&&n<=c.units.length):[];
   focusStage='units';renderFocusSelector();if(walkthroughActive&&walkthroughStep===1)walkthroughStep=2;renderWalkthrough();$('focus-unit-list').querySelector('input')?.focus({preventScroll:true});
  },{class:'focus-course-choice','aria-label':`Choose ${c.name}`})));return;}
 $('focus-unit-list').replaceChildren(...focusCourse.units.map(u=>el('label',{class:'focus-unit-choice'},el('input',{type:'checkbox',checked:focusUnits.includes(u.number),onchange:e=>{
  focusUnits=e.target.checked?[...focusUnits,u.number].sort((a,b)=>a-b):focusUnits.filter(n=>n!==u.number);
  $('focus-apply').disabled=!focusUnits.length;$('focus-current').textContent=`${focusCourse.name} · ${focusUnits.length} of ${focusCourse.units.length} ${focusCourse.format==='portfolio'?'sections':'units'}`;
  if(walkthroughActive&&walkthroughStep===2){walkthroughStep=3;renderWalkthrough();}
 }}),el('span',{},`${focusCourse.format==='portfolio'?'Section':'Unit'} ${u.number}: ${u.title}`))));
 $('focus-apply').disabled=!focusUnits.length;
}
function openFocusSelector(){selectorFocus=document.activeElement;focusCourse=course;focusUnits=[...selected];focusStage='course';renderFocusSelector();$('focus-dialog').showModal();if(walkthroughActive&&walkthroughStep===0){walkthroughStep=1;renderWalkthrough();}}
function applyFocus(){if(!focusUnits.length)return;$('focus-dialog').close();applyContext(focusCourse,focusUnits);home();if(walkthroughActive&&[2,3].includes(walkthroughStep)){walkthroughStep=4;renderWalkthrough();}main.querySelector('.home-course-switch')?.focus({preventScroll:true});}
const walkthroughKey='cramillion-walkthrough-v2';
let walkthroughActive=false,walkthroughStep=0;
const walkthroughSteps=[
 {title:'Choose your focus',copy:'Open the course selector.',target:'.home-course-switch'},
 {title:'Pick a course',copy:'Choose the AP course you want to study.',target:'#focus-course-list'},
 {title:'Select your units',copy:'Choose any number of units.',target:'#focus-unit-list'},
 {title:'Save your units',copy:'Apply your selection.',target:'#focus-apply'},
 {title:'Begin descent',copy:'Seven untimed questions with worked solutions. Study and Practice are below.',target:'.begin-descent'}
];
function renderWalkthrough(){
 document.querySelectorAll('.walkthrough-target').forEach(node=>node.classList.remove('walkthrough-target'));
 const homeCoach=$('walkthrough-coach'),dialogCoach=$('focus-coach');if(!homeCoach||!dialogCoach)return;
 homeCoach.hidden=true;dialogCoach.hidden=true;
 const inside=walkthroughActive&&$('focus-dialog').open&&walkthroughStep>0&&walkthroughStep<4;
 document.body.classList.toggle('walkthrough-active',walkthroughActive&&!inside&&view==='home');
 $('focus-dialog').classList.toggle('walkthrough-active',inside);
 if(!walkthroughActive)return;
 const step=walkthroughSteps[walkthroughStep],coach=inside?dialogCoach:homeCoach;
 coach.replaceChildren(el('span',{class:'coach-count'},`GET STARTED · ${walkthroughStep+1}/${walkthroughSteps.length}`),el('strong',{},step.title),el('p',{},step.copy),button('Skip',finishWalkthrough,{class:'coach-skip'}));
 coach.hidden=false;const target=document.querySelector(step.target);target?.classList.add('walkthrough-target');
 if(target)requestAnimationFrame(()=>{if(walkthroughActive&&target.isConnected)target.scrollIntoView({block:'center',behavior:reduced()?'auto':'smooth'});});
}
function finishWalkthrough(){walkthroughActive=false;try{storage.setItem(walkthroughKey,'done');}catch{}renderWalkthrough();}
function openHelp(){if(view==='game'&&run&&!run.ended)finish(false);if(view==='rooms')leaveRoom();walkthroughActive=true;walkthroughStep=0;home();}
function openMenu(){
 const dialog=$('menu-dialog');
 function finishCurrent(){leaveRoom();if(view==='game'&&!run.ended)finish(false);}
 buildMenu({dialog,container:$('menu-content'),el,button,courses,course,units:[...selected],selectionsByCourse:courseSelections,
  active:view==='game'&&!run.ended?{course:course.short,question:run.index+1,points:run.points,timed:run.mode==='timed'}:null,
  onNavigate:(activity,courseId,units)=>{dialog.close();finishCurrent();applyContext(courses.find(c=>c.id===courseId),units);({study:studyView,practice:practiceMenu,dive:playView})[activity]();},
  onUtility:action=>{dialog.close();if(action==='help')openHelp();else openSettings(action==='collection'?'collection':'settings');},
  onSurface:()=>{dialog.close();finishCurrent();home();}
 });
 $('brand').setAttribute('aria-expanded','true');dialog.showModal();
}
function unitPicker(onchange) { return el('select',{'aria-label':course.format==='portfolio'?'Study section':'Study unit',onchange:e=>onchange(Number(e.target.value))},selected.map(n=>el('option',{value:n},`${course.format==='portfolio'?'Section':'Unit'} ${n}: ${course.units[n-1].title}`))); }
function examples(unit) { return []; }
function studyView(unit=selected[0], tab='guide',cardIndex=0,flipped=false) {
 if(tab!=='written'){bankClient?.close();bankClient=null;}
 view='study'; const u=course.units[unit-1], qs=examples(unit), g=guideFor(course,u,qs);
 const picker=unitPicker(n=>studyView(n,tab));picker.value=String(unit);
 const tabs=el('div',{class:'tabs'},['guide','cards','written'].map(t=>button({guide:'Unit guide',cards:'Flashcards',written:'Free response'}[t],()=>studyView(unit,t),{'aria-pressed':tab===t})));
 const content=el('section',{class:'panel reading'});
 if(tab==='guide') content.append(el('span',{class:'badge'},'UNIT GUIDE · EDITABLE SUMMARY'),el('h2',{},u.title),el('p',{},g.text),el('h3',{},'Unit checklist'),el('ul',{},u.topics.map(t=>el('li',{},`${t.id} ${t.name}`))),el('p',{class:'source'},el('a',{href:g.source,target:'_blank',rel:'noopener'},'Official course framework')));
 if(tab==='cards') {
  const cards=recallCards(course.id,unit);
  const index=cardIndex%cards.length,q=cards[index];
  if(!q) content.append(el('p',{},'No cards have been authored for this unit yet.'));
  else {
   const key=`${course.id}:${unit}:${q.templateId||q.id}`;
   content.append(el('p',{class:'muted'},`Card ${index+1} of ${cards.length} · ${profile.cards[key]?'Marked known':'Ready to review'}`),button('',()=>studyView(unit,tab,index,!flipped),{class:'flashcard','aria-label':flipped?'Show question':'Reveal answer'}));
   content.lastChild.append(el('span',{},richText(flipped?q.explanation:q.prompt,{math:course.id!=='apush'}),el('small',{},flipped?'Select to see question':'Select to reveal answer')));
   content.append(el('div',{class:'row'},button('Still learning',()=>{profile.cards[key]=false;persist();studyView(unit,tab,index+1);}),button('I know this',()=>{profile.cards[key]=true;persist();studyView(unit,tab,index+1);},{class:'primary'})));
  }
 }
 if(tab==='written') {
  content.append(el('h2',{},'Free-response practice'),el('p',{class:'muted'},'A prompt from the shared question bank. Your writing stays on this device.'),el('p',{},'Loading a prompt…'));
  const contextCourse=course,client=createQuestionBankClient(config.multiplayerOrigin,CONTENT_VERSION);bankClient?.close();bankClient=client;
  client.batch({courseId:course.id,units:[unit],count:1,type:'free_response',seed:crypto.randomUUID()}).then(([q])=>{
   if(course!==contextCourse||view!=='study'||Number(document.querySelector('.filters select')?.value||unit)!==unit)return;
   const area=el('textarea',{'aria-label':'Your written response',placeholder:'Build your response here. This text stays on this device.'});
   const reveal=button('Open self-review rubric',async()=>{
    reveal.disabled=true;try{const result=await client.reveal(q);const rubric=el('div',{class:'rubric'},(result.rubric||[]).map(item=>el('label',{},el('input',{type:'checkbox'}),typeof item==='string'?item:`${item.criterion}${item.points?` · ${item.points} points`:''}`)));
     content.append(el('h3',{},'Self-review'),el('p',{class:'muted'},'Compare your response with the rubric. This does not affect dive scores.'),rubric,result.explanation?el('div',{class:'solution'},el('h3',{},'Worked explanation'),richText(result.explanation,{math:course.id!=='apush'})):null);
    }catch(error){notify(error.message);reveal.disabled=false;}
   });
   content.replaceChildren(el('h2',{},'Free-response practice'),q.stimulus?el('blockquote',{},typeof q.stimulus==='string'?q.stimulus:JSON.stringify(q.stimulus)):null,el('p',{class:'question'},richText(q.prompt,{math:course.id!=='apush'})),...(q.parts||[]).map(part=>el('p',{},el('strong',{},`${part.id}. `),richText(part.prompt,{math:course.id!=='apush'}))),q.diagram?diagramView(q.diagram):null,q.plot?bankPlotView(q.plot):null,q.table?bankTableView(q.table):null,...bankMediaViews(q.media),area,reveal);
  }).catch(error=>{if(course===contextCourse&&view==='study')content.replaceChildren(el('h2',{},'Free-response practice'),el('p',{class:'preview'},error.message));});
 }
 show(...header(`${course.short}: study`),u.examAssessed===false?el('p',{class:'preview'},'Supplemental unit: College Board lists this content as not assessed on the AP Exam.'):null,el('div',{class:'filters'},picker),tabs,content);
}
function topicPicker() {
 const ids=new Set();for(const unit of selected)for(const [id,counts] of Object.entries(questionBankCoverage.topics?.[course.id]?.[unit]||{}))if(counts.mcq)ids.add(id);
 return el('select',{'aria-label':'Practice topic',id:'topic'},el('option',{value:''},'All available topics'),[...ids].sort((a,b)=>a.localeCompare(b,undefined,{numeric:true})).map(id=>{const label=course.units.flatMap(unit=>unit.topics).find(topic=>topic.id===id)?.name;return el('option',{value:id},label?`${id} · ${label}`:`AP topic ${id}`);}));
}
function practiceMenu() {
 view='practice-menu'; const picker=topicPicker();
 const missed=Object.values(profile.questions).filter(q=>q.courseId===course.id&&selected.includes(q.unit)&&q.missed).map(q=>q.questionId);
 show(...header(`${course.short}: practice`),el('section',{class:'panel'},el('h2',{},'Find your footing'),el('p',{},'Practice questions come from the shared course bank. Each answer is checked on the server and followed by a worked explanation.'),el('label',{for:'topic'},'Topic'),el('div',{class:'filters'},picker),el('div',{class:'row'},button('Begin practice',()=>start('practice',{topic:picker.value}),{class:'primary'}),button(`Review missed (${missed.length})`,()=>start('review',{reviewIds:missed}),{disabled:!missed.length}),button('Free response',()=>studyView(selected[0],'written')))),el('p',{class:'muted'},'Topic IDs follow the imported question set.'));
}
function playView() {
 view='play';
 function mode(id,title,description,badge,featured=false){
  return el('button',{type:'button',class:`dive-mode ${featured?'featured-mode':''}`,onclick:()=>start(id)},el('span',{class:'mode-badge'},badge),el('span',{class:'mode-copy'},el('strong',{},title),el('small',{},description)));
 }
 const live=el('button',{type:'button',class:'live-mode',onclick:roomsView},el('span',{class:'activity-icon'},icon('race')),el('span',{class:'mode-copy'},el('strong',{},'Live dive race'),el('small',{},'Same questions. Your own pace. Join with a room code.')),el('span',{class:'live-tag'},'2–20 players'));
 show(...header(`${course.short}: dive`),el('p',{class:'page-description'},'Pick your pace. Every dive includes worked solutions.'),
 el('section',{class:'dive-launch','aria-label':'Featured dives'},mode('standard','Standard dive',`${standardLength()} questions. No time pressure.`,String(standardLength()),true)),
 el('section',{class:'solo-modes','aria-label':'More solo modes'},mode('endless','Endless dive','Keep going. Surface whenever you like.','∞'),mode('survival','Survival','Three lives. Make each answer count.','3 lives'),mode('timed','Timed challenge','Three minutes to go as deep as you can.','3:00')),
 course.raceEnabled?el('section',{class:'race-section','aria-label':'Play with friends'},el('h2',{},'Dive together'),live):null);
}
function start(mode, options={}) {
 clearInterval(timer);bankClient?.close();const date=new Date().toISOString().slice(0,10),seed=mode==='daily'?`${CONTENT_VERSION}:daily:${date}:${course.id}:${[...selected].sort((a,b)=>a-b).join(',')}`:crypto.randomUUID();
 const limit=['standard','daily'].includes(mode)?Math.min(7,bankQuestionCount(course,selected,options.topic||'')):mode==='review'?Math.min(10,options.reviewIds?.length||0):null;
 if(limit===0)return notify(mode==='review'?'No missed questions from the updated bank are available.':'No questions are available for that selection.');
 run={mode,options:{courseId:course.id,units:[...selected],seed,...options},limit,index:0,correct:0,points:0,lives:3,logs:[],questions:[],batch:0,answered:false,ended:false,deadline:null,date};
 view='game';depth=0;show(el('section',{class:'panel'},el('p',{class:'muted'},'Preparing your dive'),el('h1',{},course.short),el('p',{},'Loading questions from the shared bank…')));
 const current=run;
 (async()=>{
  try{bankClient=createQuestionBankClient(config.multiplayerOrigin,CONTENT_VERSION);const count=limit||10;const batch=await fetchBankBatch(current,count);if(run!==current||current.ended)return;current.questions.push(...batch);
   if(!current.questions.length)throw Error('No matching questions are available. Choose another unit or topic.');
   if(mode==='timed')current.deadline=Date.now()+180000;questionView();
   if(current.deadline)timer=setInterval(()=>{if(run!==current||current.ended)return;const remaining=Math.max(0,Math.ceil((current.deadline-Date.now())/1000));const clock=$('clock');if(clock)clock.textContent=`${Math.floor(remaining/60)}:${String(remaining%60).padStart(2,'0')}`;if(!remaining)finish(false);},250);
  }catch(error){if(run!==current)return;current.ended=true;run=null;bankClient?.close();bankClient=null;notify(error.message);playView();}
 })();
}
async function fetchBankBatch(current,count=10){
 const options=current.options,exclude=options.reviewIds?[]:current.questions.slice(-50).map(q=>q.id);
 const list=await bankClient.batch({courseId:options.courseId,units:options.units,topic:options.topic||'',count,excludeIds:exclude,questionIds:options.reviewIds?.slice(0,count)||[],seed:`${options.seed}:${current.batch++}`,type:'mcq'});
 return list;
}
function descendThen(next){
 const target=run.points*10;
 if(reduced()||target<=depth){depth=target;next();return;}
 const current=run;descent={from:depth,to:target,start:performance.now(),duration:1150};depth=target;
 $('descent-label').textContent='DESCENDING';$('descent-gain').textContent=`+${Math.round(target-descent.from).toLocaleString()} m`;$('descent').hidden=false;document.body.classList.add('descending');
 descentTimer=setTimeout(()=>{descent=null;$('descent').hidden=true;document.body.classList.remove('descending');if(run===current&&!run.ended)next();},1150);
}
async function questionView() {
 const current=run;if(!current||current.ended)return;
 if(!current.questions[current.index]){
  show(el('section',{class:'panel'},el('p',{class:'muted'},'Loading another set'),el('h1',{},course.short),el('p',{},'Questions remain on the server until they are needed.')));
  try{const batch=await fetchBankBatch(current,10);if(run!==current||current.ended)return;if(!batch.length)throw Error('No more questions are available for this selection.');current.questions.push(...batch);}catch(error){if(run!==current)return;notify(error.message);finish(false);return;}
 }
 const q=current.questions[current.index];current.q=q;current.answered=false;
 const count=['standard','daily','review'].includes(run.mode)?run.limit:null;
 const dots=el('div',{class:'dots','aria-label':'Round progress'},Array.from({length:count||7},(_,i)=>el('span',{class:`dot ${i===run.index%(count||7)?'active':run.logs[i]?.result.correct?'good':run.logs[i]?'bad':''}`})));
 const middle=el('div',{class:'hud-center'},dots,el('small',{},`PROMPT ${run.index+1}${count?` OF ${count}`:''}`));
 const hud=el('div',{class:'hud'},el('div',{class:'depth'},el('small',{},'DEPTH'),el('strong',{id:'hud-depth','data-long':run.points*10>=10000},run.points*10,el('span',{class:'depth-unit'},'m'))),middle,el('div',{class:'hud-score'},el('small',{},'SCORE'),el('strong',{id:'hud-correct'},run.points)));
 const clock=el('span',{id:'clock',class:'clock'},run.mode==='timed'?'3:00':run.mode==='survival'?'♥'.repeat(run.lives):'∞');
 const panel=el('section',{class:'question-panel'},el('div',{class:'q-meta'},el('span',{},`${course.short.toUpperCase()} · UNIT ${q.unit}`),clock));
 if(q.stimulus)panel.append(el('div',{class:'stimulus'},el('blockquote',{},typeof q.stimulus==='string'?q.stimulus:JSON.stringify(q.stimulus)),el('p',{class:'source'},q.source?.url?el('a',{href:q.source.url,target:'_blank',rel:'noopener'},q.source.title):q.source?.title||'Cramillion practice')));
 panel.append(el('h1',{class:'question'},richText(q.prompt,{math:q.courseId!=='apush'})));
 if(q.diagram)panel.append(diagramView(q.diagram));
 if(q.plot)panel.append(bankPlotView(q.plot));if(q.table)panel.append(bankTableView(q.table));panel.append(...bankMediaViews(q.media));
 panel.append(el('p',{class:'subprompt'},'Choose your answer, then dive.'));
 const feedback=el('div',{'aria-live':'polite'}),inputs=el('div',{class:'answer-dock'});let editor;
 const submit=async raw=>{
  if(run.answered||run.ended)return;
  if(run.deadline&&Date.now()>=run.deadline){finish(false);return;}
  if(!String(raw).trim())return notify('Enter an answer first.');
  run.answered=true;for(const item of inputs.querySelectorAll('button,input'))item.disabled=true;feedback.textContent='Checking answer…';panel.append(feedback);
  let response;try{response=await bankClient.grade(q,raw);if(run!==current||run.ended)return;if(response.questionId!==q.id)throw Error('The grader returned a different question.');}
  catch(error){if(run!==current||run.ended)return;run.answered=false;feedback.remove();for(const item of inputs.querySelectorAll('button,input'))item.disabled=false;notify(error.message);return;}
  const solved={...q,answer:response.answer,explanation:response.explanation},result={correct:response.correct===true,points:response.points||0,message:response.message||'Answer checked.'};
  run.correct+=Number(result.correct);run.points+=result.points;if(!result.correct)run.lives--;
  $('hud-correct').textContent=String(run.points);if(run.mode==='survival')$('clock').textContent=run.lives?'♥'.repeat(run.lives):'No lives left';
  record(profile,solved,result);persist();tone(result.correct,profile.settings.sound);run.logs.push({q:solved,raw,result});editor?.disable();inputs.hidden=true;
  panel.classList.add('answered');feedback.className=`feedback ${result.correct?'good':''}`;
  const next=button(run.mode==='survival'&&run.lives===0?'See results':count&&run.index===count-1?'See results':'Continue descent',()=>descendThen(()=>{if((count&&run.index+1>=count)||(run.mode==='survival'&&run.lives<=0))finish(true);else{run.index++;questionView();}}),{class:'primary descend-button'});
  const tier=result.correct?'ONE IN A KRILLION':result.points?'PARTIAL CREDIT':'NOT QUITE';
  feedback.replaceChildren(el('div',{class:'result-head'},el('div',{},el('strong',{class:'tier'},tier),el('small',{},result.message)),el('strong',{class:'points'},`+${result.points}`)),solutionView(solved,{raw,result,progressive:true}),next);
  panel.append(feedback);announce(`${result.message} ${result.points} points.`);next.focus();
 };
 if(q.choices){
  let chosen=null;const check=button('DIVE ▼',()=>submit(chosen),{class:'primary dive-submit','aria-label':'Check answer',disabled:true});
  const choices=el('div',{class:'choices'},q.choices.map((c,i)=>button('',e=>{chosen=c.id;for(const b of choices.children)b.setAttribute('aria-pressed',String(b===e.currentTarget));check.disabled=false;},{'aria-pressed':false,'aria-label':c.label})));
  [...choices.children].forEach((b,i)=>b.append(el('span',{class:'choice-letter'},String.fromCharCode(65+i)),el('span',{},richText(q.choices[i].label,{math:q.courseId!=='apush'}))));inputs.append(choices,check);
 }else{editor=createMathInput({question:q,onSubmit:submit});inputs.append(editor.element);}
 inputs.append(el('div',{class:'hintline'},el('span',{},'Untimed · work at your own pace'),button('Skip prompt',()=>submit('Skipped'),{class:'text-button'})));
 const zone=run.points*10<2000?'SUNLIGHT ZONE':run.points*10<5000?'TWILIGHT ZONE':'MIDNIGHT ZONE';
 show(hud,el('div',{class:'game-navigation'},el('span',{},course.short),button('Surface & review',()=>finish(false),{class:'compact'})),panel,el('p',{class:'scene-status'},`${zone} · ${(run.points*10).toLocaleString()} M`),inputs);
}
function finish(complete) {
 if(!run||run.ended)return;run.ended=true;clearInterval(timer);clearTimeout(descentTimer);descent=null;$('descent').hidden=true;document.body.classList.remove('descending');depth=run.points*10;view='results';bankClient?.close();bankClient=null;
 const perfect=run.logs.length===run.limit&&run.correct===run.limit&&['standard','daily'].includes(run.mode);
 if(run.logs.length){profile.runs.push({mode:run.mode,courseId:course.id,units:[...run.options.units],date:run.date,n:run.logs.length,correct:run.correct,depth:run.points*10,perfect,complete:complete||run.mode==='timed'});profile.runs=profile.runs.slice(-500);persist();}
 show(el('section',{class:'panel summary'},el('p',{class:'muted'},perfect?'Perfect dive!':'Back at the surface'),el('h1',{},'A little deeper. A little wiser.'),el('div',{class:'big-depth'},`${(run.points*10).toLocaleString()} m`),el('p',{},`${run.correct} correct out of ${run.logs.length} answered`),el('div',{class:'row'},button('Dive again',()=>start(run.mode),{class:'primary'}),button('Choose mode',playView),button('Study these units',()=>studyView()))),el('h2',{},'Your dive log'),run.logs.map(({q,raw,result})=>el('details',{class:'review-item'},el('summary',{},`${result.correct?'✓':result.points?'½':'×'} `,richText(q.prompt,{math:q.courseId!=='apush'})),el('p',{},'Your answer: ',richText(q.choices?q.choices.find(c=>c.id===raw)?.label||raw:raw,{math:q.courseId!=='apush'})),solutionView(q,{raw,result}))),el('p',{class:'muted'},'Results saved on this device when browser storage is available.'));
}
function openProfile(){
 const dialog=$('profile-dialog');$('profile-name').value=profile.displayName||'Diver';
 const attempted=new Set([...Object.values(profile.questions).map(q=>q.courseId),...profile.runs.map(r=>r.courseId)].filter(id=>courses.some(c=>c.id===id)));
 const body=$('profile-body');
 if(!attempted.size){body.replaceChildren(el('section',{class:'profile-empty'},el('div',{class:'profile-mark','aria-hidden':true},'✦'),el('h3',{},'Your logbook is ready'),el('p',{},'Try a subject and your dives, unit mastery, and topics to revisit will appear here.')));}
 else body.replaceChildren(...courses.filter(c=>attempted.has(c.id)).map(c=>{
  const recs=Object.values(profile.questions).filter(q=>q.courseId===c.id&&q.attempts>0);
  const unitsTried=new Set([...recs.map(q=>q.unit),...profile.runs.filter(r=>r.courseId===c.id).flatMap(r=>r.units||[])]);
  const grouped=new Map();for(const q of recs){const key=String(q.unit);if(!grouped.has(key))grouped.set(key,{attempts:0,correct:0,topics:new Map()});const u=grouped.get(key);u.attempts+=q.attempts;u.correct+=q.correct;const topic=String(q.topic||'');if(topic){const t=u.topics.get(topic)||{attempts:0,correct:0,missed:false};t.attempts+=q.attempts;t.correct+=q.correct;t.missed=t.missed||q.missed;u.topics.set(topic,t);}}
  const totalAttempts=recs.reduce((n,q)=>n+q.attempts,0),totalCorrect=recs.reduce((n,q)=>n+q.correct,0);
  const unitCards=[...unitsTried].sort((a,b)=>a-b).map(n=>{const data=grouped.get(String(n)),unit=c.units[n-1];if(!unit)return null;const mastery=data?.attempts?Math.round(data.correct/data.attempts*100):null;const topics=[...(data?.topics||[])].map(([id,t])=>({id,t,score:t.attempts?t.correct/t.attempts:1})).filter(x=>x.t.missed||x.score<.7).sort((a,b)=>a.score-b.score||a.id.localeCompare(b.id)).slice(0,3).map(x=>unit.topics.find(t=>t.id===x.id)?.name||x.id);
   return el('section',{class:'profile-unit'},el('div',{class:'profile-unit-heading'},el('strong',{},`Unit ${n} · ${unit.title}`),el('span',{},mastery===null?'No answered practice':`${mastery}% mastery`)),el('div',{class:'mastery-track','aria-label':mastery===null?'No answered practice':`${mastery}% mastery`},el('span',{style:`width:${mastery??0}%`})),el('small',{},data?.attempts?`${data.correct} correct of ${data.attempts} attempts`: 'Dive completed; answer practice to build mastery'),topics.length?el('p',{class:'work-next'},el('strong',{},'Work on: '),topics.join(' · ')):null);
  }).filter(Boolean);
  return el('article',{class:'profile-course'},el('header',{class:'profile-course-heading'},el('div',{},el('span',{class:'profile-kicker'},'COURSE LOGBOOK'),el('h3',{},c.name)),el('strong',{class:'profile-score'},totalAttempts?`${Math.round(totalCorrect/totalAttempts*100)}%`:'—'),el('small',{},totalAttempts?'overall mastery':'started')),el('p',{class:'profile-summary'},`${unitsTried.size} of ${c.units.length} units tried · ${totalAttempts} answered practice question${totalAttempts===1?'':'s'}`),el('div',{class:'profile-unit-list'},unitCards));
 }));
 dialog.showModal();
}
$('profile-button').onclick=openProfile;$('profile-close').onclick=()=>$('profile-dialog').close();
$('profile-name').addEventListener('input',e=>{profile.displayName=e.target.value.trim().slice(0,24)||'Diver';persist();});
function restoreProfileFocus(){$('profile-button').focus({preventScroll:true});}
$('profile-dialog').addEventListener('close',restoreProfileFocus);
function openSettings(section='settings') {
 const collection=section==='collection';$('settings-title').textContent=collection?'Krill outfits & gear':'Settings';$('preferences-section').hidden=collection;$('collection-section').hidden=!collection;
 if(!$('settings-dialog').open)settingsFocus=document.activeElement;$('sound-setting').checked=profile.settings.sound;$('motion-setting').checked=profile.settings.reducedMotion;$('contrast-setting').checked=profile.settings.highContrast;$('markers-setting').checked=profile.settings.depthMarkers;
 $('import-save').disabled=profile.imported;$('import-status').textContent=profile.imported?'Mathillion progress already imported.':'';
 const choice=(group,item,selected,description,choose)=>{const key=`${group}-${item.id}`,b=button('',()=>{choose();persist();openCollectionFocus(key);},{class:'custom-choice','aria-pressed':selected,'data-custom-choice':key});b.append(el('span',{class:'custom-swatch','style':`--swatch:${item.color}`,'aria-hidden':true}),el('span',{class:'custom-choice-copy'},el('strong',{},item.name),el('small',{},description)));return b;};
 $('skins').replaceChildren(...skins.map(s=>{const b=choice('skin',s,profile.skin===s.id,s.requirement,()=>{profile.skin=s.id;});b.disabled=!s.available(totals(profile));return b;}));
 $('accessories').replaceChildren(...accessories.map(a=>{const b=choice('accessory',a,profile.accessory===a.id,a.description,()=>{profile.accessory=a.id;});b.disabled=!a.available(totals(profile));return b;}));
 $('boats').replaceChildren(...boatStyles.map(s=>{const b=choice('boat',s,profile.boat===s.id,s.description,()=>{profile.boat=s.id;});b.disabled=!s.available(totals(profile));return b;}));
 $('trails').replaceChildren(...trailStyles.map(t=>choice('trail',t,profile.settings.trail===t.id,t.description,()=>{profile.settings.trail=t.id;})));
 if(!$('settings-dialog').open)$('settings-dialog').showModal();
}
function openCollectionFocus(key){openSettings('collection');document.querySelector(`[data-custom-choice="${key}"]`)?.focus({preventScroll:true});}
$('close-settings').onclick=()=>{$('settings-dialog').close();settingsFocus?.focus();};
$('sound-setting').onchange=e=>{profile.settings.sound=e.target.checked;persist();};
$('motion-setting').onchange=e=>{profile.settings.reducedMotion=e.target.checked;document.body.classList.toggle('reduce-motion',reduced());persist();};
$('contrast-setting').onchange=e=>{profile.settings.highContrast=e.target.checked;document.body.classList.toggle('high-contrast',e.target.checked);persist();};
$('markers-setting').onchange=e=>{profile.settings.depthMarkers=e.target.checked;persist();};
$('import-save').onclick=()=>{if(importMathillion(profile,storage)){persist();openSettings();$('import-status').textContent='Compatible totals and cosmetics imported. Original Mathillion save is unchanged.';}else $('import-status').textContent='No compatible Mathillion save found in this browser.';};
$('settings').onclick=()=>openSettings('settings');
$('focus-close').onclick=()=>$('focus-dialog').close();$('focus-back').onclick=()=>{focusStage='course';renderFocusSelector();if(walkthroughActive&&walkthroughStep>1&&walkthroughStep<4)walkthroughStep=1;renderWalkthrough();};$('focus-apply').onclick=applyFocus;$('focus-dialog').addEventListener('close',()=>{if(walkthroughActive&&walkthroughStep>0&&walkthroughStep<4)walkthroughStep=0;selectorFocus?.focus({preventScroll:true});renderWalkthrough();});
$('brand').onclick=e=>{e.preventDefault();openMenu();};
function roomsView(){view='rooms';document.body.dataset.view=view;main.className='view-rooms';mountRooms({main,el,button,course,units:[...selected],back:playView,notify,onDepth:value=>{depth=value;}});}
window.addEventListener('beforeunload',()=>leaveRoom());

// The original Mathillion world travels continuously past the player during descents.
const ocean=createOcean($('ocean'),()=>({home:view==='home',depth:view==='home'?0:['game','results'].includes(view)?depth:view==='rooms'?Math.max(1800,depth):1800,skin:profile.skin,accessory:profile.accessory,boat:profile.boat,reduced:reduced(),descent,trail:profile.settings.trail,depthMarkers:profile.settings.depthMarkers}));
$('brand').replaceChildren(icon('menu'));$('brand').title='Open menu';
$('settings').replaceChildren(icon('gear'));$('profile-button').replaceChildren(icon('profile'));
$('sound-toggle').replaceChildren(icon('sound'));$('sound-toggle').setAttribute('aria-pressed',String(profile.settings.sound));$('sound-toggle').onclick=()=>{profile.settings.sound=!profile.settings.sound;persist();$('sound-toggle').setAttribute('aria-pressed',String(profile.settings.sound));};
$('help-toggle').replaceChildren(icon('help'));$('help-toggle').onclick=openHelp;
$('menu-close').onclick=()=>$('menu-dialog').close();$('menu-dialog').addEventListener('close',()=>$('brand').setAttribute('aria-expanded','false'));
home();
try{walkthroughActive=storage.getItem(walkthroughKey)!=='done';}catch{walkthroughActive=true;}renderWalkthrough();
if('serviceWorker' in navigator)navigator.serviceWorker.register('./sw.js').catch(()=>notify('Offline caching is unavailable in this browser. Online study still works.'));
