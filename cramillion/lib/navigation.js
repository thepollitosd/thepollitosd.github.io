import {icon} from './brand.js';

/** Menu selection is a draft. Closing or resuming never changes an active session. */
export function buildMenu({dialog,container,el,button,courses,course,units,selectionsByCourse,active,onNavigate,onUtility,onSurface}){
 let draftCourse=course;
 const selections=new Map(courses.map(c=>[c.id,c.id===course.id?[...units]:[...(selectionsByCourse?.get(c.id)||c.units.map(u=>u.number))]]));
 const context=el('section',{class:'menu-context','aria-label':'Activity selection'});
 const routes=el('nav',{class:'activity-nav','aria-label':'Activities'});
 const empty=el('p',{class:'menu-empty',role:'status',hidden:true},'Choose at least one unit to continue.');
 const chosen=()=>selections.get(draftCourse.id);
 function update(){
  const list=chosen();
  empty.hidden=!!list.length;
  for(const b of routes.querySelectorAll('button'))b.disabled=!list.length;
 }
 let pickerExpanded=false;
 function drawContext(){
  const select=el('select',{id:'menu-course','aria-label':'Switch course',onchange:e=>{draftCourse=courses.find(c=>c.id===e.target.value);pickerExpanded=true;drawContext();context.querySelector('select').focus({preventScroll:true});}});
  for(const c of courses)select.append(el('option',{value:c.id},c.name));select.value=draftCourse.id;
  const summary=el('summary',{},el('span',{},el('span',{class:'context-label'},draftCourse.format==='portfolio'?'Sections':'Units'),el('strong',{id:'menu-unit-summary'})),el('span',{class:'disclosure-arrow','aria-hidden':true},'⌄'));
  const details=el('details',{class:'menu-unit-picker'},summary);
  const list=el('div',{class:'menu-unit-options'});
  const all=el('input',{type:'checkbox','aria-label':'Select all units'});
  const refresh=()=>{
   const selected=chosen();
   const label=draftCourse.format==='portfolio'?'sections':'units';
   context.querySelector('#menu-unit-summary').textContent=selected.length===draftCourse.units.length?`All ${selected.length} ${label}`:selected.length===1?`${draftCourse.format==='portfolio'?'Section':'Unit'} ${selected[0]}`:`${selected.length} ${label} selected`;
   all.checked=selected.length===draftCourse.units.length;all.indeterminate=selected.length>0&&!all.checked;
   for(const input of list.querySelectorAll('input[data-unit]'))input.checked=selected.includes(Number(input.dataset.unit));
   update();
  };
  all.onchange=()=>{selections.set(draftCourse.id,all.checked?draftCourse.units.map(u=>u.number):[]);refresh();};
  list.append(el('label',{class:'menu-all-units'},all,draftCourse.format==='portfolio'?'All sections':'All units'));
  for(const u of draftCourse.units){
   const input=el('input',{type:'checkbox','data-unit':u.number,'aria-label':`${draftCourse.format==='portfolio'?'Section':'Unit'} ${u.number}: ${u.title}`,onchange:e=>{const selected=chosen();selections.set(draftCourse.id,e.target.checked?[...selected,u.number].sort((a,b)=>a-b):selected.filter(n=>n!==u.number));refresh();}});
   list.append(el('label',{class:'menu-unit-option'},input,el('span',{class:'unit-index'},String(u.number)),el('span',{},u.title)));
  }
  details.append(list);
  const switchButton=button('Switch course',()=>{pickerExpanded=!pickerExpanded;picker.hidden=!pickerExpanded;switchButton.setAttribute('aria-expanded',String(pickerExpanded));if(pickerExpanded)select.focus({preventScroll:true});},{class:'switch-course','aria-expanded':pickerExpanded});
  const picker=el('div',{class:'menu-course-picker',hidden:!pickerExpanded},el('label',{for:'menu-course',class:'context-label'},'Choose a course'),select);
  context.replaceChildren(el('div',{class:'menu-course-field'},el('div',{},el('span',{class:'context-label'},'Current course'),el('strong',{class:'current-course'},draftCourse.name)),switchButton),picker,details,empty);
  refresh();
 }
 const activities=[['study','book','Study','Guides, flashcards, and written practice.'],['practice','practice','Practice','Focus on a topic or revisit missed questions.'],['dive','dive','Dive','Play solo or race friends in a live room.']];
 for(const [id,glyph,title,description] of activities){
  const route=button('',()=>onNavigate(id,draftCourse.id,[...chosen()]),{class:`activity-route route-${id}`,'aria-label':title});
  route.append(el('span',{class:'activity-icon'},icon(glyph)),el('span',{class:'activity-copy'},el('strong',{},title),el('small',{},description)));routes.append(route);
 }
 const session=active?el('section',{class:'menu-session','aria-label':'Current dive'},button('',()=>dialog.close(),{class:'resume-session',autofocus:true,'aria-label':'Resume dive'}),el('p',{},`Changing activity ends this dive. Answered questions are saved.${active.timed?' The timer keeps running.':''}`)):null;
 if(session){session.querySelector('button').append(el('span',{class:'resume-mark','aria-hidden':true},'▶'),el('span',{},el('strong',{},'Resume dive'),el('small',{},`${active.course} · Question ${active.question} · ${active.points} points`)));}
 const utilities=el('div',{class:'menu-utilities','aria-label':'Tools'},...[
  ['collection','collection','Krill collection'],['settings','gear','Settings'],['help','help','How to play']
 ].map(([action,glyph,label])=>{const b=button('',()=>onUtility(action),{'aria-label':label});b.append(icon(glyph),el('span',{},label));return b;}));
 const footer=el('footer',{class:'menu-footer'},button('',onSurface,{class:'surface-link','aria-label':'Return to surface'}));
 footer.firstChild.append(icon('home'),el('span',{},'Return to surface'));
 container.replaceChildren(...[session,context,routes,utilities,footer].filter(Boolean));drawContext();
}
