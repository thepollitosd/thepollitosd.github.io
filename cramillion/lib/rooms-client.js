import { config } from '../config.js';
import { CONTENT_VERSION } from '../content/catalog.js';
import { diagramView } from './diagrams.js';
import { bankTableView, bankPlotView, bankMediaViews } from './question-visuals.js';
import {richText,solutionView} from './presentation.js';
import {createMathInput} from './math-input.js';
let socket=null,retryTimer=null,heartbeat=null,active=false,credentials=null,renderState=null,lastState=null,pendingAnswer=false,retries=0;
const SESSION_KEY='cramillion-live-room';
function sessionRead(){try{return JSON.parse(sessionStorage.getItem(SESSION_KEY));}catch{return null;}}
function sessionWrite(value){try{value?sessionStorage.setItem(SESSION_KEY,JSON.stringify(value)):sessionStorage.removeItem(SESSION_KEY);}catch{/* Reconnect still works until navigation. */}}
export function leaveRoom(){active=false;clearTimeout(retryTimer);clearInterval(heartbeat);if(socket){socket.onclose=null;socket.close();socket=null;}renderState=null;lastState=null;pendingAnswer=false;}
export function mountRooms({main,el,button,course,units,back,notify,onDepth}){
 leaveRoom();active=true;credentials=sessionRead();
 const heading=el('h1',{},'Live dive race'),container=el('section',{class:'panel'}),status=el('p',{'aria-live':'polite',class:'muted'});
 const exit=()=>{leaveRoom();back();};
 main.replaceChildren(button('← Back to modes',exit,{class:'back'}),heading,container,status);main.focus();
 const message=text=>{status.textContent=text;};
 let origin=config.multiplayerOrigin;
 if(origin){try{const url=new URL(origin);if(url.protocol!=='https:'&&!(url.protocol==='http:'&&['localhost','127.0.0.1'].includes(url.hostname)))throw Error();origin=url.origin;}catch{origin='';}}
 if(!origin){container.append(el('h2',{},'Your friends. The same ocean.'),el('p',{},'Create a room, share its code, and race through ten questions. Correct answers earn depth; speed never adds points.'),el('p',{class:'preview'},'Live rooms are not connected in this preview. Solo study and games are ready to try.'));return;}
 async function request(path,data){const response=await fetch(`${origin}${path}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),signal:AbortSignal.timeout(15000)});const result=await response.json();if(!response.ok)throw Error(result.error||'Room request failed.');return result;}
 function send(data){if(socket?.readyState!==WebSocket.OPEN){message('Connection interrupted. Reconnecting…');return false;}socket.send(JSON.stringify(data));return true;}
 function connect(){
  if(!active||!credentials)return;
  clearTimeout(retryTimer);clearInterval(heartbeat);
  if(socket){socket.onclose=null;socket.close();}
  message(retries?'Reconnecting to your race…':'Connecting to the room…');
  const url=new URL(`${origin}/rooms/${credentials.code}/socket`);url.protocol=url.protocol==='https:'?'wss:':'ws:';url.searchParams.set('token',credentials.token);
  socket=new WebSocket(url);
  socket.onopen=()=>{retries=0;pendingAnswer=false;message('Connected.');heartbeat=setInterval(()=>send({type:'ping'}),20000);};
  socket.onmessage=event=>{
   let data;try{data=JSON.parse(event.data);}catch{return;}
   if(data.type==='error'){pendingAnswer=false;message(data.message);if(lastState)renderState(lastState);return;}
   if(data.type==='accepted'){pendingAnswer=false;return;}
   if(data.type==='state'){lastState=data;renderState(data);}
  };
  socket.onerror=()=>message('Cannot connect to the live server. Your solo progress is safe.');
  socket.onclose=event=>{clearInterval(heartbeat);if(!active)return;if(event.reason==='Reconnected elsewhere'){message('This player reconnected in another tab.');return;}if(event.reason==='Room expired'){sessionWrite(null);credentials=null;message('Room expired. Create a new room to play again.');entry();return;}if(++retries>5){message('Could not reconnect. The room may have expired. Try resuming or create a new room.');entry();return;}message('Connection lost. Reconnecting…');retryTimer=setTimeout(connect,Math.min(10000,1000*2**retries));};
 }
 function entry(){
  container.replaceChildren(el('h2',{},'Race the same questions'),el('p',{},'2–20 players · 10 questions · 10-minute limit. Accuracy earns depth. Equal scores tie.'));
  const name=el('input',{'aria-label':'Nickname',maxlength:20,placeholder:'Your nickname',autocomplete:'off'}),code=el('input',{'aria-label':'Room code',maxlength:6,placeholder:'ABC234',autocomplete:'off',autocapitalize:'characters'});
  const create=button('Create room',()=>enter(false),{class:'primary'}),join=button('Join room',()=>enter(true));
  async function enter(joining){
   if(!name.value.trim()){name.focus();message('Enter a nickname first.');return;}
   const roomCode=code.value.trim().toUpperCase();if(joining&&!/^[A-HJ-NP-Z2-9]{6}$/.test(roomCode)){code.focus();message('Enter a six-character room code.');return;}
   create.disabled=join.disabled=true;message(joining?'Joining room…':'Creating room…');
   try{const result=await request(joining?`/rooms/${roomCode}/join`:'/rooms',{name:name.value.trim(),courseId:course.id,units,version:CONTENT_VERSION});if(!active)return;credentials={code:result.code,token:result.token};sessionWrite(credentials);connect();}catch(error){message(error.name==='TimeoutError'?'The room server took too long. Try again.':error.message);}finally{create.disabled=join.disabled=false;}
  }
  container.append(el('div',{class:'room-actions'},el('label',{},el('span',{},'Nickname'),name),create,el('label',{},el('span',{},'Room code'),code),join));
  if(credentials)container.append(button(`Resume ${credentials.code}`,connect,{class:'compact'}));
 }
 renderState=state=>{
  if(!active)return;
  if(state.version!==CONTENT_VERSION){message('Content version mismatch. Refresh this page.');return;}
  const oldPanel=container.querySelector('.question-panel'),oldIndex=oldPanel?Number(oldPanel.dataset.index):-1,oldFocus=document.activeElement;
  const oldInput=container.querySelector('input[aria-label="Race answer"]');
  const draft=oldInput?{value:oldInput.value,index:Number(oldInput.dataset.index),focused:document.activeElement===oldInput,start:oldInput.selectionStart,end:oldInput.selectionEnd}:null;
  const me=state.players.find(p=>p.id===state.selfId);onDepth(me?.depth||0);
  const title=el('div',{class:'row between'},el('div',{},el('small',{},state.status==='lobby'?'Share this room code':'Race room'),el('div',{class:'room-code'},state.code)),el('small',{},`${state.players.length}/20 players`));
  const racers=el('div',{},[...state.players].sort((a,b)=>b.depth-a.depth).map(p=>el('div',{class:'racer'},el('span',{class:'racer-name',title:p.name},`${p.name}${p.id===state.selfId?' (you)':''}${p.connected?'':' · offline'}`),el('div',{class:'track','aria-hidden':true},el('span',{style:`width:${p.depth/100}%`})),el('span',{},`${p.depth}m`))));
  container.replaceChildren(title,racers);
  if(state.status==='lobby'){
   container.append(el('p',{class:'muted'},'Everyone answers at their own pace. Explanations appear when the race ends.'));
   if(me?.host)container.append(button('Start race',()=>send({type:'start'}),{class:'primary',disabled:state.players.filter(p=>p.connected).length<2}));else container.append(el('p',{},'Waiting for the host to start…'));
   return;
  }
  if(state.status==='finished'){
   const best=Math.max(...state.players.map(p=>p.depth)),winners=state.players.filter(p=>p.depth===best);
   container.append(el('h2',{},winners.length>1?'A shared finish!':`${winners[0].name} wins!`),el('p',{},'Race results do not change your solo practice record.'),el('h3',{},'Worked answers'),...state.questions.map((q,i)=>el('details',{class:'review-item'},el('summary',{},richText(q.prompt,{math:q.courseId!=='apush'})),solutionView({...q,...state.solutions[i]}))),button('Leave room',()=>{sessionWrite(null);exit();}));return;
  }
  const remaining=Math.max(0,Math.ceil((state.deadline-Date.now())/60000));container.append(el('p',{class:'muted'},`Up to ${remaining} minutes left · ${state.answered}/10 answered`));
  if(state.answered>=10){container.append(el('p',{},'Your dive is complete. Waiting for the other racers or the time limit.'));return;}
  if(oldPanel&&oldIndex===state.answered){container.append(oldPanel);if(!pendingAnswer)for(const n of oldPanel.querySelectorAll('input,button'))n.disabled=false;if(oldPanel.contains(oldFocus))oldFocus.focus({preventScroll:true});return;}
  const q=state.questions[state.answered],answerPanel=el('section',{class:'question-panel','data-index':state.answered},el('h2',{class:'question'},richText(q.prompt,{math:q.courseId!=='apush'})));
  if(q.diagram)answerPanel.append(diagramView(q.diagram));
  if(q.plot)answerPanel.append(bankPlotView(q.plot));if(q.table)answerPanel.append(bankTableView(q.table));answerPanel.append(...bankMediaViews(q.media));
  if(q.stimulus)answerPanel.append(el('blockquote',{},q.stimulus),el('p',{class:'source'},q.source?el('a',{href:q.source.url,target:'_blank',rel:'noopener'},q.source.title):'Original practice text'));
  function answer(raw){if(pendingAnswer||!String(raw).trim())return;pendingAnswer=send({type:'answer',index:state.answered,answer:String(raw)});if(pendingAnswer)for(const n of answerPanel.querySelectorAll('button,input'))n.disabled=true;}
  if(q.choices)answerPanel.append(el('div',{class:'choices'},q.choices.map(c=>button(c.label,()=>answer(c.id)))));
  else{const editor=createMathInput({question:q,onSubmit:answer,label:'Race answer',submitLabel:'Submit answer'});answerPanel.append(editor.element);}
  container.append(answerPanel);
  if(pendingAnswer)for(const n of answerPanel.querySelectorAll('button,input'))n.disabled=true;
  if(draft?.index===state.answered&&draft.focused){const input=answerPanel.querySelector('input');input?.focus();input?.setSelectionRange(draft.start,draft.end);}
 };
 entry();
}
