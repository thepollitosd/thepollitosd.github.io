import { CONTENT_VERSION, getCourse } from '../content/catalog.js';
import { grade, publicQuestion } from './grading.js';
export const RACE_MS=600000, IDLE_MS=1800000;
export function validateSelection(courseId, units) {
 const c=getCourse(courseId);
 if(!c||!Array.isArray(units)||!units.length||units.length>c.units.length||new Set(units).size!==units.length||units.some(n=>!Number.isInteger(n)||n<1||n>c.units.length))throw Error('Choose valid course units.');
 if(c.raceEnabled===false)throw Error('Live races are not available for this course.');
}
export function validateName(name) {
 if(typeof name!=='string'||!name.trim()||name.trim().length>20||/[\u0000-\u001f\u007f]/.test(name))throw Error('Use a nickname of 1–20 visible characters.');
 return name.trim();
}
export function createRoom({code,courseId,units,seed,questions,now=Date.now()}) {
 validateSelection(courseId,units);
 if(!Array.isArray(questions)||questions.length<10)throw Error('The updated question bank could not fill this race.');
 const raceQuestions=questions.slice(0,10).map(q=>{
  if(!q.choices)return q;
  // Fixed question records commonly use choice id "0" as the correct key.
  // Give race choices independent opaque IDs so that convention cannot be
  // exploited by submitting a known ID without reading the question.
  const ids=new Map(q.choices.map(choice=>[choice.id,crypto.randomUUID()]));
  return {...q,choices:q.choices.map(choice=>({...choice,id:ids.get(choice.id)})),answer:{...q.answer,value:ids.get(q.answer.value)}};
 });
 if(questions.length!==10)throw Error('Not enough questions for this selection.');
 return {code,courseId,units,version:CONTENT_VERSION,seed,questions:raceQuestions,players:[],status:'lobby',lastActivity:now,deadline:null};
}
export function addPlayer(room,{id,token,name,version},now=Date.now()) {
 if(version!==room.version)throw Error('Content version mismatch. Refresh Cramillion before joining.');
 if(room.status!=='lobby')throw Error('This race has already started.');
 if(room.players.length>=20)throw Error('This room is full (20 players).');
 name=validateName(name);
 if(room.players.some(p=>p.name.toLowerCase()===name.toLowerCase()))throw Error('That nickname is already in this room.');
 const player={id,token,name,host:!room.players.length,correct:0,answered:[],connected:false};
 room.players.push(player);room.lastActivity=now;return player;
}
export function startRace(room,playerId,now=Date.now()) {
 if(room.status!=='lobby'||!room.players.some(p=>p.id===playerId&&p.host))throw Error('Only the host can start a waiting race.');
 if(room.players.filter(p=>p.connected).length<2)throw Error('At least two connected players are needed.');
 room.status='racing';room.deadline=now+RACE_MS;room.lastActivity=now;
}
export function submitAnswer(room,playerId,{index,answer},now=Date.now()) {
 if(room.status!=='racing')throw Error('The race is not accepting answers.');
 if(now>=room.deadline){room.status='finished';return {expired:true};}
 const p=room.players.find(p=>p.id===playerId);
 if(!p||!Number.isInteger(index)||index<0||index>=10||typeof answer!=='string'||answer.length>200)throw Error('Invalid answer submission.');
 if(p.answered.includes(index))throw Error('An answer for this question has already been submitted.');
 if(index!==p.answered.length)throw Error('Answer questions in order.');
 const q=room.questions[index];
 if(!answer.trim())throw Error('Enter an answer first.');
 if(q.choices&&!q.choices.some(c=>c.id===answer))throw Error('Choose one of the available answers.');
 const result=grade(q,answer);p.answered.push(index);p.correct+=Number(result.correct);room.lastActivity=now;
 if(room.players.every(p=>p.answered.length===10))room.status='finished';
 // No explanation or answer key leaves the server before the race ends.
 return {accepted:true,index};
}
export function publicState(room,playerId) {
 const self=room.players.find(p=>p.id===playerId);
 return {type:'state',code:room.code,courseId:room.courseId,units:room.units,version:room.version,status:room.status,deadline:room.deadline,selfId:playerId,answered:self?.answered.length||0,
 players:room.players.map(({id,name,host,correct,answered,connected})=>({id,name,host,depth:correct*1000,answered:answered.length,connected})),
 ...(room.status!=='lobby'?{questions:room.questions.map(publicQuestion)}:{}),
 ...(room.status==='finished'?{solutions:room.questions.map(q=>({id:q.id,explanation:q.explanation,answer:q.answer}))}:{})};
}
