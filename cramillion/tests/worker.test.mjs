import test from 'node:test';
import assert from 'node:assert/strict';
import worker,{Room} from '../worker/src/index.js';
import { createRoom, addPlayer, IDLE_MS } from '../lib/room-model.js';
import { CONTENT_VERSION } from '../content/catalog.js';
function harness(){const values=new Map(),storage={get:async k=>values.get(k),put:async(k,v)=>values.set(k,structuredClone(v)),setAlarm:async time=>values.set('alarm',time),deleteAll:async()=>values.clear()};let ready;const state={storage,blockConcurrencyWhile:fn=>{ready=fn();}};const room=new Room(state,{});return{room,values,ready};}
test('Worker rejects unapproved origins and production draft content before touching rooms',async()=>{
 assert.equal((await worker.fetch(new Request('https://worker/rooms',{method:'POST',headers:{Origin:'https://unapproved.example'}}),{ALLOWED_ORIGIN:'https://approved.example'})).status,403);
 const response=await worker.fetch(new Request('https://worker/rooms',{method:'POST',headers:{Origin:'https://approved.example'}}),{ALLOWED_ORIGIN:'https://approved.example',ALLOW_DRAFT_CONTENT:'false'});assert.equal(response.status,503);assert.match((await response.json()).error,/release gate/);
});
test('Durable room creation rejects invalid bodies and enforces create collisions',async()=>{
 const {room,ready}=harness();await ready;
 for(const text of ['null','[]','{broken',JSON.stringify({large:'x'.repeat(5000)})]){const response=await room.fetch(new Request('https://internal/create',{method:'POST',body:text}));assert.equal(response.status,400);}
 const data={code:'ABC234',courseId:'calc',units:[1],name:'Host',version:CONTENT_VERSION};
 const response=await room.fetch(new Request('https://internal/create',{method:'POST',body:JSON.stringify(data)}));assert.equal(response.status,201);const player=await response.json();assert.ok(player.token);assert.equal(player.code,'ABC234');
 assert.equal((await room.fetch(new Request('https://internal/create',{method:'POST',body:JSON.stringify(data)}))).status,409);
});
test('alarms end an overdue race, then delete room state and tokens after idle expiry',async()=>{
 const {room,values,ready}=harness();await ready;const now=Date.now();
 room.room=createRoom({code:'ABC234',courseId:'calc',units:[1],seed:'alarm',now});addPlayer(room.room,{id:'p',token:'secret',name:'Host',version:CONTENT_VERSION},now);room.room.status='racing';room.room.deadline=now-100;
 await room.alarm();assert.equal(room.room.status,'finished');assert.ok(values.get('alarm')>now);
 let closed=false;room.sockets.set({close:()=>{closed=true;}},'p');room.room.lastActivity=now-IDLE_MS-100;await room.alarm();assert.equal(room.room,null);assert.equal(values.size,0);assert.equal(closed,true);
});
