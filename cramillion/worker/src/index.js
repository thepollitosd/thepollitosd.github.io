import { CONTENT_VERSION } from '../../content/catalog.js';
import { createRoom,addPlayer,startRace,submitAnswer,publicState,IDLE_MS } from '../../lib/room-model.js';
import { LAUNCH_AT, launchOpen } from '../../lib/launch.js';

const json=(data,status=200)=>Response.json(data,{status});
async function body(request){
 if(Number(request.headers.get('content-length'))>4096)throw Error('Request too large.');
 if(!request.body)throw Error('Request body required.');
 const reader=request.body.getReader(),chunks=[];let size=0;
 while(true){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>4096){await reader.cancel();throw Error('Request too large.');}chunks.push(value);}
 const bytes=new Uint8Array(size);let offset=0;for(const chunk of chunks){bytes.set(chunk,offset);offset+=chunk.byteLength;}const value=JSON.parse(new TextDecoder().decode(bytes));if(!value||typeof value!=='object'||Array.isArray(value))throw Error('A JSON object is required.');return value;
}
function metric(env,event){try{env.METRICS?.writeDataPoint({blobs:[event],doubles:[1]});}catch{/* Metrics must never interrupt gameplay. */}}
const randomCode=()=>{const alphabet='ABCDEFGHJKLMNPQRSTUVWXYZ23456789';return Array.from(crypto.getRandomValues(new Uint8Array(6)),n=>alphabet[n%alphabet.length]).join('');};
export default {async fetch(request,env){
 const origin=request.headers.get('origin');
 const allowed=(env.ALLOWED_ORIGIN||'').split(',').map(s=>s.trim());
 const headers={'Access-Control-Allow-Origin':origin||allowed[0]||'','Access-Control-Allow-Methods':'POST, GET, OPTIONS','Access-Control-Allow-Headers':'Content-Type','Vary':'Origin','Cache-Control':'no-store'};
 if(!origin||!allowed.includes(origin))return json({error:'Origin not allowed.'},403);
 if(request.method==='OPTIONS')return new Response(null,{status:204,headers});
 const url=new URL(request.url);
 try{
  if(url.pathname==='/health')return new Response(JSON.stringify({ok:true,version:CONTENT_VERSION,launchAt:LAUNCH_AT}),{headers:{...headers,'Content-Type':'application/json'}});
  if(env.LOCAL_PREVIEW!=='true'&&!launchOpen())return new Response(JSON.stringify({error:'Cramillion opens December 13 at 4:30 PM PST.',launchAt:LAUNCH_AT}),{status:503,headers});
  if(request.method==='POST'){
   const ip=request.headers.get('CF-Connecting-IP')||'local';
   const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(ip)))).map(n=>n.toString(16).padStart(2,'0')).join('');
   const limiter=env.ROOMS.get(env.ROOMS.idFromName(`rate:${hash}`));
   const limited=await limiter.fetch(new Request('https://internal/rate',{method:'POST'}));
   if(!limited.ok)return new Response(JSON.stringify({error:'Too many room requests. Try again in a minute.'}),{status:429,headers});
  }
  let response;
  if(url.pathname==='/rooms'&&request.method==='POST'){
   const data=await body(request);
   if(data.version!==CONTENT_VERSION)throw Error('Content version mismatch. Refresh Cramillion.');
   for(let attempt=0;attempt<5;attempt++){
    const code=randomCode(),stub=env.ROOMS.get(env.ROOMS.idFromName(`room:${code}`));
    response=await stub.fetch(new Request('https://internal/create',{method:'POST',body:JSON.stringify({...data,code})}));
    if(response.status!==409)break;
   }
  }else{
   const match=url.pathname.match(/^\/rooms\/([A-HJ-NP-Z2-9]{6})\/(join|socket)$/);
   if(!match) return new Response(JSON.stringify({error:'Room route not found.'}),{status:404,headers});
   const stub=env.ROOMS.get(env.ROOMS.idFromName(`room:${match[1]}`));
   if(match[2]==='join'&&request.method==='POST')response=await stub.fetch(new Request('https://internal/join',{method:'POST',body:JSON.stringify(await body(request))}));
   else if(match[2]==='socket'&&request.method==='GET')response=await stub.fetch(new Request(`https://internal/socket?token=${encodeURIComponent(url.searchParams.get('token')||'')}`,request));
   else throw Error('Unsupported room request.');
  }
  if(response.status===101)return response;
  return new Response(response.body,{status:response.status,headers:{...headers,'Content-Type':'application/json'}});
 }catch(error){metric(env,'request_error');return new Response(JSON.stringify({error:error instanceof SyntaxError?'Invalid JSON.':error.message}),{status:400,headers:{...headers,'Content-Type':'application/json'}});}
}};

export class Room {
 constructor(state,env){this.state=state;this.env=env;this.room=null;this.sockets=new Map();this.rates=new Map();this.queue=Promise.resolve();state.blockConcurrencyWhile(async()=>{this.room=await state.storage.get('room')||null;if(this.room)for(const p of this.room.players)p.connected=false;});}
 serial(fn){const task=this.queue.then(fn);this.queue=task.catch(()=>{});return task;}
 async persist(){await this.state.storage.put('room',this.room);await this.state.storage.setAlarm(Math.min(this.room.lastActivity+IDLE_MS,this.room.status==='racing'?this.room.deadline:Infinity));}
 broadcast(){for(const [ws,id] of this.sockets)try{ws.send(JSON.stringify(publicState(this.room,id)));}catch{this.sockets.delete(ws);}}
 async fetch(request){return this.serial(async()=>{
  try{
   const url=new URL(request.url),now=Date.now();
   if(url.pathname==='/rate'){
    const rate=await this.state.storage.get('rate')||{start:now,count:0};
    if(now-rate.start>=60000){rate.start=now;rate.count=0;}rate.count++;
    await this.state.storage.put('rate',rate);await this.state.storage.setAlarm(now+IDLE_MS);return json({},rate.count>20?429:200);
   }
   if(this.room&&now-this.room.lastActivity>=IDLE_MS){await this.expire();}
   if(url.pathname==='/create'){
    if(this.room)return json({error:'Room code collision.'},409);
    const data=await body(request);const room=createRoom({...data,seed:crypto.randomUUID(),now});
    const p=addPlayer(room,{id:crypto.randomUUID(),token:crypto.randomUUID(),name:data.name,version:data.version},now);
    this.room=room;await this.persist();return json({code:room.code,token:p.token,version:CONTENT_VERSION},201);
   }
   if(!this.room)return json({error:'Room not found or expired.'},404);
   if(url.pathname==='/join'){
    const data=await body(request),p=addPlayer(this.room,{id:crypto.randomUUID(),token:crypto.randomUUID(),name:data.name,version:data.version},now);
    await this.persist();this.broadcast();return json({code:this.room.code,token:p.token,version:CONTENT_VERSION});
   }
   if(url.pathname==='/socket'){
    const token=url.searchParams.get('token'),player=this.room.players.find(p=>p.token===token);
    if(!player)return json({error:'Invalid reconnect token.'},403);
    if(request.headers.get('Upgrade')?.toLowerCase()!=='websocket')return json({error:'WebSocket required.'},426);
    const pair=new WebSocketPair(),client=pair[0],server=pair[1];server.accept();
    for(const [ws,id] of this.sockets)if(id===player.id){this.sockets.delete(ws);ws.close(1000,'Reconnected elsewhere');}
    this.sockets.set(server,player.id);player.connected=true;this.room.lastActivity=now;
    if(this.room.status==='racing'&&now>=this.room.deadline)this.room.status='finished';
    server.addEventListener('message',event=>{this.serial(()=>this.message(server,player.id,event.data)).catch(()=>{server.close(1011,'Room unavailable');});});
    server.addEventListener('close',()=>{this.serial(async()=>{this.sockets.delete(server);if(this.room&&!Array.from(this.sockets.values()).includes(player.id)){player.connected=false;if(this.room.status==='lobby'&&player.host){const successor=this.room.players.find(p=>p.connected);if(successor){player.host=false;successor.host=true;}}await this.persist();this.broadcast();}});});
    await this.persist();this.broadcast();metric(this.env,'socket_connected');return new Response(null,{status:101,webSocket:client});
   }
   return json({error:'Not found.'},404);
  }catch(error){return json({error:error instanceof SyntaxError?'Invalid JSON.':error.message},400);}
 });}
 async message(ws,id,raw){
  if(!this.room)return;
  const now=Date.now(),rate=this.rates.get(id)||{start:now,count:0};if(now-rate.start>10000){rate.start=now;rate.count=0;}rate.count++;this.rates.set(id,rate);
  if(typeof raw!=='string'||raw.length>2048||rate.count>30){ws.close(1008,'Message limit exceeded');return;}
  try{
   if(now-this.room.lastActivity>=IDLE_MS){await this.expire();return;}
   const data=JSON.parse(raw);if(!data||typeof data!=='object'||Array.isArray(data))throw Error('A message object is required.');
   if(data.type==='ping'){ws.send(JSON.stringify({type:'pong'}));return;}
   if(data.type==='start')startRace(this.room,id,now);
   else if(data.type==='answer'){const accepted=submitAnswer(this.room,id,data,now);ws.send(JSON.stringify({type:'accepted',...accepted}));}
   else throw Error('Unknown message type.');
   await this.persist();this.broadcast();
  }catch(error){metric(this.env,'message_error');ws.send(JSON.stringify({type:'error',message:error instanceof SyntaxError?'Invalid message.':error.message}));}
 }
 async expire(){for(const ws of this.sockets.keys())ws.close(1000,'Room expired');this.sockets.clear();this.rates.clear();this.room=null;await this.state.storage.deleteAll();}
 async alarm(){return this.serial(async()=>{if(!this.room){await this.state.storage.deleteAll();return;}const now=Date.now();if(now-this.room.lastActivity>=IDLE_MS){await this.expire();return;}if(this.room.status==='racing'&&now>=this.room.deadline){this.room.status='finished';this.broadcast();}await this.persist();});}
}
