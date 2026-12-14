// Solo question prompts come from the Worker; answer tickets never leave the Worker-readable encrypted format.
export function createQuestionBankClient(origin,version){
 let socket=null,connecting=null,nextId=1,closed=false;const pending=new Map();
 function settle(id,error,data){const item=pending.get(id);if(!item)return;pending.delete(id);clearTimeout(item.timer);error?item.reject(error):item.resolve(data);}
 function connect(){
  if(closed)throw Error('This dive has ended.');
  if(socket?.readyState===WebSocket.OPEN)return Promise.resolve(socket);
  if(connecting)return connecting;
  connecting=new Promise((resolve,reject)=>{
   const url=new URL('/bank/grade-socket',origin);url.protocol=url.protocol==='https:'?'wss:':'ws:';
   const ws=new WebSocket(url);socket=ws;let settled=false;
   ws.addEventListener('open',()=>{settled=true;resolve(ws);});
   ws.addEventListener('message',event=>{
    let data;try{data=JSON.parse(event.data);}catch{return;}
    if(data.type==='graded'||data.type==='revealed')settle(data.requestId,null,data);
    else if(data.type==='error'&&data.requestId)settle(data.requestId,Error(data.message||'The server could not process that response.'));
   });
   ws.addEventListener('error',()=>{if(!settled){settled=true;reject(Error('Cannot connect to the question grader.'));}});
   ws.addEventListener('close',()=>{
    if(!settled){settled=true;reject(Error('Cannot connect to the question grader.'));}
    for(const id of pending.keys())settle(id,Error('The grading connection closed. Retry your answer.'));
    if(socket===ws)socket=null;connecting=null;
   });
  }).finally(()=>{if(socket?.readyState!==WebSocket.OPEN)connecting=null;});
  return connecting;
 }
 function message(type,q,answer){
  return connect().then(ws=>new Promise((resolve,reject)=>{
   const requestId=`q${nextId++}`,timer=setTimeout(()=>settle(requestId,Error('The grader took too long to respond.')),15000);
   pending.set(requestId,{resolve,reject,timer});
   try{ws.send(JSON.stringify({type,requestId,id:q.id,ticket:q.ticket,...(answer!==undefined?{answer:String(answer)}:{})}));}
   catch(error){settle(requestId,error);}
  }));
 }
 async function batch({courseId,units,topic='',count=7,excludeIds=[],questionIds=[],seed,type='mcq'}){
  const response=await fetch(`${origin}/bank/sessions`,{method:'POST',headers:{'Content-Type':'application/json'},cache:'no-store',signal:AbortSignal.timeout(20000),body:JSON.stringify({version,courseId,units,topic,count,excludeIds,questionIds,seed,type})});
  let data;try{data=await response.json();}catch{throw Error('The question server returned an invalid response.');}
  if(!response.ok)throw Error(data.error||'The question bank is unavailable.');
  if(data.version!==version||!Array.isArray(data.questions))throw Error('The question set version does not match this Cramillion page. Refresh and retry.');
  return data.questions;
 }
 return {batch,grade:(q,answer)=>message('answer',q,answer),reveal:q=>message('reveal',q),close(){closed=true;connecting=null;if(socket){socket.close(1000,'Dive finished');socket=null;}for(const id of pending.keys())settle(id,Error('Dive finished.'));}};
}
