export function bankTableView(data){
 if(!Array.isArray(data?.headers)||!Array.isArray(data.rows))return null;
 const figure=document.createElement('figure');figure.className='bank-table-figure';
 if(data.caption){const caption=document.createElement('figcaption');caption.textContent=data.caption;figure.append(caption);}
 const scroll=document.createElement('div');scroll.className='table-scroll';const table=document.createElement('table');table.setAttribute('aria-label',data.alt||data.caption||'Question data table');
 const head=document.createElement('thead'),headRow=document.createElement('tr');for(const text of data.headers){const th=document.createElement('th');th.scope='col';th.textContent=text;headRow.append(th);}head.append(headRow);table.append(head);
 const body=document.createElement('tbody');for(const row of data.rows){const tr=document.createElement('tr');for(let i=0;i<data.headers.length;i++){const td=document.createElement('td');td.textContent=row[i]??'';tr.append(td);}body.append(tr);}table.append(body);scroll.append(table);figure.append(scroll);
 return figure;
}
export function bankPlotView(data){
 if(!Array.isArray(data?.series)||!data.series.length)return data?.alt?paragraph(data.alt):null;
 const xmin=Number(data.xRange?.[0]),xmax=Number(data.xRange?.[1]),ymin=Number(data.yRange?.[0]),ymax=Number(data.yRange?.[1]);
 if(![xmin,xmax,ymin,ymax].every(Number.isFinite)||xmax<=xmin||ymax<=ymin)return paragraph(data.alt||'Graph data unavailable.');
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 520 300');svg.setAttribute('role','img');svg.setAttribute('aria-label',data.alt||'Question graph');svg.style.cssText='display:block;width:100%;height:auto;background:#071423;border:1px solid #304a68;border-radius:12px';
 const add=(tag,attrs,text)=>{const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=text;svg.append(n);return n;};
 const x=v=>64+(v-xmin)/(xmax-xmin)*420,y=v=>254-(v-ymin)/(ymax-ymin)*210;
 for(let i=0;i<=4;i++){const xv=xmin+(xmax-xmin)*i/4,yv=ymin+(ymax-ymin)*i/4;add('line',{x1:x(xv),x2:x(xv),y1:30,y2:254,stroke:'#1d354c'});add('line',{x1:64,x2:484,y1:y(yv),y2:y(yv),stroke:'#1d354c'});add('text',{x:x(xv),y:276,fill:'#a2b8d3','text-anchor':'middle','font-size':11},String(Number(xv.toPrecision(3))));add('text',{x:56,y:y(yv)+4,fill:'#a2b8d3','text-anchor':'end','font-size':11},String(Number(yv.toPrecision(3))));}
 const colors=['#48dcec','#ffcf68','#ff7393','#9ef9bd','#c7a0ff'];
 data.series.forEach((series,i)=>{if(Array.isArray(series.points)&&series.points.length>1)add('polyline',{points:series.points.map(([a,b])=>`${x(a)},${y(b)}`).join(' '),fill:'none',stroke:colors[i%colors.length],'stroke-width':3});add('text',{x:72+(i%2)*215,y:18+Math.floor(i/2)*14,fill:colors[i%colors.length],'font-size':11},series.label||`Series ${i+1}`);});
 add('text',{x:274,y:296,fill:'#c3dcec','text-anchor':'middle','font-size':12},data.xLabel||'x');add('text',{x:66,y:32,fill:'#c3dcec','font-size':12},data.yLabel||'y');
 const figure=document.createElement('figure');figure.className='diagram-figure';figure.append(svg);if(data.alt){const caption=document.createElement('figcaption');caption.className='muted';caption.textContent=data.alt;figure.append(caption);}return figure;
}
export function bankMediaViews(media){
 return (Array.isArray(media)?media:[]).flatMap(item=>{
  if(!item?.src)return item?.alt?[paragraph(item.alt)]:[];
  let url;try{url=new URL(item.src,location.href);if(url.protocol!=='https:'&&url.origin!==location.origin)return [];}catch{return [];}
  const figure=document.createElement('figure');figure.className='bank-media';
  if(item.kind==='image'){const image=document.createElement('img');image.src=url.href;image.alt=item.alt||'';image.loading='lazy';figure.append(image);}
  else if(item.kind==='audio'){
   const audio=document.createElement('audio');audio.controls=true;audio.preload='none';audio.src=url.href;audio.setAttribute('aria-label',item.alt||'Question audio');
   const details=document.createElement('details'),summary=document.createElement('summary'),text=document.createElement('p');summary.textContent='Read transcript';text.textContent=item.transcript||item.alt||'Transcript unavailable.';details.append(summary,text);
   const unavailable=document.createElement('p');unavailable.className='media-error';unavailable.hidden=true;unavailable.setAttribute('role','status');unavailable.textContent='Audio could not be loaded. Use the transcript below.';
   audio.addEventListener('error',()=>{unavailable.hidden=false;if(item.transcript)details.open=true;});
   figure.append(audio,unavailable,details);
  }
  else if(item.kind==='video'){const video=document.createElement('video');video.controls=true;video.preload='none';video.src=url.href;video.setAttribute('aria-label',item.alt||'Question video');figure.append(video);}
  else return item?.alt?[paragraph(item.alt)]:[];
  if(item.caption){const caption=document.createElement('figcaption');caption.textContent=item.caption;figure.append(caption);}return [figure];
 });
}
function paragraph(text){const p=document.createElement('p');p.className='muted';p.textContent=text;return p;}
