// Accessible SVG plots and physics visualizations shared by solo study and races.
export function diagramView(data){
 const ns='http://www.w3.org/2000/svg',figure=document.createElement('figure');figure.className='diagram-figure';
 const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 460 240');svg.setAttribute('role','img');svg.setAttribute('aria-label',data.description);svg.style.cssText='width:100%;max-width:600px;height:auto;display:block;margin:0 auto;background:#071423;border:1px solid #304a68';
 const add=(tag,attrs,text)=>{const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,String(v));if(text)n.textContent=text;svg.append(n);return n;};
 const [xmin,xmax]=data.xRange,[ymin,ymax]=data.yRange,x=v=>45+(v-xmin)/(xmax-xmin||1)*380,y=v=>200-(v-ymin)/(ymax-ymin||1)*165;
 for(let i=0;i<=4;i++){const xv=xmin+(xmax-xmin)*i/4,yv=ymin+(ymax-ymin)*i/4;add('line',{x1:x(xv),x2:x(xv),y1:35,y2:200,stroke:'#1d354c'});add('line',{x1:45,x2:425,y1:y(yv),y2:y(yv),stroke:'#1d354c'});add('text',{x:x(xv),y:218,fill:'#a2b8d3','text-anchor':'middle','font-size':11},String(Number(xv.toFixed(2))));add('text',{x:38,y:y(yv)+4,fill:'#a2b8d3','text-anchor':'end','font-size':11},String(Number(yv.toFixed(2))));}
 const points=data.points||[];const line=add('polyline',{points:points.map(([a,b])=>`${x(a)},${y(b)}`).join(' '),fill:'none',stroke:'#48dcec','stroke-width':3});
 add('text',{x:235,y:237,fill:'#c3dcec','text-anchor':'middle','font-size':12},data.xLabel||'x');add('text',{x:45,y:20,fill:'#c3dcec','font-size':12},data.yLabel||'y');figure.append(svg);
 if(data.motion&&points.length>1){
  const marker=add('circle',{cx:x(points[0][0]),cy:y(points[0][1]),r:8,fill:'#ffcf68',stroke:'#fff1bd','stroke-width':2});marker.setAttribute('aria-hidden','true');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;let playing=!reduced,start=0,raf=0;
  const controls=document.createElement('figcaption');controls.className='diagram-controls';const button=document.createElement('button');button.type='button';button.className='motion-toggle';button.textContent=playing?'Pause motion':'Play motion';button.setAttribute('aria-label',button.textContent);const label=document.createElement('span');label.textContent=data.motion.label;label.className='motion-description';controls.append(button,label);figure.append(controls);
  const duration=Math.max(500,Number(data.motion.durationMs)||2200),repeat=data.motion.repeat!==false;
  function frame(now){if(!playing)return;if(!figure.isConnected){playing=false;cancelAnimationFrame(raf);return;}if(!start)start=now;let progress=(now-start)/duration;if(!repeat&&progress>=1){progress=1;playing=false;button.textContent='Play motion';button.setAttribute('aria-label','Play motion');}else if(repeat)progress=progress%1;if(data.motion.easing==='accelerating')progress*=progress;
   const total=points.slice(1).reduce((sum,p,i)=>sum+Math.hypot(x(p[0])-x(points[i][0]),y(p[1])-y(points[i][1])),0),distance=total*progress;let walked=0,pos=points[0];
   for(let i=1;i<points.length;i++){const from=points[i-1],to=points[i],length=Math.hypot(x(to[0])-x(from[0]),y(to[1])-y(from[1]));if(walked+length>=distance){const f=length?(distance-walked)/length:0;pos=[from[0]+(to[0]-from[0])*f,from[1]+(to[1]-from[1])*f];break;}walked+=length;pos=to;}
   marker.setAttribute('cx',x(pos[0]));marker.setAttribute('cy',y(pos[1]));if(playing)raf=requestAnimationFrame(frame);
  }
  const toggle=()=>{playing=!playing;if(playing){start=0;button.textContent='Pause motion';button.setAttribute('aria-label','Pause motion');raf=requestAnimationFrame(frame);}else{cancelAnimationFrame(raf);button.textContent='Play motion';button.setAttribute('aria-label','Play motion');}};
  button.addEventListener('click',toggle);if(playing)raf=requestAnimationFrame(frame);
 }
 return figure;
}
