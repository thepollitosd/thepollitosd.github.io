import { drawKrill } from './ocean.js';
import { boatStyles } from './progress.js';
// Mathillion's original continuous ocean, boat, clouds, fish, kelp and depth zones.
export function createOcean(canvas,getState){
 const c=canvas.getContext('2d');let W=0,H=0,depthAnim=0,last=0,reduced=false,phase='home',descent=null,wasHome=true,returning=false,fishClock=0,surfaceRatio=.59,surfaceFrom=.59,surfaceTo=.59,surfaceStarted=0;
 const S={score:0},profile={skin:'classic',accessory:'none'},Q=[];const selectedLength=Infinity;
 const fmt=n=>Math.round(n).toLocaleString();
 function resize(){let scale=innerWidth<600?2:3;W=canvas.width=Math.ceil(innerWidth/scale);H=canvas.height=Math.ceil(innerHeight/scale);c.imageSmoothingEnabled=false}
 window.addEventListener('resize',resize);resize();
const rand=n=>{let a=Math.sin(n*127.1+311.7)*43758.5453;return a-Math.floor(a)};
function rect(x,y,w,h,color){c.fillStyle=color;c.fillRect(Math.round(x),Math.round(y),Math.round(w),Math.round(h))}
function sprite(x,y,rows,palette,scale=1,flip=false){rows.forEach((row,j)=>[...row].forEach((v,i)=>{if(palette[v])rect(x+(flip?row.length-1-i:i)*scale,y+j*scale,scale,scale,palette[v])}))}
// Hand-authored pixel sprites; all art is rendered at the native canvas resolution.
const boat=['...................rr...........','................rrrrr...........','.................rrrr...........','...................k............','...................k............','..............kkkkkkkk..........','..............kwwkwkkk..........','..............kwwkwkkk..........','.........k....kkkkkkkk..k.......','......kkkkkkkkkkkkkkkkkkkkkk....','..kkkkkkkkkkkkkkkkkkkkkkkkkkkkk.','...bbbbbbbbbbbbbbbbbbbbbbbbbbb..','....kkkkkkkkkkkkkkkkkkkkkkkkk...','.....kkkkkkkkkkkkkkkkkkkkkk.....','........kkkkkkkkkkkkkkkk........'],bp={k:'#102331',b:'#365a6b',w:'#8ab8c8',r:'#f75a86'};
const fish=[".....ddd........", "...ddmmmmdd....d", "..dmmmmmmmmdd.dd", ".dmkhmmmmmmmddd.", "..dmmmmmmmmdd.dd", "...ddmmmmdd....d", ".....ddd........"];
const fishTailFold=['.....ddd........','...ddmmmmdd.....','..dmmmmmmmmdd.d.','.dmkhmmmmmmmdddd','..dmmmmmmmmdd.d.','...ddmmmmdd.....','.....ddd........'];
const fishPal={d:'#071e32',m:'#10364b',h:'#24516a',k:'#061421'};
function pixelCloud(x,y,scale,variant){const rows=['..........hhhhhh................','........hhhhhhhhhh..............','......hhhhhhhhhhhhhh............','....hhhhhhhhhhhhhhhhhh..........','...hhhhhhhhhhhhhhhhhhhh..hhh....','..hhhhhhhhhhhhhhhhhhhhhhhhhhh...','.hhhhhhhhhhhhhhhhhhhhhhhhhhhhh..','sssshhhhhhhhhsssshhhhhhhhhhhsss.','ssssssssssssssssssssssssssssssss','..sssssssssssssssssssssssssss...'];sprite(x,y,rows,{h:variant?'#dceff4':'#f7faf6',s:variant?'#a8cedd':'#c4dce5'},scale)}
function shipAt(x,y,t,styleId='classic'){let bob=Math.round(Math.sin(t/770)*.8),style=boatStyles.find(s=>s.id===styleId)||boatStyles[0],colors={...bp,b:style.color,r:style.accent};sprite(x-16,y-13+bob,boat,colors,1);let flag=Math.sin(t/180)>0;rect(x+3,y-13+bob,1,4,'#102331');rect(x-1,y-13+bob,4,2,style.accent);if(flag)rect(x-3,y-12+bob,2,1,'#fff0c2');for(let j=0;j<4;j++){let a=(t/700+j/4)%1;rect(x-17-a*16,y+2+j%2,4+a*5,1,`rgba(166,221,238,${.34*(1-a)})`)}}
function worldFish(t,surface){for(let i=0;i<19;i++){let layer=i%3,dir=i%2?1:-1,speed=.004+layer*.003,span=W+50,x=((rand(i+50)*span+t*speed*dir)%span+span)%span-25;const fishDepth=(i+1)*H*.22+rand(i+100)*H*.12;let y=surface+fishDepth-depthAnim*.16+Math.sin(t/900+i*2)*2;if(y<-16||y>H+16)continue;let sc=layer===2?1.5:1;c.save();c.globalAlpha=(.24+layer*.20)*Math.max(.05,1-depthAnim/14000);sprite(x,y,Math.sin(t/130+i)>0?fish:fishTailFold,fishPal,sc,dir>0);c.restore()}}
function kelp(t){let fade=Math.max(0,1-depthAnim/3500);if(!fade)return;for(let k=0;k<10;k++){let x=rand(k+990)*W,y=H+8,ht=H*(.12+rand(k+880)*.24),col=k%2?'#08283b':'#10394b';c.save();c.globalAlpha=fade*(k%2?.65:.32);for(let a=0;a<ht;a+=2){let xx=x+Math.sin(a*.07+k+t*.0008)*a*.08;rect(xx,y-a,2,2,col);if(a%10===0){for(let b=0;b<8;b++){let side=(a/10+k)%2?1:-1;rect(xx+side*b,y-a-b*.65,2,2,col)}}}c.restore()}}
function frame(t){
 const state=getState();const home=state.home===true;phase=home?'home':'game';S.score=state.depth/10;profile.skin=state.skin;profile.accessory=state.accessory||'none';reduced=state.reduced;descent=reduced?null:state.descent;if(reduced)t=0;
 const delta=Math.min(40,t-last||16);last=t;
 if(home!==wasHome){surfaceFrom=surfaceRatio;surfaceTo=home?.59:.29;surfaceStarted=t;if(wasHome&&!home)returning=false;if(!wasHome&&home)returning=true;wasHome=home;}
 const surfaceProgress=reduced?1:Math.min(1,Math.max(0,(t-surfaceStarted)/850));surfaceRatio=surfaceFrom+(surfaceTo-surfaceFrom)*(surfaceProgress*surfaceProgress*(3-2*surfaceProgress));if(surfaceProgress>=1)surfaceRatio=surfaceTo;
 if(!returning&&!reduced)fishClock+=delta;
 if(home&&depthAnim<1)returning=false;
 const target=phase==='home'?0:S.score*10;
 if(descent){const u=Math.min(1,(t-descent.start)/descent.duration);const ease=u<.5?2*u*u:1-Math.pow(-2*u+2,2)/2;depthAnim=descent.from+(descent.to-descent.from)*ease;const label=document.getElementById('descent-depth');if(label)label.textContent=fmt(Math.round(depthAnim));}
 else depthAnim+=(target-depthAnim)*(reduced?1:Math.min(1,delta/650));
 // The ocean is a continuous world: as depth increases, the entire surface travels UP.
 // At zero depth the horizon sits at 43% of the viewport; by 1,000 m it has left view.
 const surface=H*surfaceRatio-depthAnim*.16;
 const waveY=x=>surface+Math.round(1.25*Math.sin(x*.055+(reduced?0:t*.0011))+.55*Math.sin(x*.16-(reduced?0:t*.0008)));
 // Draw sky first, never over the ocean. The water is a pixel-column mask from the wave downward.
 let sky=c.createLinearGradient(0,0,0,H);sky.addColorStop(0,'#72bed9');sky.addColorStop(.42,'#b5e2eb');sky.addColorStop(1,'#d9eff0');c.fillStyle=sky;c.fillRect(0,0,W,H);
 if(surface>0){
   const tm=reduced?0:t,sunY=surface-H*.20,sx=W*.82;
   let halo=c.createRadialGradient(sx,sunY,5,sx,sunY,36);halo.addColorStop(0,'#fff3b18a');halo.addColorStop(1,'#fff3b100');c.fillStyle=halo;c.fillRect(sx-36,sunY-36,72,72);
   for(let sy=-15;sy<=15;sy++){let sw=Math.floor(Math.sqrt(16*16-sy*sy));rect(sx-sw,sunY+sy,2*sw,1,sy>7?'#e7ca84':'#f8e5a2')}
   for(let i=0;i<9;i++){let sc=i%3===0?2:1,span=W+90,x=((rand(i+5)*span+tm*.001*(i%2?1:-1))%span+span)%span-45,y=surface-H*.52+rand(i+50)*H*.45;pixelCloud(x,y,sc,i%3===0)}

 }
 // The underwater gradient begins AT the wave line, not at screen top.
 const p=Math.min(1,depthAnim/11000),deep=[Math.round(29-24*p),Math.round(89-74*p),Math.round(128-105*p)];
 let ocean=c.createLinearGradient(0,Math.max(-H,surface),0,H);
 ocean.addColorStop(0,`rgb(${deep.join(',')})`);ocean.addColorStop(1,`rgb(${Math.round(7-5*p)},${Math.round(28-20*p)},${Math.round(47-32*p)})`);
 for(let x=0;x<W;x+=2){const y=waveY(x);if(y>=H)continue;c.fillStyle=ocean;c.fillRect(x,Math.max(0,y),2,H-Math.max(0,y));if(y>=0){rect(x,y,2,1,'#6db4cd');if(Math.sin(x*.19+t*.001)>0.5)rect(x,y+2,2,1,'#5795b5')}}
 // Depth-darkening overlay only under the surface.
 c.save();c.beginPath();c.moveTo(0,Math.max(0,waveY(0)));for(let x=0;x<=W;x+=2)c.lineTo(x,Math.max(0,waveY(x)));c.lineTo(W,H);c.lineTo(0,H);c.closePath();c.clip();if(depthAnim>0){const alpha=Math.min(.73,depthAnim/13000);c.fillStyle=`rgba(1,9,24,${alpha})`;for(let x=0;x<W;x+=3){let y=Math.max(0,waveY(x));c.fillRect(x,y,3,H-y)}}
 // Surface boat is anchored to the world and disappears above the camera as we descend.
 c.restore();if(surface>-25&&surface<H+30)shipAt(W*.29,waveY(W*.29),reduced?0:t,state.boat);c.save();c.beginPath();c.moveTo(0,Math.max(0,waveY(0)));for(let x=0;x<=W;x+=2)c.lineTo(x,Math.max(0,waveY(x)));c.lineTo(W,H);c.lineTo(0,H);c.closePath();c.clip();
 const minWater=Math.max(0,Math.ceil(surface+5));
 drawOceanDetails(t,minWater,surface);
 if(depthAnim<2000&&minWater<H){c.save();let light=Math.max(0,1-depthAnim/2000);for(let j=0;j<7;j++){let x=W*(j/6)+Math.sin((reduced?0:t)/3500+j)*9;let beam=c.createLinearGradient(0,minWater,0,H);beam.addColorStop(0,`rgba(153,222,241,${.09*light})`);beam.addColorStop(1,'rgba(153,222,241,0)');c.fillStyle=beam;c.beginPath();c.moveTo(x,minWater);c.lineTo(x+4+j%3,minWater);c.lineTo(x+H*.3+18,H);c.lineTo(x+H*.3-12,H);c.fill()}c.restore()}

 if(minWater<H){
   for(let i=0;i<65;i++){let x=rand(i+200)*W,y=minWater+((rand(i+400)*(H-minWater)-(reduced?0:t*.002*(1+rand(i+600))+depthAnim*.105)+H*100)%(H-minWater));rect(x,y,1+(i%2),1,i%4?'#a9d6de22':'#a9d6de55')}
   worldFish(reduced?0:fishClock,surface);
 }
 kelp(reduced?0:t);
 if(!home){
   if(state.depthMarkers!==false)for(let i=-2;i<8;i++){let d=Math.floor(depthAnim/500)*500+i*500;if(d<0||(selectedLength!==Infinity&&d>Q.length*1000))continue;let y=surface+d*.16;if(y<0||y>H)continue;rect(W-19,y,12,1,'#83b5ca77');if(W>160){c.fillStyle='#94c4d399';c.font='5px monospace';c.textAlign='right';c.fillText(d+'m',W-22,y+2)}}
   const diverY=descent?H*.48:H*.64,diverScale=descent?Math.max(1,Math.min(3,Math.floor(W/85))):1,bob=reduced?0:Math.sin(t/410)*2+Math.sin(t/190)*.5;
   if(diverY+14*diverScale>minWater)drawKrill(c,(descent?W/2:W*.16)-12*diverScale,diverY+bob-12*diverScale,diverScale,profile.skin,reduced?0:t,profile.accessory);
   const diverX=(descent?W/2:W*.16)-12*diverScale,trail=state.trail||'bubbles',trailColor=trail==='stardust'?'#ffe69b':trail==='coral'?'#ff8cab':'#a0d6e3';if(trail!=='none')for(let j=0;j<(descent?14:3);j++){let y=diverY-8-((t*(descent?.065:.015)+j*12)%(descent?H*.48:40)),x=diverX+12*diverScale+Math.sin(j*1.7+t*.003)*4;if(y>minWater){if(trail==='coral'){rect(x,y,3,1,trailColor);rect(x+1,y-1,1,3,trailColor)}else rect(x,y,trail==='stardust'?2:1,trail==='stardust'?2:2,trailColor)}}
   if(descent){for(let j=0;j<22;j++){let x=rand(j+43)*W,y=(rand(j+76)*H-depthAnim*.2+H*100)%H;if(y>minWater)rect(x,y,1,5+rand(j+23)*9,'#9ed9e638')}}
 }
 c.restore();requestAnimationFrame(frame)
}requestAnimationFrame(frame);


function drawOceanDetails(t,minWater,surface){if(minWater>=H)return;let d=depthAnim,tm=reduced?0:t;const level=d<1200?0:d<3500?1:d<6000?2:d<10000?3:4; c.save();if(level===0){for(let i=0;i<4;i++){let x=W*(i*.25+.1)+Math.sin(tm/5000+i)*6;c.fillStyle='#b6ebff09';c.beginPath();c.moveTo(x,minWater);c.lineTo(x+9,minWater);c.lineTo(x+H*.4,H);c.lineTo(x+H*.17,H);c.closePath();c.fill()}}for(let i=0;i<9;i++){let x=(rand(i+901)*W+Math.sin(tm/3000+i)*12+W)%W,y=minWater+((rand(i+910)*(H-minWater)+tm*.002-depthAnim*.06+H*10000)%(H-minWater));if(level===1){let col='#a7b3e78c';rect(x-3,y,7,2,col);rect(x-2,y-2,5,2,col);for(let j=-2;j<=2;j+=2)for(let a=0;a<7;a++)rect(x+j+Math.sin(a*.7+tm/360),y+a+2,1,1,'#a7b3e754')}else if(level>=2){let col=level===2?'#60dfdc':'#a88be7';let glow=c.createRadialGradient(x,y,0,x,y,7);glow.addColorStop(0,col+'66');glow.addColorStop(1,col+'00');c.fillStyle=glow;c.fillRect(x-7,y-7,14,14);rect(x,y,2,1,col);if(i%3===0){rect(x-4,y-1,4,3,'#0b172c');rect(x-1,y-3,1,2,col)}}}if(level>=3){c.fillStyle='#030a14a0';for(let i=0;i<4;i++){let x=rand(i+700)*W,y=H-12-rand(i+730)*H*.12;c.beginPath();c.moveTo(x-35,H);c.lineTo(x-15,y+8);c.lineTo(x,y);c.lineTo(x+20,y+7);c.lineTo(x+35,H);c.fill()}}c.restore()}

return {getDepth:()=>depthAnim};
}
