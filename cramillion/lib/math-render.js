import {parse} from './expressions.js';
function mml(a){switch(a.t){case'num':return `<mn>${a.s}</mn>`;case'var':return `<mi>${a.v}</mi>`;case'const':return `<mi>${a.v==='pi'?'π':'e'}</mi>`;case'fn':return a.v==='sqrt'?`<msqrt>${mml(a.a)}</msqrt>`:`<mrow><mi mathvariant="normal">${a.v}</mi><mo>(</mo>${mml(a.a)}<mo>)</mo></mrow>`;case'un':return `<mrow><mo>${a.v}</mo>${mml(a.a)}</mrow>`;case'bin':if(a.v==='/')return `<mfrac>${mml(a.a)}${mml(a.b)}</mfrac>`;if(a.v==='^')return `<msup>${wrap(a.a,30)}${mml(a.b)}</msup>`;let p=['+','-'].includes(a.v)?10:20;return `<mrow>${wrap(a.a,p)}<mo>${a.v==='*'?(a.a.t==='num'&&a.b.t==='num'?'·':'⁢'):a.v==='-'?'−':a.v}</mo>${wrap(a.b,a.v==='-'?p+1:p)}</mrow>`}}
function wrap(a,p){let v=mml(a),prec=a.t==='bin'?({'+':10,'-':10,'*':20,'/':20,'^':30}[a.v]):a.t==='un'?25:40;return prec<p?`<mrow><mo>(</mo>${v}<mo>)</mo></mrow>`:v}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')}
function mathTag(inner,block=false){return '<math xmlns="http://www.w3.org/1998/Math/MathML" display="'+(block?'block':'inline')+'"><mrow>'+inner+'</mrow></math>'}
const mi=x=>'<mi>'+esc(x)+'</mi>', mo=x=>'<mo>'+esc(x)+'</mo>', mn=x=>'<mn>'+esc(x)+'</mn>', row=(...x)=>'<mrow>'+x.join('')+'</mrow>', frac=(a,b)=>'<mfrac>'+row(a)+row(b)+'</mfrac>', sup=(a,b)=>'<msup>'+row(a)+row(b)+'</msup>', sub=(a,b)=>'<msub>'+row(a)+row(b)+'</msub>', call=(f,a)=>row(mi(f),mo('('),a,mo(')')), prime=(f,n=1)=>sup(mi(f),mo(n===1?'′':'″')), lim=(a,b)=>'<munder>'+mi('lim')+row(mi(a),mo('→'),b)+'</munder>', integral=(a,b,f,v='x')=>row('<msubsup>'+mo('∫')+row(a)+row(b)+'</msubsup>',f,mi('d'),mi(v)), diff=(a,b)=>frac(row(mi('d'),mi(a)),row(mi('d'),mi(b)));
const EV=['u','v','x','y','a','b','t','r','h','k','N','U','V','S','f','g','H','F','G','R','m','l','□'];
function ex(x){return mml(parse(x,EV))}
export function mt(x,block=false){return mathTag(ex(x),block)}
function eq(l,r,block=false){return mathTag(row(l,mo('='),r),block)}
function rel(l,op,r){return mathTag(row(l,mo(op),r))}
function funcM(f,x){return call(f,ex(x))}
function pc(f,x,n=1){return row(prime(f,n),mo('('),ex(x),mo(')'))}
function interval(a,b,closed=false){return row(mo(closed?'[':'('),ex(a),mo(','),ex(b),mo(closed?']':')'))}
function b(x){return '<div class="math-block">'+mathTag(x,true)+'</div>'}
function promptExpr(s){let tokens={};let n=0;let v=s.replace(/([fg])\(([xyut])\)/g,(_,f,x)=>{let k='Z'+n++;tokens[k]=funcM(f,x);return k});let a=mml(parse(v,[...EV,...Object.keys(tokens)]));for(let k in tokens)a=a.replace('<mi>'+k+'</mi>',tokens[k]);return a}
function newPrompt(q){return q.title.split(/(\{\{.*?\}\})/g).map(v=>{if(!v.startsWith('{{'))return esc(v);let z=v.slice(2,-2),p=z.split('|');try{if(p[0]==='int')return mathTag(integral(ex(p[1]),ex(p[2]),promptExpr(p[3]),p[4]));if(p[0]==='lim')return mathTag(row(lim(p[1],p[2]==='infinity'?mo('∞'):ex(p[2])),promptExpr(p[3])));return mt(z)}catch(e){return esc(z)}}).join('')}
function splitTop(s,separator=','){let level=0,parts=[],start=0;for(let i=0;i<s.length;i++){if('([{'.includes(s[i]))level++;if(')]}'.includes(s[i]))level--;if(s[i]===separator&&level===0){parts.push(s.slice(start,i));start=i+1}}parts.push(s.slice(start));return parts}
export function solutionMath(s){
  const tok={},add=x=>{let k='Z'+Object.keys(tok).length;tok[k]=x;return k};
  function atom(v){
    if(/^d\/d[xyutNh]\s*/.test(v)){let m=v.match(/^d\/d([xyutNh])\s*(.*)$/);return row(frac(mi('d'),row(mi('d'),mi(m[1]))),atom(m[2]))}if(v==='∞'||v==='infinity')return mo('∞');if(v==='-infinity')return row(mo('−'),mo('∞'));
    if(v==='int')return row(mo('∫'),mi('f′'),mo('('),mi('x'),mo(')'),mi('d'),mi('x'),mo('='),mi('f'),mo('('),mi('b'),mo(')'),mo('−'),mi('f'),mo('('),mi('a'),mo(')'));
    let x=v.replace(/\bor\b/g,'§');
    if(x.includes('§'))return row(...x.split('§').flatMap((p,i)=>[...(i?['<mtext> or </mtext>']:[]),atom(p.trim())]));
    x=x.replace(/sec\(([^()]*)\)/g,(_,a)=>add(row('<mi mathvariant="normal">sec</mi>',mo('('),atom(a),mo(')'))));
    x=x.replace(/d([A-Za-z])\/d([A-Za-z])/g,(_,a,b)=>add(frac(row(mi('d'),mi(a)),row(mi('d'),mi(b)))));
    x=x.replace(/([fghFGLHyv])('{0,3})\(([^()]*(?:\([^()]*\)[^()]*)*)\)/g,(_,f,p,arg)=>add(row(p?sup(mi(f),mo('′'.repeat(p.length))):mi(f),mo('('),atom(arg),mo(')'))));
    x=x.replace(/([A-Za-z])('{1,3})/g,(_,f,p)=>add(sup(mi(f),mo('′'.repeat(p.length)))));
    x=x.replace(/\[([^\]]+)\]/g,(_,a)=>add(row(mo('['),atom(a),mo(']'))));
    if(x.includes(',')){let wrapped=x.startsWith('(')&&x.endsWith(')'),parts=splitTop(wrapped?x.slice(1,-1):x);if(parts.length>1)return row(mo('('),...parts.flatMap((p,i)=>[...(i?[mo(',')]:[]),atom(p)]),mo(')'))}
    try{let h=mml(parse(x,[...new Set([...EV,'A','B','C','c','d','L','mL',...Object.keys(tok)])]));for(let i=Object.keys(tok).length-1;i>=0;i--){let k='Z'+i;h=h.split('<mi>'+k+'</mi>').join(tok[k])}return h}catch(e){return '<mtext>'+esc(v)+'</mtext>'}
  }
  return mathTag(row(...s.split(/(→|≈|=|<|>|≤|≥)/).map((v,i)=>i%2?mo(v):atom(v.trim()))),true);
}
