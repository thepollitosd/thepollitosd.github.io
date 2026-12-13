// Expression parser extracted from Mathillion. No eval or remote grading.
const FUN={sin:Math.sin,cos:Math.cos,tan:Math.tan,asin:Math.asin,acos:Math.acos,atan:Math.atan,arcsin:Math.asin,arccos:Math.acos,arctan:Math.atan,sqrt:Math.sqrt,abs:Math.abs,ln:Math.log,log:Math.log10,exp:Math.exp};
export function normalize(s){return String(s).trim().replace(/−|–|—/g,'-').replace(/×|·/g,'*').replace(/÷/g,'/').replace(/π/g,'pi').replace(/∞/g,'infinity').replace(/²/g,'^2').replace(/³/g,'^3').replace(/√/g,'sqrt').replace(/\\left|\\right/g,'').replace(/\\cdot|\\times/g,'*').replace(/\\pi/g,'pi').replace(/\\(sin|cos|tan|ln|log|sqrt|arcsin|exp)/g,'$1').replace(/\^\{([^{}]+)\}/g,'^($1)').replace(/\s+/g,'')}
export function parse(s,vars=[]){s=normalize(s);for(let i=0;i<12;i++){let z=s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g,'(($1)/($2))');if(z===s)break;s=z}s=s.replace(/\{/g,'(').replace(/\}/g,')');if(s.length>500)throw Error('length');let toks=[],i=0;const names=[...Object.keys(FUN),'pi','e',...vars].sort((a,b)=>b.length-a.length);while(i<s.length){let r=s.slice(i),m=r.match(/^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/);if(m){toks.push({t:'num',v:Number(m[0]),s:m[0]});i+=m[0].length;continue}let name=names.find(n=>r.startsWith(n));if(name){toks.push({t: name in FUN?'fn':name==='pi'||name==='e'?'const':'var',v:name});i+=name.length;continue}if('+-*/^()'.includes(r[0])){toks.push({t:r[0]});i++;continue}throw Error('unknown symbol')}
 let k=0;const peek=()=>toks[k]?.t, take=()=>toks[k++];function atom(){let a=take();if(!a)throw Error('missing');if(a.t==='num'||a.t==='var'||a.t==='const')return a;if(a.t==='('){let b=expr(0);if(take()?.t!==')')throw Error('parenthesis');return b}if(a.t==='fn'){let b;if(peek()==='('){take();b=expr(0);if(take()?.t!==')')throw Error('parenthesis')}else b=expr(25);return {t:'fn',v:a.v,a:b}}throw Error('syntax')}
 function expr(min){let a;if(peek()==='+'||peek()==='-'){let op=take().t;a={t:'un',v:op,a:expr(25)}}else a=atom();while(k<toks.length){let op=peek(),implicit=['num','var','const','fn','('].includes(op);if(implicit)op='*';let p={'+':10,'-':10,'*':20,'/':20,'^':30}[op];if(p===undefined||p<min)break;if(!implicit)take();let b=expr(op==='^'?p:p+1);a={t:'bin',v:op,a,b}}return a}let a=expr(0);if(k!==toks.length)throw Error('extra');return a}
export function calc(a,env={}){switch(a.t){case'num':return a.v;case'const':return a.v==='pi'?Math.PI:Math.E;case'var':return env[a.v];case'fn':return FUN[a.v](calc(a.a,env));case'un':return a.v==='-'?-calc(a.a,env):calc(a.a,env);case'bin':let x=calc(a.a,env),y=calc(a.b,env);switch(a.v){case'+':return x+y;case'-':return x-y;case'*':return x*y;case'/':return x/y;case'^':return x**y}}}
const close=(a,b,tol=1e-8)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=tol*Math.max(1,Math.abs(b));

export function equivalent(raw, target, vars = ['x']) {
 try {
  const actual = parse(raw, vars), expected = parse(target, vars);
  let checked = 0;
  for (let i = 0; i < 41; i++) {
   const env = Object.fromEntries(vars.map((v,j)=>[v, (0.37 + ((i*17+j*11)%43)/5.3) * ((i+j)%3===0?-1:1)]));
   const wanted = calc(expected, env), got = calc(actual, env);
   if (!Number.isFinite(wanted)) continue;
   if (!close(got, wanted, 1e-7)) return false;
   checked++;
  }
  return checked >= 15;
 } catch { return false; }
}
