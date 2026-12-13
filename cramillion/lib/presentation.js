import { solutionMath } from './math-render.js';
import { numeric } from './grading.js';
import {parse,calc} from './expressions.js';
import {workedSteps} from './worked-steps.js';

// MathML is produced by Mathillion's parser, never by interpreting user HTML.
export function mathElement(expression,block=false){
 const doc=new DOMParser().parseFromString(solutionMath(String(expression).replace(/′/g,"'").replace(/″/g,"''")),'text/html');
 const math=doc.querySelector('math');
 if(!math){const text=document.createElement('span');text.textContent=expression;return text;}
 math.setAttribute('display',block?'block':'inline');return document.importNode(math,true);
}
const allowed=new Set(['x','y','t','a','b','c','r','h','k','n','N','P','V','Q','K','C','f','g','F','s','v','H','e','pi','sin','cos','tan','ln','log','sqrt','exp','arcsin','arccos','arctan']);
function mathSpan(text,start){
 let at=start,end=start;
 while(at<text.length&&at-start<200){
  const part=text.slice(at),word=part.match(/^[A-Za-z]+/),num=part.match(/^(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+−-]?\d+)?/);
  if(num){at+=num[0].length;end=at;continue;}
  if(word){if(!allowed.has(word[0]))break;at+=word[0].length;end=at;continue;}
  if(/^[\s()+−\-*/^²³=′″π×·]/.test(part)){at++;if(!/\s/.test(part[0]))end=at;continue;}
  break;
 }
 let value=text.slice(start,end).trim().replace(/[=+−*/^\s]+$/,'');
 if(!/[=+−*/^²³′″π×·]|\b(?:sin|cos|tan|ln|sqrt|exp)\(/.test(value))return null;
 if(!value||/^[+−*/^]+$/.test(value))return null;
 return value;
}
export function richText(text,{math=true}={}){
 const fragment=document.createDocumentFragment();text=String(text);
 if(!math){fragment.append(text);return fragment;}
 // Explicit bounded operators use true sub/superscripts, not prose imitations.
 const integral=/∫ from ([-\d.]+|∞|x²|[a-z]) to ([-\d.]+|∞|x²|[a-z]) of (.+?) d([xt])(?=[.,\s]|$)/g;
 const limit=/lim as ([xt]) → ([-\d.]+|∞) of (.+?)(?=\.\s|\.$|$)/g;
 const operators=[];
 for(const match of text.matchAll(integral))operators.push({index:match.index,length:match[0].length,node:bounded('∫',match[1],match[2],match[3],match[4])});
 for(const match of text.matchAll(limit))operators.push({index:match.index,length:match[0].length,node:bounded('lim',`${match[1]} → ${match[2]}`,null,match[3])});
 operators.sort((a,b)=>a.index-b.index);
 let cursor=0;
 function inline(str){
  let p=0;const starts=/(?<![A-Za-z0-9])(?:[A-Za-z]+|\d|\()/g;
  for(const match of str.matchAll(starts)){
   if(match.index<p)continue;const expression=mathSpan(str,match.index);if(!expression)continue;
   fragment.append(str.slice(p,match.index),mathElement(expression));p=match.index+expression.length;
  }
  fragment.append(str.slice(p));
 }
 for(const op of operators){if(op.index<cursor)continue;inline(text.slice(cursor,op.index));fragment.append(op.node);cursor=op.index+op.length;}
 const tail=text.slice(cursor);if(!(operators.length&&/^\s*\.\s*$/.test(tail)))inline(tail);return fragment;
}
function bounded(symbol,lower,upper,expression,variable){
 const ns='http://www.w3.org/1998/Math/MathML',make=(tag,text)=>{const n=document.createElementNS(ns,tag);if(text!=null)n.textContent=text;return n;};
 const math=make('math');math.setAttribute('display','block');const row=make('mrow'),op=make(symbol==='lim'?'munder':'msubsup');op.append(make(symbol==='lim'?'mi':'mo',symbol));
 const lo=mathElement(lower);const loRow=make('mrow');loRow.append(...Array.from(lo.childNodes));op.append(loRow);
 if(upper!==null){const hi=mathElement(upper),hiRow=make('mrow');hiRow.append(...Array.from(hi.childNodes));op.append(hiRow);}
 row.append(op);const expr=mathElement(expression);row.append(...Array.from(expr.childNodes));if(variable)row.append(make('mi','d'),make('mi',variable));math.append(row);return math;
}
export function answerLabel(q){
 if(q.answer.type==='choice')return q.choices.find(c=>c.id===q.answer.value)?.label||'';
 if(q.answer.type==='text')return q.answer.values[0];
 if(q.answer.type==='expression')return q.answer.value;
 if(q.answer.sigFigs)return q.answer.value.toPrecision(q.answer.sigFigs);
 const value=q.answer.value;if(Number.isInteger(value)||Math.abs(value)>1e6||Math.abs(value)<1e-5)return String(value);
 for(let d=2;d<=120;d++){const n=Math.round(value*d);if(Math.abs(n/d-value)<1e-11)return `${n}/${d}`;}
 return String(Number(value.toPrecision(8)));
}
export function solutionSteps(q){
 if(q.solution?.steps)return q.solution.steps;
 const worked=workedSteps(q);if(worked)return worked;
 return q.explanation.split(/(?<=[.!?])\s+(?=[A-ZΔ])|;\s+|\s+(?=Context:|Consequence:)/).map(s=>s.trim()).filter(Boolean);
}
export function mistakeHint(q,raw,result){
 if(result.correct)return 'Every correct answer takes you deeper.';
 if(result.points)return result.message.replace(/^Partial credit:\s*/,'');
 if(q.answer.type==='number'){
  const got=numeric(raw),want=q.answer.value;
  if(Number.isFinite(got)&&want&&Math.abs(got+want)<Math.abs(want)*1e-6)return 'Your magnitude matches, but the sign is reversed. Check direction, subtraction order, or the sign convention.';
  if(q.answer.sigFigs&&result.message.includes('significant'))return result.message;
 }
 if(q.answer.type==='expression')try{
  const variables=q.answer.vars||['x'],actual=parse(raw,variables),expected=parse(q.answer.value,variables),ratios=[];
  for(let i=1;i<=9;i++){const env=Object.fromEntries(variables.map((v,j)=>[v,.43+i*.37+j*.19])),got=calc(actual,env),want=calc(expected,env);if(Number.isFinite(got)&&Number.isFinite(want)&&Math.abs(want)>1e-7)ratios.push(got/want);}
  if(ratios.length>=5&&ratios.every(r=>Math.abs(r+1)<1e-6))return 'Your expression has the opposite sign. Check subtraction order and negative factors.';
  if(ratios.length>=5&&ratios.every(r=>Math.abs(r-ratios[0])<1e-6)&&Math.abs(ratios[0]-1)>1e-6)return 'Your expression differs by a constant factor. Check coefficients and the inner derivative in the chain rule.';
 }catch{/* Invalid expressions are handled by the regular worked solution. */}
 return q.courseId==='apush'?'Compare the claim with the source, time period, and specific evidence.':'Compare your setup with the method below. Check coefficients, units, and the operation being asked for.';
}
export function solutionView(q,{raw='',result=null,progressive=false}={}){
 const box=document.createElement('section');box.className='worked-solution';
 const heading=document.createElement('h3');heading.textContent=q.courseId==='apush'?'Why this answer works':'Worked solution';box.append(heading);
 if(result){const hint=document.createElement('p');hint.className='solution-hint';hint.textContent=mistakeHint(q,raw,result);box.append(hint);}
 const list=document.createElement('ol');list.className='step-list';box.append(list);
 const steps=solutionSteps(q);let index=0;
 const reveal=()=>{if(index<steps.length){const li=document.createElement('li');const label=document.createElement('small');label.textContent=index===0?'Set up':index===steps.length-1?'Work it through':'Continue';const p=document.createElement('div');p.append(richText(steps[index],{math:q.courseId!=='apush'}));li.append(label,p);list.append(li);index++;return;}
  const answer=document.createElement('div');answer.className='solution-answer';const label=document.createElement('small');label.textContent=q.answer.type==='choice'?'Correct response':'Answer';answer.append(label);const value=document.createElement('div');value.append(q.courseId==='apush'||q.answer.type==='choice'?document.createTextNode(answerLabel(q)):mathElement(answerLabel(q)));answer.append(value);box.append(answer);index++;
 };
 if(progressive){const button=document.createElement('button');button.type='button';button.className='solution-toggle';button.textContent='Show solution';button.onclick=()=>{reveal();button.textContent=index<steps.length?'Next step':index===steps.length?'Show answer':'Solution complete';button.disabled=index>steps.length;};box.append(button);}
 else{while(index<=steps.length)reveal();}
 return box;
}
