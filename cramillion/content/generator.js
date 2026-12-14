// Safe, deterministic interpreter for reviewed data templates. No eval or JS source runs here.
import { seeded } from '../lib/random.js';

const pick=(rng,values)=>values[Math.floor(rng()*values.length)];
function valueAt(root,path){return String(path).split('.').reduce((v,k)=>v?.[k],root);}
function render(value,params){return String(value).replace(/{{\s*([\w.]+)\s*}}/g,(_,key)=>{
 const item=valueAt(params,key);if(item===undefined||item===null)throw Error(`Unknown template token: ${key}`);
 if(item.type==='chemical_equation')return renderEquation(item);
 if(item.type==='chemical_species')return item.formula;
 if(typeof item==='object'&&'value'in item)return `${item.value}${item.unit?` ${item.unit}`:''}`;
 return String(item);
});}
export function renderEquation(e){
 if(!e||e.type!=='chemical_equation'||!Array.isArray(e.reactants)||!Array.isArray(e.products))throw Error('Invalid chemical equation value.');
 if(e.balanced===true&&typeof e.equation==='string')return e.equation;
 const side=items=>items.map(s=>`${s.coefficient===1?'':s.coefficient}${s.formula}`).join(' + ');
 return `${side(e.reactants)} → ${side(e.products)}`;
}
function compute(expr,params){
 if(typeof expr==='number')return expr;
 if(typeof expr==='string')return valueAt(params,expr);
 if(!expr||typeof expr!=='object')throw Error('Invalid answer expression.');
 if(expr.ref)return valueAt(params,expr.ref);
 if(expr.op==='coefficient'){
  const eq=valueAt(params,expr.equation);if(eq?.type!=='chemical_equation')throw Error('Coefficient lookup needs a chemical_equation parameter.');
  const side=expr.side==='products'?eq.products:eq.reactants,species=expr.speciesRef?valueAt(params,expr.speciesRef)?.formula:expr.species,entry=side.find(s=>s.formula===species);if(!entry)throw Error(`Species ${species} is not in selected reaction.`);return entry.coefficient;
 }
 const args=(expr.args||[]).map(a=>compute(a,params));
 const ops={add:a=>a.reduce((x,y)=>x+y,0),sub:a=>a[0]-a[1],mul:a=>a.reduce((x,y)=>x*y,1),div:a=>{if(a[1]===0)throw Error('Division by zero in answer rule.');return a[0]/a[1];},pow:a=>a[0]**a[1],neg:a=>-a[0],round:a=>Number(a[0].toFixed(a[1]??0))};
 if(!ops[expr.op]||args.some(v=>typeof v!=='number'||!Number.isFinite(v)))throw Error(`Unsupported or nonnumeric answer operation: ${expr.op}`);
 return ops[expr.op](args);
}
function constraint(c,p){
 if(c.all)return c.all.every(x=>constraint(x,p));if(c.any)return c.any.some(x=>constraint(x,p));if(c.not)return !constraint(c.not,p);
 const left=typeof c.left==='string'?valueAt(p,c.left):c.left,right=typeof c.right==='string'?valueAt(p,c.right):c.right;
 switch(c.op){case'eq':return left===right;case'neq':return left!==right;case'lt':return left<right;case'lte':return left<=right;case'gt':return left>right;case'gte':return left>=right;case'in':return c.values?.includes(left)===true;case'nonzero':return left!==0;case'integer':return Number.isInteger(left);case'range':return left>=c.min&&left<=c.max;default:throw Error(`Unsupported constraint: ${c.op}`);}
}
function chooseParameter(spec,rng,params){
 if(spec.type==='integer')return Math.floor(spec.min+rng()*(spec.max-spec.min+1));
 if(spec.type==='decimal'||spec.type==='quantity'){
  const min=spec.min,max=spec.max,step=spec.step||((spec.type==='quantity'&&spec.valueType==='integer')?1:0.1),count=Math.floor((max-min)/step+1e-9),value=Number((min+Math.floor(rng()*(count+1))*step).toFixed(spec.precision??6));
  if(spec.type==='quantity')return {type:'quantity',value,unit:spec.unit};return value;
 }
 if(!Array.isArray(spec.values)||!spec.values.length)throw Error(`No values for parameter type ${spec.type}.`);
 const selected=pick(rng,spec.values);
 if(spec.type==='chemical_equation')return {type:'chemical_equation',...structuredClone(selected)};
 if(spec.type==='chemical_species'){
  const equation=valueAt(params,spec.equation);if(equation?.type!=='chemical_equation')throw Error(`Parameter ${spec.equation} must be generated before ${spec.type}.`);
  const species=equation[spec.side];if(!Array.isArray(species)||!species.length)throw Error(`Selected equation has no ${spec.side}.`);
  return {type:'chemical_species',...structuredClone(pick(rng,species)),side:spec.side};
 }
 if(spec.type==='chemical_formula')return {type:'chemical_formula',formula:typeof selected==='string'?selected:selected.formula};
 if(spec.type==='choice')return selected?.value??selected;
 return selected;
}
export function instantiateDataTemplate(record,seed){
 const t=record?.generator;if(!t)throw Error('Question record has no generator.');
 const rng=seeded(`${t.id}@${t.version}:${seed}`),entries=Object.entries(t.parameters||{});let params;
 for(let attempt=0;attempt<500;attempt++){
  params={};for(const [k,s] of entries)params[k]=chooseParameter(s,rng,params);
  if((t.constraints||[]).every(c=>constraint(c,params)))break;
  params=null;
 }
 if(!params)throw Error(`Could not satisfy constraints for ${t.id}; review parameter ranges.`);
 const answer=t.answer.expression?compute(t.answer.expression,params):t.answer.value;
 if(typeof answer==='number'&&!Number.isFinite(answer))throw Error(`Non-finite answer generated by ${t.id}.`);
 const choices=(t.choices||[]).map(c=>({...c,text:render(c.text,params)}));
 return {id:`${record.id}:${t.id}:${String(seed)}`,templateId:t.id,templateVersion:t.version,seed:String(seed),courseId:record.course,unit:record.unit,topic:record.topic,skill:record.skill||'',prompt:render(t.prompt,params),...(choices.length?{choices}:{}),answer,explanation:render(t.explanation,params),parameters:params,source:record.source,rights:record.rights,review:record.review};
}

// Generator authors use this compact constraint/answer vocabulary. Unsupported operations fail closed.
export const DATA_TEMPLATE_VERSION=1;
