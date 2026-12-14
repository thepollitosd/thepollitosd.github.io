import { equivalent,parse,calc } from './expressions.js';
// A deliberately small arithmetic parser. Never executes submitted code.
export function numeric(raw) {
 const text=String(raw).trim();if(!text||text.length>200)return NaN;
 try{const value=calc(parse(text,[]));return Number.isFinite(value)?value:NaN;}catch{return NaN;}
}
export function significantFigures(raw) {
  const expression=String(raw).trim().replace(/[()\s]/g,'').replace(/×/g,'*');
  const scientific=expression.match(/^([+-]?(?:\d*\.\d+|\d+\.?\d*))(?:\*10\^[+-]?\d+|[eE][+-]?\d+)?$/);
  let mantissa=(scientific?scientific[1]:expression).replace(/^[+-]/,'');
  if (!/^\d*\.?\d+$/.test(mantissa)) return 0;
  if (!mantissa.includes('.')) mantissa = mantissa.replace(/0+$/, '');
  return mantissa.replace('.', '').replace(/^0+/, '').length;
}
export function grade(question, raw) {
  const rule = question.answer;
  if (!rule) return { correct: false, points: 0, message: 'This response is self-graded.' };
  let correct = false;
  if (rule.type === 'choice') correct = String(raw) === rule.value;
  else if (rule.type === 'number') {
    const n = numeric(raw), tolerance = rule.absoluteTolerance ?? Math.max(1e-8, Math.abs(rule.value) * (rule.relativeTolerance ?? 1e-7));
    correct = Number.isFinite(n) && Math.abs(n - rule.value) <= tolerance;
    if (correct && rule.sigFigs && significantFigures(raw) !== rule.sigFigs) return { correct: false, points: 0, message: `The value is close. Use ${rule.sigFigs} significant figures.` };
  } else if (rule.type === 'expression') correct = equivalent(raw,rule.value,rule.vars||['x']);
  else if (rule.type === 'text') correct = rule.values.some(x => String(x).trim().toLowerCase() === String(raw).trim().toLowerCase());
  if(!correct&&Array.isArray(rule.partials))for(const step of rule.partials){if(grade({answer:step.answer},raw).correct)return {correct:false,points:step.points||50,message:`Partial credit: ${step.feedback}`};}
  return { correct, points: correct ? 100 : 0, message: correct ? 'Correct. Keep descending!' : 'Review the worked answer, then try another.' };
}
export function publicQuestion(q) {
  // A race client needs the question, not the reproducibility keys. Keeping
  // the template ID and seed server-side prevents direct replay of the local
  // generator to read its answer before the race ends.
 const { version, courseId, unit, topic, skill, prompt, choices, input, stimulus, diagram, plot, table, media, math } = q;
  const source=q.source?{title:q.source.title,url:q.source.url}:undefined;
 return Object.fromEntries(Object.entries({ version, courseId, unit, topic, skill, prompt, choices, input, stimulus, diagram, plot, table, media, math, source }).filter(([, v]) => v !== undefined));
}
