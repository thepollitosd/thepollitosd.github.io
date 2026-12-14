import test from 'node:test';
import assert from 'node:assert/strict';
import { reactionBank, reactionTemplates, balance, atomCounts, equation, molarMass } from '../content/chem-reactions.js';
import { instantiate } from '../content/templates.js';
import { grade } from '../lib/grading.js';

test('reaction bank is balanced and spans common AP Chemistry reaction types',()=>{
 assert.equal(reactionBank.length,22);
 assert.equal(new Set(reactionBank.map(r=>r.id)).size,reactionBank.length);
 for(const reaction of reactionBank){assert.ok(balance(reaction),equation(reaction));assert.ok(reaction.reactants.every(s=>s.coefficient>0));assert.ok(reaction.products.every(s=>s.coefficient>0));}
 assert.deepEqual(atomCounts('Pb(NO3)2'),{Pb:1,N:2,O:6});
 assert.ok(Math.abs(molarMass('H2O')-18.015)<0.001);
 assert.deepEqual(new Set(reactionBank.map(r=>r.type)),new Set(['synthesis','combustion','acid–base','precipitation','gas evolution','redox','decomposition']));
});
test('every reaction family generates valid reproducible graded questions',()=>{
 assert.equal(reactionTemplates.length,85);
 assert.equal(new Set(reactionTemplates.map(t=>t.id)).size,reactionTemplates.length);
 for(const template of reactionTemplates)for(let seed=0;seed<75;seed++){
  const q=instantiate(template,`chem-bank-${seed}`);
  assert.equal(q.prompt,instantiate(template,`chem-bank-${seed}`).prompt);
  assert.ok(Number.isFinite(q.answer.value),q.id);
  assert.ok(q.prompt.includes('→'),q.id);
  assert.ok(q.explanation.length>50,q.id);
  assert.equal(grade(q,q.answer.sigFigs?q.answer.value.toPrecision(q.answer.sigFigs):String(q.answer.value)).correct,true,q.id);
 }
});
