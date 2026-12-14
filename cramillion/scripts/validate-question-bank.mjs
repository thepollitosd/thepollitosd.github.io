import { readFile } from 'node:fs/promises';
import { courses } from '../content/catalog.js';
import { validateQuestionRecord } from '../content/schema.js';

const file=process.argv[2]||new URL('../content/question-bank.sample.jsonl',import.meta.url);
const text=await readFile(file,'utf8');
const errors=[];let count=0;const ids=new Set();
for(const [i,line] of text.split(/\r?\n/).entries()){
 if(!line.trim()||line.trimStart().startsWith('#'))continue;
 let record;try{record=JSON.parse(line);}catch(error){errors.push(`${i+1}: invalid JSON: ${error.message}`);continue;}
 count++;
 for(const error of validateQuestionRecord(record,{catalog:courses}))errors.push(`${i+1}:${error.path}: ${error.message}`);
 if(ids.has(record.id))errors.push(`${i+1}:id: duplicate id ${record.id}`);ids.add(record.id);
}
if(errors.length){console.error(errors.join('\n'));process.exitCode=1;}else console.log(`Validated ${count} question record(s).`);
