import { createReadStream, createWriteStream } from 'node:fs';
import { basename, dirname } from 'node:path';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { courses, CONTENT_VERSION } from '../content/catalog.js';

const source=process.argv[2];
if(!source){console.error('Usage: npm run questions:import -- <draft.jsonl>');process.exit(2);}
const output=new URL('../worker/.private-bank/question-bank.imported.draft.jsonl',import.meta.url);
const manifest=new URL('../content/question-bank.imported.manifest.json',import.meta.url);
const coverage=new URL('../content/question-bank.coverage.js',import.meta.url);
const aliases={
 'calc-ab':'calca','calc-bc':'calc','physics-1':'physics1','physics-c-mech':'physicscm',
 world:'apworld',gov:'apgov','art-history':'arthistory','art-2d':'art2d','art-3d':'art3d',
 'music-theory':'musictheory','english-lang':'lang','english-lit':'lit'
};
const catalogIds=new Set(courses.map(c=>c.id)),counts={},unitCounts={},types={},topics={},ids=new Set();let total=0;
const input=createInterface({input:createReadStream(source, 'utf8'),crlfDelay:Infinity});
await mkdir(dirname(fileURLToPath(output)),{recursive:true});
const out=createWriteStream(output,{encoding:'utf8'});
let lineNumber=0;
for await(const line of input){
 lineNumber++;
 if(!line.trim())continue;
 let q;try{q=JSON.parse(line);}catch(error){throw Error(`Line ${lineNumber}: invalid JSON: ${error.message}`);}
 if(!q||typeof q!=='object'||Array.isArray(q))throw Error(`Line ${lineNumber}: expected a question object.`);
 if(typeof q.id!=='string'||ids.has(q.id))throw Error(`Line ${lineNumber}: missing or duplicate question ID ${q.id||''}.`);
 if(!Number.isInteger(q.unit)||q.unit<1||typeof q.topic!=='string'||!q.topic)throw Error(`Line ${lineNumber}: invalid unit/topic metadata.`);
 if(q.review?.status!=='draft'||q.publish!==false)throw Error(`Line ${lineNumber}: this importer is for unpublished draft banks only.`);
 q.course=aliases[q.course]||q.course;
 if(!catalogIds.has(q.course))throw Error(`Line ${lineNumber}: course ${q.course} is not in the Cramillion catalog.`);
 ids.add(q.id);total++;counts[q.course]=(counts[q.course]||0)+1;(unitCounts[q.course]??={})[q.unit]=(unitCounts[q.course][q.unit]||0)+1;types[q.type]=(types[q.type]||0)+1;
 const unitTopic=(((topics[q.course]??={})[q.unit]??={}))[q.topic]??={};unitTopic[q.type]=(unitTopic[q.type]||0)+1;
 if(!out.write(`${JSON.stringify(q)}\n`))await once(out,'drain');
}
out.end();await once(out,'finish');
const missing=courses.filter(c=>!counts[c.id]).map(c=>c.id);
const result={source:basename(source),status:'draft',published:false,records:total,uniqueIds:ids.size,courses:counts,units:unitCounts,topics,types,catalogCoursesWithoutImportedQuestions:missing};
await writeFile(manifest,`${JSON.stringify(result,null,2)}\n`,'utf8');
await writeFile(coverage,`// Generated from the private question-bank import. Contains metadata only.\nexport const questionBankCoverage=Object.freeze(${JSON.stringify({version:CONTENT_VERSION,records:total,courses:counts,units:unitCounts,topics})});\n`,'utf8');
console.log(`Imported ${total} unique draft records to ${fileURLToPath(output)}`);
console.log(`Catalog courses without imported records: ${missing.join(', ')||'none'}`);
