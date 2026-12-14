import { createReadStream, createWriteStream } from 'node:fs';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { CONTENT_VERSION } from '../content/catalog.js';

const input=new URL('../worker/.private-bank/question-bank.imported.draft.jsonl',import.meta.url);
const output=new URL('../worker/.private-bank/question-bank.seed.sql',import.meta.url);
const escape=value=>String(value??'').replaceAll("'","''");
function sampleKey(id){let h=2166136261;for(const c of id){h^=c.charCodeAt(0);h=Math.imul(h,16777619);}return (h>>>0)%1000000000;}
const reader=createInterface({input:createReadStream(input,'utf8'),crlfDelay:Infinity}),writer=createWriteStream(output,{encoding:'utf8'});
let count=0;
for await(const line of reader){if(!line.trim())continue;const q=JSON.parse(line);if(q.review?.status!=='draft'||q.publish!==false)throw Error(`Refusing non-draft row ${q.id}.`);
 const values=[q.id,q.version||1,q.course,q.unit,q.topic,q.skill||'',q.type,JSON.stringify(q),CONTENT_VERSION,q.review.status,q.rights?.basis||'original',Number(Boolean(q.publish)),1,sampleKey(q.id)];
 const sqlValues=values.map(v=>typeof v==='number'?String(v):`'${escape(v)}'`).join(',');
 const sql=`INSERT INTO question_bank(id,version,course_id,unit,topic_id,skill_id,record_type,record_json,content_version,review_status,rights_basis,published,active,sample_key) VALUES(${sqlValues}) ON CONFLICT(id) DO UPDATE SET version=excluded.version,course_id=excluded.course_id,unit=excluded.unit,topic_id=excluded.topic_id,skill_id=excluded.skill_id,record_type=excluded.record_type,record_json=excluded.record_json,content_version=excluded.content_version,review_status=excluded.review_status,rights_basis=excluded.rights_basis,published=excluded.published,active=excluded.active,sample_key=excluded.sample_key,updated_at=CURRENT_TIMESTAMP;\n`;
 if(!writer.write(sql))await once(writer,'drain');count++;
}
writer.end();await once(writer,'finish');
console.log(`Prepared ${count} private bank rows in ${fileURLToPath(output)}; active bank version ${CONTENT_VERSION}.`);
