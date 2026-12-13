import { writeFile } from 'node:fs/promises';
import { historyFacts } from '../content/history-facts.js';
import { seeded,shuffle } from '../lib/random.js';
// Authoring-time compilation only. The browser consumes a fixed question bank.
const types=[
 {key:'description',skill:'Developments and processes',field:3,prompt:e=>`Which description best characterizes ${e[1]}?`},
 {key:'context',skill:'Contextualization',field:4,prompt:e=>`Which context most directly helps explain ${e[1]}?`},
 {key:'effect',skill:'Making connections',field:5,prompt:e=>`Which consequence is most closely associated with ${e[1]}?`},
 {key:'chronology',skill:'Developments and processes',field:2,prompt:e=>`When did ${e[1]} occur or develop?`}
];
const items=historyFacts.flatMap((text,index)=>{
 const records=text.trim().split('\n').map(line=>line.split('|'));
 if(records.length<25||records.some(r=>r.length<6||r.length>7||r[6]&&(!Number.isInteger(Number(r[6]))||Number(r[6])<1)))throw Error(`Unit ${index+1} needs at least 25 complete six-field records (optional seventh version field).`);
 return records.flatMap((entry,j)=>types.map(type=>{
  const id=`apush-u${index+1}-fact${String(j+1).padStart(2,'0')}-${type.key}`;
  const correct=entry[type.field],others=[...new Set(records.map(e=>e[type.field]))].filter(value=>value!==correct);
  const distractors=shuffle(others,seeded(id)).slice(0,3);
  if(distractors.length!==3)throw Error(`${id}: insufficient distinct distractors`);
  return {id,version:Number(entry[6]||1),courseId:'apush',unit:index+1,topic:entry[0],skill:type.skill,review:'draft',prompt:type.prompt(entry),choices:[correct,...distractors].map((label,i)=>({id:String(i),label})),answer:{type:'choice',value:'0'},explanation:`${entry[1]} (${entry[2]}): ${entry[3]}. Context: ${entry[4]}. Consequence: ${entry[5]}.`,source:{title:'Original Cramillion fact sheet; verify against the AP framework and historical references before review',url:'https://openstax.org/details/books/us-history',itemVerified:false},authoringRecord:`history-facts.js:unit${index+1}:record${j+1}:${type.key}`};
 }));
});
await writeFile(new URL('../content/history-expanded.js',import.meta.url),`// Compiled fixed APUSH bank. Edit history-facts.js, then run npm run content:build.\nexport const expandedHistory = ${JSON.stringify(items,null,2)};\n`);
console.log(`Compiled ${items.length} distinct draft items; no item is marked reviewed.`);
