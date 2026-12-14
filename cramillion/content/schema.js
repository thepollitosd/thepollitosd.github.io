// Compact interchange format for teacher supplied questions. JSONL is one
// QuestionRecord per line; structured stimulus passages are stored once and
// referenced by stimulusId. See question-bank.schema.json for validation rules.
export const QUESTION_SCHEMA_VERSION='1.2';
export const SUPPORTED_QUESTION_SCHEMA_VERSIONS=['1.1','1.2'];

export function validateQuestionRecord(q,{catalog}={}){
 const errors=[];
 const need=(ok,path,message)=>{if(!ok)errors.push({path,message});};
 need(q&&typeof q==='object'&&!Array.isArray(q),'$','record must be an object');
 if(!q||typeof q!=='object'||Array.isArray(q))return errors;
 need(SUPPORTED_QUESTION_SCHEMA_VERSIONS.includes(q.v),'v',`expected schema ${SUPPORTED_QUESTION_SCHEMA_VERSIONS.join(' or ')}`);
 need(typeof q.id==='string'&&/^[a-z0-9][a-z0-9._-]{2,100}$/.test(q.id),'id','use a stable lowercase id');
 need(typeof q.course==='string'&&(!catalog||catalog.some(c=>c.id===q.course)),'course','unknown course id');
 need(Number.isInteger(q.unit)&&q.unit>0,'unit','unit or portfolio section must be a positive integer');
 need(typeof q.topic==='string'&&q.topic.length>0,'topic','topic id is required');
 need(['mcq','multi_select','numeric','expression','short_text','ordering','matching','table','graph','diagram','stimulus_set','free_response','audio','image','interactive','template'].includes(q.type),'type','unsupported type');
 need(typeof q.prompt==='string'&&q.prompt.length>0,'prompt','prompt is required');
 if(q.generator){
  need(q.v==='1.2','generator','data-driven generators require question schema 1.2');
  need(q.type==='template','generator','generator records use type "template"');
  need(typeof q.generator.id==='string'&&/^[a-z0-9][a-z0-9._-]{2,100}$/.test(q.generator.id),'generator.id','use a stable template id');
  need(Number.isInteger(q.generator.version)&&q.generator.version>0,'generator.version','positive template version required');
  need(q.generator.parameters&&typeof q.generator.parameters==='object'&&!Array.isArray(q.generator.parameters),'generator.parameters','parameters must be an object');
  const kinds=['integer','decimal','choice','chemical_equation','chemical_formula','chemical_species','quantity','date','entity','text','passage','dataset','coordinate','vector','function','code','language_form','pitch','rhythm'];
  for(const [name,p] of Object.entries(q.generator.parameters||{})){
   need(/^[a-z][a-zA-Z0-9_]*$/.test(name),`generator.parameters.${name}`,'parameter names use identifier syntax');
   need(kinds.includes(p?.type),`generator.parameters.${name}.type`,`unsupported parameter type; use ${kinds.join(', ')}`);
   if(['integer','decimal'].includes(p?.type))need(Number.isFinite(p.min)&&Number.isFinite(p.max)&&p.min<=p.max,`generator.parameters.${name}`,'numeric parameters need finite min/max bounds');
   if(p?.type==='integer')need(Number.isInteger(p.min)&&Number.isInteger(p.max),`generator.parameters.${name}`,'integer bounds must be whole numbers');
   if(p?.step!==undefined)need(Number.isFinite(p.step)&&p.step>0,`generator.parameters.${name}.step`,'step must be a positive finite number');
   if(['choice','chemical_equation','chemical_formula','entity','text','passage','dataset','function','code','language_form','pitch','rhythm'].includes(p?.type))need(Array.isArray(p.values)&&p.values.length>0,`generator.parameters.${name}.values`,'provide a nonempty reviewed value set');
   if(p?.type==='chemical_species')need(typeof p.equation==='string'&&['reactants','products'].includes(p.side),`generator.parameters.${name}`,'chemical species must derive from a prior equation parameter and select reactants or products');
   if(p?.type==='chemical_equation')need(p.values.every(v=>typeof v.id==='string'&&typeof v.equation==='string'&&v.balanced===true&&Array.isArray(v.reactants)&&v.reactants.length&&Array.isArray(v.products)&&v.products.length&&[...v.reactants,...v.products].every(s=>typeof s.formula==='string'&&Number.isInteger(s.coefficient)&&s.coefficient>0)),`generator.parameters.${name}.values`,'equations need a stable id, balanced flag, and species with positive integer coefficients on both sides');
   if(p?.type==='quantity')need(['integer','decimal'].includes(p.valueType)&&typeof p.unit==='string'&&Number.isFinite(p.min)&&Number.isFinite(p.max),`generator.parameters.${name}`,'quantity needs numeric valueType, unit, min, and max');
  }
  need(Array.isArray(q.generator.constraints), 'generator.constraints','constraints must be a list');
  const constraintOps=['eq','neq','lt','lte','gt','gte','in','nonzero','integer','range','all','any','not'];
  for(const [i,c] of (q.generator.constraints||[]).entries())need(constraintOps.includes(c?.op),`generator.constraints.${i}.op`,`unsupported constraint; use ${constraintOps.join(', ')}`);
  need(typeof q.generator.prompt==='string'&&q.generator.prompt.includes('{{'),'generator.prompt','template prompt must contain named parameter tokens such as {{amount}}');
  need(q.generator.answer&&typeof q.generator.answer==='object'&&['numeric','expression','choice','text','self_review'].includes(q.generator.answer.type),'generator.answer','define a supported answer type');
  need(typeof q.generator.explanation==='string'&&q.generator.explanation.length>0,'generator.explanation','define the worked explanation template');
 }
 if(q.math)need(['plain','latex','mixed'].includes(q.math.format),'math.format','use plain, latex, or mixed formatting');
 if(q.math?.format==='latex')need(typeof q.math.prompt==='string'&&q.math.prompt.length>0,'math.prompt','provide prompt text with LaTeX delimiters');
 if(q.math?.variables)need(Array.isArray(q.math.variables)&&q.math.variables.every(v=>typeof v==='string'),'math.variables','variables must be a list of strings');
 if(q.plot){
  need(['cartesian','parametric','polar','number_line','bar','scatter','histogram','box','free_body','motion','energy','custom'].includes(q.plot.kind),'plot.kind','unsupported plot kind');
  need(typeof q.plot.alt==='string'&&q.plot.alt.length>0,'plot.alt','accessible graph description required');
  if(['cartesian','parametric','polar','number_line'].includes(q.plot.kind)){
   need(Array.isArray(q.plot.xRange)&&q.plot.xRange.length===2&&q.plot.xRange.every(Number.isFinite)&&q.plot.xRange[0]<q.plot.xRange[1],'plot.xRange','provide increasing finite x bounds');
   need(Array.isArray(q.plot.yRange)&&q.plot.yRange.length===2&&q.plot.yRange.every(Number.isFinite)&&q.plot.yRange[0]<q.plot.yRange[1],'plot.yRange','provide increasing finite y bounds');
  }
  need(Array.isArray(q.plot.series)&&q.plot.series.length>0,'plot.series','at least one plotted series is required');
  for(const [i,s] of (q.plot.series||[]).entries()){
   need(typeof s.label==='string'&&s.label.length>0,`plot.series.${i}.label`,'series label is required');
   need((typeof s.expression==='string'&&s.expression.length>0)||(Array.isArray(s.points)&&s.points.length>=2),'plot.series','series needs a supported expression or at least two points');
   if(s.points)need(s.points.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)),`plot.series.${i}.points`,'each point must be a finite [x,y] pair');
  }
 }
 if(q.diagram)need(typeof q.diagram.alt==='string'&&q.diagram.alt.length>0,'diagram.alt','accessible diagram description required');
 if(q.media)for(const [i,m] of q.media.entries()){
  need(['image','audio','video','notation','data'].includes(m.kind),`media.${i}.kind`,'unsupported media kind');
  need(typeof m.alt==='string'&&m.alt.length>0,`media.${i}.alt`,'media alternative text is required');
  if(['image','audio','video'].includes(m.kind))need(typeof m.src==='string'&&m.src.length>0,`media.${i}.src`,'media source is required');
 }
 if(['mcq','multi_select'].includes(q.type)){
  need(Array.isArray(q.choices)&&q.choices.length>=2,'choices','at least two choices are required');
  need(Array.isArray(q.answer?.correct)&&q.answer.correct.length>=1,'answer.correct','use stable choice ids for the answer');
  const ids=new Set((q.choices||[]).map(c=>c.id));
  need(ids.size===(q.choices||[]).length,'choices','choice ids must be unique');
  for(const id of q.answer?.correct||[])need(ids.has(id),'answer.correct',`unknown choice id: ${id}`);
 }
 if(q.type==='numeric')need(typeof q.answer?.value==='number'&&Number.isFinite(q.answer.value),'answer.value','finite numeric answer required');
 if(['expression','short_text'].includes(q.type))need(typeof q.answer?.value==='string'||Array.isArray(q.answer?.accepted),'answer','provide canonical or accepted answers');
 if(q.type==='free_response')need(Array.isArray(q.rubric)&&q.rubric.length>0,'rubric','self-review rubric required');
 need(q.source&&typeof q.source.title==='string','source','record item-level source title');
 if(q.review?.status!=='draft')need(typeof q.source?.url==='string'&&q.source.url.length>0,'source.url','reviewed or approved records require an item-level source URL');
 need(q.source?.itemVerified===true||q.review?.status!=='approved','source.itemVerified','approved records require item-level source verification');
 need(['original','public_domain','open_license','permission_granted','teacher_owned','restricted'].includes(q.rights?.basis),'rights.basis','rights basis is required');
 if(['open_license','permission_granted','teacher_owned'].includes(q.rights?.basis))need(typeof q.rights?.evidence==='string'&&q.rights.evidence.length>4,'rights.evidence','record license or permission evidence');
 if(q.rights?.basis==='restricted')need(q.publish===false,'publish','restricted records must be excluded from public build');
 need(['draft','reviewed','approved'].includes(q.review?.status),'review.status','review status is required');
 need(Array.isArray(q.review?.by),'review.by','reviewer names must be an array');
 if(q.review?.status!=='draft')need(q.review.by.length>0,'review.by','reviewed or approved records require named content reviewer(s)');
 return errors;
}

export function questionRecordToRuntime(q){
 const base={id:q.id,version:q.version||1,courseId:q.course,unit:q.unit,topic:q.topic,skill:q.skill||'',review:q.review.status==='approved'?'reviewed':q.review.status==='reviewed'?'reviewed':'draft',prompt:q.math?.format==='latex'?q.math.prompt:q.prompt,math:q.math||null,source:{title:q.source.title,url:q.source.url,rights:q.rights,reviewedBy:q.review.by,reviewedAt:q.review.date},...(q.stimulus?{stimulus:q.stimulus}:{}),...(q.media?{media:q.media}:{}),...(q.plot?{plot:q.plot}:{}),...(q.diagram?{diagram:q.diagram}:{}),...(q.rubric?{rubric:q.rubric}:{})};
 if(q.type==='mcq'||q.type==='multi_select')return {...base,choices:q.choices.map(c=>({id:c.id,label:c.text})),answer:{type:'choice',value:q.answer.correct[0]}};
 if(q.type==='numeric')return {...base,answer:{type:'number',value:q.answer.value,...(q.answer.tolerance?{absoluteTolerance:q.answer.tolerance}:{}),...(q.answer.sigfigs?{sigFigs:q.answer.sigfigs}:{})}};
 if(q.type==='expression')return {...base,answer:{type:'expression',value:q.answer.value,vars:q.answer.variables||['x']}};
 if(q.type==='short_text')return {...base,answer:{type:'text',values:[q.answer.value,...(q.answer.accepted||[])]}};
 if(q.type==='free_response')return {...base,answer:null};
 return {...base,answer:q.answer||null};
}

export function runtimeToQuestionRecord(q){
 const choices=(q.choices||[]).map(c=>({id:c.id,text:c.label}));
 let type='mcq',answer={correct:[q.answer?.value]};
 if(q.answer?.type==='number'){type='numeric';answer={value:q.answer.value,...(q.answer.absoluteTolerance?{tolerance:q.answer.absoluteTolerance}:{}),...(q.answer.sigFigs?{sigfigs:q.answer.sigFigs}:{})};}
 else if(q.answer?.type==='expression'){type='expression';answer={value:q.answer.value,variables:q.answer.vars||['x']};}
 else if(q.answer?.type==='text'){type='short_text';answer={value:q.answer.values?.[0]||'',accepted:q.answer.values?.slice(1)||[]};}
 else if(!q.answer){type='free_response';answer={};}
 return {v:QUESTION_SCHEMA_VERSION,id:q.id,version:q.version||1,course:q.courseId,unit:q.unit,topic:q.topic,skill:q.skill||'',type,prompt:q.prompt,...(q.math?{math:q.math}:{}),...(q.stimulus?{stimulus:q.stimulus}:{}),...(choices.length?{choices}:{}),answer,...(q.explanation?{explanation:q.explanation}:{}),...(q.rubric?{rubric:q.rubric}:{}),...(q.plot?{plot:q.plot}:{}),...(q.diagram?{diagram:q.diagram}:{}),...(q.media?{media:q.media}:{}),source:{title:q.source?.title||'Unverified source',url:q.source?.url||'https://apcentral.collegeboard.org/',...(q.source?.itemVerified?{itemVerified:true}:{})},rights:{basis:'original',notes:'Legacy authored content; rights and source require item-level verification.'},review:{status:'draft',by:['legacy content import']},publish:false};
}
