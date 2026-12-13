export const KEY = 'cramillion-progress-v1';
export const accessories = [
  { id:'none', name:'No accessory', color:'#d6e8f2', description:'Classic krill look.', available:()=>true },
  { id:'sunglasses', name:'Pixel sunglasses', color:'#77dff4', description:'Answer 10 questions.', available:t=>t.correct>=10 },
  { id:'cowboy', name:'Cowboy hat', color:'#d8a264', description:'Complete a perfect dive.', available:t=>t.perfect>0 },
  { id:'crown', name:'Tiny crown', color:'#ffe27b', description:'Reach 5,000 m.', available:t=>t.best>=5000 },
  { id:'headphones', name:'Headphones', color:'#c7a0ff', description:'Answer 40 questions.', available:t=>t.correct>=40 },
  { id:'flower', name:'Sea flower', color:'#ff8cab', description:'Complete 3 daily dives.', available:t=>t.dailies>=3 },
  { id:'scarf', name:'Coral scarf', color:'#ff718d', description:'Answer 20 questions.', available:t=>t.correct>=20 }
];
export const boatStyles = [
  {id:'classic',name:'Classic skiff',color:'#365a6b',accent:'#f75a86',description:'The original Mathillion boat.',available:()=>true},
  {id:'coral',name:'Coral runner',color:'#cb6c78',accent:'#ffe0a3',description:'Answer 15 questions.',available:t=>t.correct>=15},
  {id:'gold',name:'Golden vessel',color:'#a77a32',accent:'#ffe27b',description:'Complete a perfect dive.',available:t=>t.perfect>0},
  {id:'deep',name:'Deep sea vessel',color:'#305b89',accent:'#92baff',description:'Reach 8,000 m.',available:t=>t.best>=8000},
  {id:'mint',name:'Sea glass vessel',color:'#418779',accent:'#b2f5cf',description:'Answer 60 questions.',available:t=>t.correct>=60}
];
export const trailStyles = [
  { id: 'bubbles', name: 'Bubble trail', color: '#9deeff', description: 'A stream of tiny bubbles.' },
  { id: 'stardust', name: 'Stardust', color: '#ffe69b', description: 'Bright pixel sparkles.' },
  { id: 'coral', name: 'Coral sparks', color: '#ff8cab', description: 'A little pink shimmer.' },
  { id: 'none', name: 'No trail', color: '#a2b8d3', description: 'A clean, quiet dive.' }
];
export const fresh = () => ({ version: 1, displayName:'Diver', questions: {}, runs: [], cards: {}, skin: 'classic', accessory:'none', boat:'classic', imported: false, importedTotals: { correct: 0, best: 0, perfect: 0, dailies: 0 }, settings: { sound: true, reducedMotion: false, highContrast: false, depthMarkers: true, trail: 'bubbles' } });
export function load(storage) {
  try {
    const p = JSON.parse(storage.getItem(KEY)), clean=fresh();
    if (!p || p.version !== 1) return clean;
    if(typeof p.displayName==='string')clean.displayName=p.displayName.trim().slice(0,24)||'Diver';
    const object=x=>x&&typeof x==='object'&&!Array.isArray(x);
    if(object(p.questions))clean.questions=Object.fromEntries(Object.entries(p.questions).filter(([,q])=>object(q)&&Number.isFinite(q.attempts)&&Number.isFinite(q.correct)&&q.attempts>=0&&q.correct>=0&&typeof q.questionId==='string'));
    if(Array.isArray(p.runs))clean.runs=p.runs.filter(r=>object(r)&&Number.isFinite(r.depth)&&r.depth>=0&&Number.isFinite(r.n)&&typeof r.mode==='string').map(r=>({...r,units:Array.isArray(r.units)?r.units.filter(n=>Number.isInteger(n)&&n>0):[]})).slice(-500);
    if(object(p.cards))clean.cards=Object.fromEntries(Object.entries(p.cards).filter(([,v])=>typeof v==='boolean'));
    if(object(p.importedTotals))for(const k of Object.keys(clean.importedTotals))if(Number.isFinite(p.importedTotals[k])&&p.importedTotals[k]>=0)clean.importedTotals[k]=p.importedTotals[k];
    if(object(p.settings)) {
      for(const k of ['sound','reducedMotion','highContrast','depthMarkers'])if(typeof p.settings[k]==='boolean')clean.settings[k]=p.settings[k];
      if(trailStyles.some(x=>x.id===p.settings.trail))clean.settings.trail=p.settings.trail;
    }
    if(skins.some(s=>s.id===p.skin))clean.skin=p.skin;
    if(accessories.some(s=>s.id===p.accessory))clean.accessory=p.accessory;
    if(boatStyles.some(s=>s.id===p.boat))clean.boat=p.boat;
    clean.imported=p.imported===true;return clean;
  } catch { return fresh(); }
}
export function save(storage, p) { try { storage.setItem(KEY, JSON.stringify(p)); return true; } catch { return false; } }
export function record(p, q, result, now = Date.now()) {
  const id = q.templateId || q.id, key = `${q.courseId}:${id}`;
  const prev = p.questions[key] || { attempts: 0, correct: 0, courseId: q.courseId, unit: q.unit, topic: q.topic, skill: q.skill, questionId: id };
  const streak = result.correct ? (prev.streak || 0) + 1 : 0;
  p.questions[key] = { ...prev, attempts: prev.attempts + 1, correct: prev.correct + Number(result.correct), missed: !result.correct, streak, due: now + (result.correct ? Math.min(30, 2 ** Math.min(5, streak)) * 86400000 : 0) };
}
export function totals(p) { return { correct: Object.values(p.questions).reduce((s, q) => s + (Number(q.correct) || 0), 0) + p.importedTotals.correct, best: Math.max(p.importedTotals.best, 0, ...p.runs.map(r => r.depth)), perfect: p.importedTotals.perfect + p.runs.filter(r => r.perfect).length, dailies: p.importedTotals.dailies + new Set(p.runs.filter(r => r.mode === 'daily' && r.complete).map(r => r.date)).size }; }
export const skins = [{ id: 'classic', name: 'Classic', color: '#ff597d', available: () => true, requirement: 'Your first krill' }, { id: 'gold', name: 'Golden', color: '#ffe27b', available: t => t.perfect > 0, requirement: 'Perfect 7-question dive' }, { id: 'glacial', name: 'Glacial', color: '#99f4fd', available: t => t.correct >= 25, requirement: '25 correct answers' }, { id: 'abyssal', name: 'Abyssal', color: '#c7a0ff', available: t => t.best >= 10000, requirement: 'Reach 10,000 m' }, { id: 'pearl', name: 'Pearl', color: '#f4f7ff', available: t => t.dailies >= 5, requirement: 'Complete 5 daily dives' }, { id: 'emerald', name: 'Emerald', color: '#9ef9bd', available: t => t.correct >= 75, requirement: '75 correct answers' }];
export function importMathillion(p, storage) {
  if (p.imported) return false;
  let old; try { old = JSON.parse(storage.getItem('mathillion-expedition-v1')); } catch { return false; }
  if (!old || !Array.isArray(old.runs)) return false;
  const runs = old.runs.filter(r => Number.isFinite(r.ok) && Number.isFinite(r.depth));
  p.importedTotals = { correct: runs.reduce((s, r) => s + Math.max(0, r.ok), 0), best: Math.max(0, ...runs.map(r => r.depth)), perfect: runs.filter(r => r.perfect).length, dailies: Object.keys(old.daily || {}).length };
  if (skins.some(s => s.id === old.skin && s.available(totals(p)))) p.skin = old.skin;
  p.imported = true; return true;
}
