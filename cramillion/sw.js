const VERSION='2026.12.13-launch.2',ROOT=new URL('./',self.location.href),PREFIX=`cramillion:${ROOT.href}:`,CACHE=PREFIX+VERSION;
const FILES=['./','index.html','styles.css','launch.css','math-input.css','mathillion.css','navigation.css','course-switcher.css','app.js','config.js','manifest.webmanifest','lib/random.js','lib/launch.js','lib/presentation.js','lib/worked-steps.js','lib/math-render.js','lib/math-input.js','lib/ocean-world.js','lib/brand.js','lib/navigation.js','lib/grading.js','lib/expressions.js','lib/progress.js','lib/audio.js','lib/ocean.js','lib/diagrams.js','lib/questions.js','lib/coverage.js','lib/rooms-client.js','content/catalog.js','content/reviews.js','content/templates.js','content/physics-templates.js','content/domain-templates.js','content/concepts.js','content/history.js','content/world-history.js','content/history-expanded.js','content/stimuli.js','content/guides.js','content/study-material.js','../mathillion/icons/favicon.svg','../mathillion/icons/favicon.ico','../mathillion/icons/icon-48.png','../mathillion/icons/icon-180.png','../mathillion/icons/icon-192.png','../mathillion/icons/icon-512.png'];
const URLS=new Set(FILES.map(file=>new URL(file,ROOT).href));
self.addEventListener('install',event=>{event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(FILES.map(file=>new Request(new URL(file,ROOT),{cache:'reload'})))).then(()=>self.skipWaiting()));});
self.addEventListener('activate',event=>{event.waitUntil((async()=>{for(const key of await caches.keys())if(key.startsWith(PREFIX)&&key!==CACHE)await caches.delete(key);await self.clients.claim();})());});
self.addEventListener('fetch',event=>{
 if(event.request.method!=='GET')return;
 const url=new URL(event.request.url);url.search='';url.hash='';
 if(!URLS.has(url.href))return;
 event.respondWith((async()=>{const cache=await caches.open(CACHE);if(event.request.mode==='navigate'){try{const response=await fetch(event.request);if(response.ok)await cache.put(url.href,response.clone());return response;}catch{return await cache.match(url.href)||await cache.match(new URL('index.html',ROOT).href)||Response.error();}}return await cache.match(url.href)||fetch(event.request);})());
});
