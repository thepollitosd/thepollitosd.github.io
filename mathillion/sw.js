// Mathillion — folder-scoped offline shell. No other GitHub Pages paths are intercepted.
const VERSION = "0b8e067702f1";
const ROOT = new URL('./',self.location.href).href;
const PREFIX = 'mathillion:' + ROOT + ':';
const CACHE = PREFIX + VERSION;
const FILES = ["./", "./index.html", "./about.html", "./manifest.webmanifest", "./icons/favicon.ico", "./icons/favicon.svg", "./icons/icon-180.png", "./icons/icon-192.png", "./icons/icon-48.png", "./icons/icon-512.png", "./icons/icon-maskable-512.png", "./icons/social-card.png"];
const URLS = new Set(FILES.map(p=>new URL(p,ROOT).href));
self.addEventListener('install',event=>{event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(FILES.map(p=>new Request(new URL(p,ROOT),{cache:'reload'})))));});
self.addEventListener('activate',event=>{event.waitUntil((async()=>{for(const key of await caches.keys())if(key.startsWith(PREFIX)&&key!==CACHE)await caches.delete(key);await self.clients.claim();})());});
self.addEventListener('fetch',event=>{
  if(event.request.method!=='GET')return;
  const url = new URL(event.request.url); if(url.origin!==self.location.origin)return;
  const key = new URL(url.href);key.search='';key.hash='';
  if(!URLS.has(key.href))return;
  event.respondWith((async()=>{
    const cache = await caches.open(CACHE);
    if(event.request.mode==='navigate'){
      try{const response=await fetch(event.request);if(response.ok&&response.type==='basic'){await cache.put(key.href,response.clone());}return response;}catch(e){return (await cache.match(key.href))||(await cache.match(new URL('index.html',ROOT)))||Response.error();}
    }
    const cached=await cache.match(key.href);if(cached)return cached;
    const response=await fetch(event.request);if(response.ok&&response.type==='basic')await cache.put(key.href,response.clone());return response;
  })());
});
