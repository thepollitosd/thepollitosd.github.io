export function seeded(seed) {
  let h = 2166136261;
  for (const ch of String(seed)) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619); }
  return () => { h += 0x6D2B79F5; let t = h; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
export const integer = (rng, min, max) => min + Math.floor(rng() * (max - min + 1));
export function shuffle(items, rng) { const a = [...items]; for (let i = a.length - 1; i > 0; i--) { const j = integer(rng, 0, i); [a[i], a[j]] = [a[j], a[i]]; } return a; }
