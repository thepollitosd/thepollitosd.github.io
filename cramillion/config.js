const productionOrigin = 'https://cramillion-rooms.diegobarriosb10.workers.dev';
const local = ['127.0.0.1','localhost'].includes(globalThis.location?.hostname);
export const config = Object.freeze({ multiplayerOrigin: local ? 'http://127.0.0.1:8787' : productionOrigin, preview: true });
