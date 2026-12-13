// Local preview connects to the local Worker. Set productionOrigin only after deployment.
const productionOrigin = '';
const local = ['127.0.0.1','localhost'].includes(globalThis.location?.hostname);
export const config = Object.freeze({ multiplayerOrigin: local ? 'http://127.0.0.1:8787' : productionOrigin, preview: true });
