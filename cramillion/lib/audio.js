let context;
export function tone(correct, enabled = true) {
  if (!enabled) return;
  try { context ||= new (window.AudioContext || window.webkitAudioContext)(); context.resume(); const osc = context.createOscillator(), gain = context.createGain(); osc.type = 'square'; osc.frequency.setValueAtTime(correct ? 440 : 160, context.currentTime); osc.frequency.exponentialRampToValueAtTime(correct ? 880 : 100, context.currentTime + .12); gain.gain.setValueAtTime(.025, context.currentTime); gain.gain.exponentialRampToValueAtTime(.001, context.currentTime + .16); osc.connect(gain).connect(context.destination); osc.start(); osc.stop(context.currentTime + .18); } catch { /* Sound is optional. */ }
}
