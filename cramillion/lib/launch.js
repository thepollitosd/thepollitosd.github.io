// December 13, 2026 at 4:00 PM Pacific Standard Time.
export const LAUNCH_AT = Date.parse('2026-12-14T00:00:00Z');
export const launchOpen = (now = Date.now()) => now >= LAUNCH_AT;
export function launchCountdown(now = Date.now()) {
 const seconds = Math.max(0, Math.ceil((LAUNCH_AT - now) / 1000));
 const hours = Math.floor(seconds / 3600);
 const minutes = Math.floor((seconds % 3600) / 60);
 const remainingSeconds = seconds % 60;
 return [hours, minutes, remainingSeconds].map(value => String(value).padStart(2, '0')).join(':');
}
