import { coverageReport } from '../lib/coverage.js';
const report=coverageReport();
for(const c of report.courses){console.log(`\n${c.name}`);for(const u of c.units)console.log(`  Unit ${u.unit}: ${u.questionCount} ${['apush','apworld'].includes(c.id)?'questions':'families + fixed items'} / ${u.reviewedCount} reviewed / ${u.blockers.length} blockers`);}
console.log(`\nPublic release gate: ${report.ready?'PASS':'BLOCKED — run with --json to inspect all outstanding requirements.'}`);
if(process.argv.includes('--json'))console.log(JSON.stringify(report,null,2));
if(process.argv.includes('--release')&&!report.ready)process.exitCode=1;
