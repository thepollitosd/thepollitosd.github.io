import { coverageReport } from '../lib/coverage.js';
const report=coverageReport();
for(const c of report.courses){console.log(`\n${c.name}`);for(const u of c.units)console.log(`  Unit ${u.unit}: ${u.questionCount} ${['apush','apworld'].includes(c.id)?'questions':'families + fixed items'} / ${u.reviewedCount} reviewed / ${u.blockers.length} blockers`);}
console.log(`\nContent coverage: ${report.ready?'complete':'in progress — run with --json to inspect outstanding work.'}`);
if(process.argv.includes('--json'))console.log(JSON.stringify(report,null,2));
