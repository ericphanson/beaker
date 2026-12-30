// Measures how fast the website is for somebody with a slow phone, and keeps a history of it. speed.jsonl gets a line for
// each run. docs/web-speed.md has tables of the medians, and explains what they mean.
//
//   node speed.mjs NAME [--site SITE] [--commit COMMIT] [--runs 3]
//   node speed.mjs            # only writes the tables again
//
// NAME is what the tables call this version, such as 0.8.0. SITE is the output of `just web-build` with the models
// (`python3 scripts/pages.py models SITE`), built from COMMIT. More runs of the same version are added to those before.

import { execFileSync } from 'node:child_process';
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, cpus, tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

const HISTORY = join(import.meta.dirname, 'speed.jsonl'), PAGE = join(import.meta.dirname, '../../docs/web-speed.md');
const LINES = ['poor', '4g'];

// `waits` has three numbers for each step of a visit: its seconds, the longest time in them in which nothing on the screen
// changed, and the MB that had been downloaded at its end.
const seconds = (...names) => ({ waits }) => names.reduce((sum, name) => sum + waits[name][0], 0);
const megabytes = name => ({ waits }) => waits[name][2];
const TIMES = {
  'Open': seconds('first visit'),
  'First page': seconds('first visit', 'photos of the first page'),
  'Later visit': seconds('later visit'),
  'First bird': seconds('photos are added', 'first bird'),
  'All names': seconds('photos are added', 'first bird', 'first name', 'all names and scores'),
  'Collage': seconds('first birds in a collage', 'complete collage'),
  'Standstill': ({ waits }) => Math.max(...Object.values(waits).map(([, still]) => still)),
};
const SIZES = { 'MB to open': megabytes('first visit'), 'MB in all': megabytes('complete collage'), 'Memory': ({ memory }) => memory };

// The runs of each version, in the order in which the versions were measured
const versions = () => {
  const runs = readFileSync(HISTORY, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
  return Object.values(Object.groupBy(runs, ({ commit, processor, browser }) => `${commit} ${processor} ${browser}`));
};
const median = all => {
  const [middle, sorted] = [(all.length - 1) / 2, [...all].sort((a, b) => a - b)];
  return (sorted[Math.floor(middle)] + sorted[Math.ceil(middle)]) / 2;
};
const shown = value => value.toFixed(value < 9.95 ? 1 : 0);
const on = ([{ processor, browser }]) => `${processor}, ${browser}`;

function writeTables() {
  let page = readFileSync(PAGE, 'utf8');
  // Sizes and memory hardly depend on the line.
  for (const [table, figures, lines] of [['poor', TIMES, ['poor']], ['4g', TIMES, ['4g']], ['sizes', SIZES, LINES]]) {
    const rows = versions().map((runs, k, all) => [
      `${runs[0].name}, ${runs[0].date}${k && on(runs) !== on(all[k - 1]) ? ` (${on(runs)})` : ''}`,
      ...Object.values(figures).map(of => shown(median(runs.filter(({ line }) => lines.includes(line)).map(of)))),
    ]);
    const cells = [['Version', ...Object.keys(figures)], ['---', ...Object.keys(figures).map(() => '---:')], ...rows];
    const start = `<!-- ${table}: written by speed.mjs -->\n`;
    const from = page.indexOf(start) + start.length;
    const text = cells.map(row => `| ${row.join(' | ')} |\n`).join('');
    page = page.slice(0, from) + text + page.slice(page.indexOf('<!-- end -->', from));
  }
  writeFileSync(PAGE, page);
}

function measure(name, { site, commit, runs }) {
  const [hash, date] = execFileSync('git', ['show', '-s', '--format=%h %cs', '--abbrev=7', commit]).toString().trim().split(' ');
  const processor = `${cpus()[0].model}, ${availableParallelism()} cores`;
  const folder = mkdtempSync(join(tmpdir(), 'speed-'));
  const json = join(folder, 'run.json');
  for (let k = 0; k < runs; k++) {
    for (const line of LINES) {
      console.log(`\n${name}, ${line}, run ${k + 1} of ${runs}`);
      const options = ['--line', line, '--slower', '4', '--short', '--json', json];
      execFileSync('node', [join(import.meta.dirname, 'waits.mjs'), site, ...options], { stdio: 'inherit' });
      const { browser, loop, memory, waits } = JSON.parse(readFileSync(json));
      const failed = waits.find(({ failed }) => failed);
      if (failed) throw new Error(`${failed.name}: ${failed.failed}`);
      const steps = Object.fromEntries(waits.map(({ name, wait, still, MB }) => [name, [wait, still, MB]]));
      const run = { name, date, commit: hash, line, processor, browser, loop: Math.round(loop), memory: Math.round(memory), waits: steps };
      appendFileSync(HISTORY, `${JSON.stringify(run)}\n`);
    }
  }
  rmSync(folder, { recursive: true });
}

function compare() {
  const [before, now] = versions().slice(-2);
  if (!now) return;
  console.log(`\n${now[0].name} compared to ${before[0].name}${on(before) === on(now) ? '' : ', which was measured on another computer'}`);
  for (const line of LINES) {
    for (const [figure, of] of Object.entries({ ...TIMES, ...SIZES })) {
      const [old, value] = [before, now].map(runs => median(runs.filter(run => run.line === line).map(of)));
      const change = `${(100 * (value / old - 1)).toFixed()}%`;
      console.log(`  ${line.padEnd(5)}${figure.padEnd(12)}${shown(old).padStart(6)} → ${shown(value).padStart(5)}${change.padStart(7)}`);
    }
  }
}

const { positionals: [name], values } = parseArgs({
  allowPositionals: true,
  options: {
    site: { type: 'string', default: 'target/site' }, commit: { type: 'string', default: 'HEAD' }, runs: { type: 'string', default: '3' },
  },
});
if (name) measure(name, values);
writeTables();
if (name) compare();
