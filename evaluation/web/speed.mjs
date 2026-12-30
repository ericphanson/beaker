// Measures how fast the website is for somebody with a slow phone, and keeps a history of it. speed.jsonl gets a line for
// each run. docs/web-speed.md has tables of the medians, and explains what they mean. Needs Linux with at least 3 cores.
//
//   node speed.mjs NAME [--site SITE] [--commit COMMIT] [--runs 3]
//   node speed.mjs            # only writes the tables again
//
// NAME is what the tables call this version, such as 0.8.0. SITE is the output of `just web-build` with the models
// (`python3 scripts/pages.py models SITE`). It says from which commit it was built. --commit is for sites that don't, which
// are those of before 0.9. More runs of the same version are added to those before.

import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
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
const SIZES = {
  'MB to open': megabytes('first visit'),
  'MB in all': megabytes('complete collage'),
  'Memory': ({ memory }) => memory,
};

const on = ({ processor, browser }) => `${processor}, ${browser}`;
const key = run => [run.name, run.commit, on(run)].join();
// The runs of each version, oldest version first
const versions = () => {
  const runs = readFileSync(HISTORY, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
  return [...Map.groupBy(runs, key).values()].sort(([a], [b]) => new Date(a.time) - new Date(b.time));
};
const median = all => {
  const [middle, sorted] = [(all.length - 1) / 2, [...all].sort((a, b) => a - b)];
  return (sorted[Math.floor(middle)] + sorted[Math.ceil(middle)]) / 2;
};
const shown = value => value.toFixed(value < 9.95 ? 1 : 0);

function writeTables() {
  let page = readFileSync(PAGE, 'utf8');
  // On a fast line, files that the page doesn't need yet have arrived as well when it opens.
  for (const [table, figures, line] of [['poor', TIMES, 'poor'], ['4g', TIMES, '4g'], ['sizes', SIZES, 'poor']]) {
    const rows = versions().map(([run, ...others], k, [[first]]) => [
      `${run.name}, ${run.time.slice(0, 10)}${on(run) === on(first) ? '' : ` (${on(run)})`}`,
      ...Object.values(figures).map(of => shown(median([run, ...others].filter(run => run.line === line).map(of)))),
    ]);
    const cells = [['Version', ...Object.keys(figures)], ['---', ...Object.keys(figures).map(() => '---:')], ...rows];
    const start = `<!-- ${table}: written by speed.mjs -->\n`;
    const from = page.indexOf(start) + start.length;
    const text = cells.map(row => `| ${row.join(' | ')} |\n`).join('');
    page = page.slice(0, from) + text + page.slice(page.indexOf('<!-- end -->', from));
  }
  writeFileSync(PAGE, page);
}

// Which commit the site was built from, and when that was made
function origin({ site, commit }) {
  const file = join(site, 'commit.txt');
  if (commit) return execFileSync('git', ['show', '-s', '--format=%h %cI', '--abbrev=7', commit]).toString().trim().split(' ');
  if (!existsSync(file)) throw new Error(`${file} is missing, so build the site again or use --commit`);
  const [hash, time, ...changes] = readFileSync(file, 'utf8').trim().split(' ');
  if (changes.length) throw new Error(`The site was built from ${hash} with changes. Commit them and build it again`);
  return [hash, time];
}

function measure(name, values) {
  const [commit, time] = origin(values);
  const folder = mkdtempSync(join(tmpdir(), 'speed-'));
  const json = join(folder, 'run.json');
  let measured;
  for (let k = 0; k < values.runs; k++) {
    const runs = LINES.map(line => {
      console.log(`\n${name}, ${line}, run ${k + 1} of ${values.runs}`);
      // Beaker chooses its number of threads by the number of cores.
      const command = ['-c', '0-2', 'node', join(import.meta.dirname, 'waits.mjs'), values.site];
      execFileSync('taskset', [...command, '--line', line, '--slower', '4', '--short', '--json', json], { stdio: 'inherit' });
      const run = JSON.parse(readFileSync(json));
      const waits = Object.fromEntries(run.waits.map(({ name, wait, still, MB }) => [name, [wait, still, MB]]));
      const [loop, memory] = [run.loop, run.memory].map(Math.round);
      return { name, commit, time, line, processor: cpus()[0].model, browser: run.browser, loop, memory, waits };
    });
    appendFileSync(HISTORY, runs.map(run => `${JSON.stringify(run)}\n`).join(''));
    measured = key(runs[0]);
  }
  rmSync(folder, { recursive: true });
  return measured;
}

// Shows what has changed since the version before, and how much the runs of each differ
function compare(measured) {
  const all = versions(), k = all.findIndex(([run]) => key(run) === measured), now = all[k];
  const before = all.slice(0, k).findLast(([run]) => on(run) === on(now[0]));
  if (!before) return console.log(`\nNo version before ${now[0].name} was measured with ${on(now[0])}`);
  console.log(`\n${now[0].name} compared to ${before[0].name}: median (lowest to highest)`);
  for (const line of LINES) {
    for (const [figure, of] of Object.entries({ ...TIMES, ...SIZES, 'Test loop': ({ loop }) => loop })) {
      const both = [before, now].map(runs => runs.filter(run => run.line === line).map(of));
      const [old, value] = both.map(median);
      const cells = both.map(all => `${shown(median(all))} (${shown(Math.min(...all))} to ${shown(Math.max(...all))})`.padEnd(22));
      console.log(`  ${line.padEnd(5)}${figure.padEnd(12)}${cells.join(' → ')}${(100 * (value / old - 1)).toFixed().padStart(4)}%`);
    }
  }
  console.log('The test loop shows how fast the processor was. If that has changed, so have the times.');
}

const { positionals: [name], values } = parseArgs({
  allowPositionals: true,
  options: { site: { type: 'string', default: 'target/site' }, commit: { type: 'string' }, runs: { type: 'string', default: '3' } },
});
const measured = name && measure(name, values);
writeTables();
if (measured) compare(measured);
