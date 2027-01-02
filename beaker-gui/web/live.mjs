// Visits the website like somebody who comes for the first time, on a phone and on a computer, and says what is wrong. pages.yml runs
// it after each deployment. It works with every address, also that of a preview or of serve.mjs:
//
//   node live.mjs ADDRESS [--commit COMMIT] [--device phone|computer] [--shots DIRECTORY]
//
// With a commit, it first waits until the site has that version. --shots keeps a picture of the page for everything that was wrong.
//
// Nothing here waits for a time, only for `calm` or for a condition. Controls are found by their names, as a screen reader says them.

import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import playwright from 'playwright';
import { calm, frames } from './orders.mjs';

const DEVICES = {
  phone: { browser: 'webkit', viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true },
  computer: { browser: 'chromium', viewport: { width: 1280, height: 800 } },
};
const PHOTO = join(import.meta.dirname, '../../example-2-birds.jpg');
// How often the birds of a collage may change their places while it loads: once, when all of them are there.
const MOST_MOVES = 1;
// Compare the centers of the bounding boxes in fractions of the canvas. A cutout can shift a little to fit inside the picture.
const NEAR = 0.05;
const LONGEST = 180_000; // Until the servers have the new version

const { positionals: [address], values } = parseArgs({
  allowPositionals: true,
  options: { commit: { type: 'string' }, device: { type: 'string' }, shots: { type: 'string' } },
});
assert.ok(address?.endsWith('/'), 'The address of the site is missing, or the slash at its end');

// ── The published version ──────────────────────────────────────────────────

// GitHub's servers get a new version one after the other, and its CDN keeps old answers. But it takes a path with more slashes for
// another file: see sw.js.
let asked = 0;
async function fresh(file) {
  const response = await fetch(`${address}${'/'.repeat(1 + asked++ % 100)}${file}`, { cache: 'no-store' });
  assert.ok(response.ok, `the server answers ${response.status} for ${file}`);
  return response.text();
}

// Waits until the site has this commit, and returns the directory of the page's program.
async function published(commit) {
  const end = Date.now() + LONGEST;
  for (let times = 0; commit && times < 20;) { // So often in a row, because each answer can come from another server
    const [hash] = (await fresh('commit.txt')).split(' ');
    times = commit.startsWith(hash) ? times + 1 : 0;
    assert.ok(times || Date.now() < end, `the site still has version ${hash}, not ${commit}`);
  }
  const [, version] = (await fresh('index.html')).match(/\.\/(app-[^/]+)\//);
  return version;
}

// ── What is on the screen ──────────────────────────────────────────────────

// Runs in the page before anything else, and tells `judge` each time that something has changed on the screen.
function watch() {
  // Beaker finds the birds in the example photos here, as in those that somebody adds, instead of showing results that it has.
  localStorage['beaker settings'] ??= JSON.stringify({ options: { fresh_examples: true } });
  let last;
  const look = () => {
    requestAnimationFrame(look);
    const now = window.beaker?.say?.(); // Before page.js, this name belongs to the canvas
    const text = JSON.stringify(now);
    if (!now?.page || text === last) return;
    last = text;
    judge({ ...now, isLoading: beaker.open().some(what => /^(Birds in|Cutouts) /.test(what)) });
  };
  look();
}

// Returns a function that looks at each change while a collage loads, and says what must not happen.
function judge(wrong) {
  let last, moves = 0, lines = 0;
  const at = place => place.map(part => part.toFixed(3)).join('/');
  return now => {
    const before = last;
    last = now;
    if (now.line !== null) {
      if (!before || before.line === null) lines++;
      else if (now.line < before.line) wrong('The line for the progress goes back');
      if (lines > 1 && before.line === null) wrong(`The line for the progress begins ${lines} times`);
    }
    if (!before?.piece) return;
    if (!now.piece) return wrong('The collage disappears');
    for (const what of ['design', 'background']) {
      const [old, other] = [before.piece[what], now.piece[what]];
      if (old !== other) wrong(`The ${what} of the collage changes from ${old} to ${other}`);
    }
    const birds = Object.entries(before.piece.birds), places = now.piece.birds;
    const gone = birds.filter(([bird]) => !places[bird]).length;
    const moved = birds.filter(([bird, [x, y]]) => places[bird] && Math.hypot(places[bird][0] - x, places[bird][1] - y) > NEAR);
    if (!gone && !moved.length) return;
    moves++;
    const examples = moved.slice(0, 3).map(([bird, old]) => `${bird} from ${at(old)} to ${at(places[bird])}`).join(', ');
    const what = `Of ${birds.length} birds in the collage, ${gone} disappear and ${moved.length} move (${examples})`;
    if (now.isLoading) wrong(`${what} while others are still to come`);
    else if (moves > MOST_MOVES) wrong(`${what}, although that has happened before`);
  };
}

// The controls of a kind from left to right, row by row. Their roles are those of AccessKit, such as `Button`.
async function controls(page, role) {
  await page.evaluate(() => { beaker.controls(); }); // The first call only asks for them
  await calm(page);
  const all = await page.evaluate(() => beaker.controls());
  const own = all.filter(([its]) => its === role).map(([, name, [x, y, right, bottom], isOn]) => (
    { name, isOn, area: { x, y, width: right - x, height: bottom - y } }
  ));
  return own.sort(({ area: a }, { area: b }) => a.y - b.y || a.x - b.x);
}

// `name` is a text or a pattern.
async function find(page, role, name) {
  const all = await controls(page, role);
  const one = all.find(one => (name instanceof RegExp ? name.test(one.name) : one.name === name));
  assert.ok(one, `There is no ${role} "${name}", but ${all.map(({ name }) => name).join(', ') || 'none at all'}`);
  return one;
}

// Touches a control, which has to be on the screen.
async function press(page, role, name) {
  const { isOn, area: { x, y, width, height } } = await find(page, role, name);
  assert.ok(isOn, `"${name}" can't be used`);
  const at = [x + width / 2, y + height / 2], screen = page.viewportSize();
  assert.ok(at[0] > 0 && at[0] < screen.width && at[1] > 0 && at[1] < screen.height, `"${name}" is not on the screen`);
  await (page.hasTouch ? page.touchscreen.tap(...at) : page.mouse.click(...at));
}

// Whether the piece on the page Collages looks different after a while. Its lower part is left out, because a message covers it for some
// seconds.
async function moves(page) {
  const { area } = await find(page, 'Image', /: \d+ birds?$/);
  const look = () => page.screenshot({ clip: { ...area, height: area.height / 2 } });
  const first = await look();
  for (let k = 0; k < 20; k++) {
    await frames(page, 5);
    if (!first.equals(await look())) return true;
  }
  return false;
}

// ── Saved files ────────────────────────────────────────────────────────────

// Presses "Download", and returns the file.
async function download(page) {
  const [file] = await Promise.all([page.waitForEvent('download'), press(page, 'Button', 'Download')]);
  return readFileSync(await file.path());
}

// The width and height of a picture, as the browser opens it.
const sizeOf = (page, type, bytes) => page.evaluate(async file => {
  const { width, height } = await createImageBitmap(await (await fetch(file)).blob());
  return [width, height];
}, `data:image/${type};base64,${bytes.toString('base64')}`);

// The number of pictures in a GIF. Fails if the file is cut off.
function count(gif) {
  const colors = flags => (flags & 0x80 ? 3 << (flags & 7) + 1 : 0);
  let pictures = 0;
  let at = 13 + colors(gif[10]);
  for (; gif[at] !== 0x3b;) {
    assert.ok([0x21, 0x2c].includes(gif[at]), `the GIF is broken at byte ${at} of ${gif.length}`);
    if (gif[at] === 0x2c) {
      pictures++;
      at += 11 + colors(gif[at + 9]);
    } else {
      at += 2;
    }
    while (gif[at]) at += gif[at] + 1;
    at++;
  }
  return pictures;
}

// ── The visit ──────────────────────────────────────────────────────────────

async function tour(page, version, wrong) {
  const say = () => page.evaluate(() => beaker.say());
  // Opens the pages with these addresses. If one can't be opened, the address changes.
  const open = async all => {
    for (const place of all) {
      await page.evaluate(place => { location.hash = place; }, place);
      await calm(page);
      const { page: now } = await say();
      expect(now.startsWith(place), `${place} leads to ${now}`);
    }
  };
  const expect = (isRight, text) => isRight || wrong(text);

  // The birds of the 25 examples come one after the other.
  page.look = judge(wrong);
  await page.goto(`${address}#collages`);
  await calm(page);
  page.look = null;
  const first = await say();
  expect(first.version === version, `The page has the version ${first.version}, not ${version}`);
  expect(await page.evaluate(() => crossOriginIsolated), 'The page has no threads');
  expect(Object.keys(first.piece?.birds ?? {}).length > 9, `The collage only has ${Object.keys(first.piece?.birds ?? {}).length} birds`);
  expect(!await moves(page), 'A still collage moves');

  await press(page, 'Button', 'Save');
  const { name: promised } = await find(page, 'Label', /pixels/);
  const size = (await sizeOf(page, 'jpeg', await download(page))).map(side => side.toLocaleString('en')).join(' × ');
  expect(size === promised.split(' pixels')[0], `The collage has ${size} pixels, not ${promised}`);
  await calm(page);

  await open(['#species']);
  const places = (await controls(page, 'Tab')).map(({ name }) => name);
  await open([...places.map(name => `#${name.toLowerCase()}`), ...PAGES, '#collages/backgrounds', '#collages/decorations', '#collages']);
  const tabs = (await controls(page, 'Tab')).map(({ name }) => name).filter(name => !places.includes(name));
  for (const tab of [...tabs, tabs[0]]) {
    await press(page, 'Tab', tab);
    await calm(page);
  }

  await open(['#photos']);
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), press(page, 'Button', 'Add photos')]);
  await chooser.setFiles(PHOTO);
  await calm(page); // Before that, new photos open the page Photos
  await open(['#collages', '#collages!credits', '#collages']);

  // A scene and a collage that move. With one bird, the GIF takes much less time than with twenty.
  await press(page, 'Button', 'Scene');
  await calm(page);
  expect((await say()).piece?.design === 'Scene', 'There is no scene');
  expect(await moves(page), 'A scene stands still');
  await open(['#collages/scenes', '#collages']);
  await press(page, 'Button', 'One bird');
  await press(page, 'RadioButton', 'Lively');
  await calm(page);
  expect(await moves(page), 'A lively collage stands still');
  await press(page, 'Button', 'Save');
  await press(page, 'Button', 'Make the GIF');
  await calm(page);
  const gif = await download(page);
  const [width, height] = await sizeOf(page, 'gif', gif);
  const { area } = await find(page, 'Image', /: \d+ birds?$/);
  const ratio = width / height / (area.width / area.height);
  expect(Math.abs(ratio - 1) < 0.02, `The GIF has ${width} × ${height} pixels, which is another shape than on the screen`);
  expect(count(gif) > 9, `The GIF only has ${count(gif)} pictures`);
}

// Pages with the example photos that are not places, and sheets
const PAGES = [
  '#photos/p-0', '#series/b-5', '#species/f-Charadriidae', '#collages/birds', '#species!settings', '#species!how', '#species!licenses',
  '#species!find',
];

async function visit(device, version) {
  const { browser, ...options } = DEVICES[device];
  const start = Date.now();
  const profile = mkdtempSync(join(tmpdir(), 'visit-')); // Without one, WebKit is in private mode and stores nothing
  const context = await playwright[browser].launchPersistentContext(profile, options);
  const [page] = context.pages();
  page.hasTouch = options.hasTouch;
  const shots = [];
  const wrong = text => {
    console.log(`${device}, after ${Math.round((Date.now() - start) / 1000)} s: ${text}`);
    const path = join(values.shots ?? profile, `${device}-${shots.length + 1}.png`);
    shots.push(page.screenshot({ path }).catch(() => {}));
  };
  page.on('pageerror', error => wrong(`Error: ${error.message}`));
  page.on('console', message => {
    const [type, text] = [message.type(), message.text()];
    // `response` has the addresses of files that are missing.
    const isMissing = text.startsWith('Failed to load resource');
    if (type === 'error' && !isMissing || type === 'warning' && /shader|^beaker|^No threads/i.test(text)) wrong(`${type}: ${text}`);
  });
  page.on('response', response => response.status() >= 400 && wrong(`${response.status()} for ${response.url()}`));
  await page.exposeFunction('judge', now => page.look?.(now));
  await page.addInitScript(watch);
  try {
    await tour(page, version, wrong);
  } catch (error) {
    wrong(error.message);
  }
  await Promise.all(shots);
  await context.close();
  rmSync(profile, { recursive: true });
  const seconds = Math.round((Date.now() - start) / 1000);
  console.log(`${device}: ${shots.length || 'nothing'} wrong in ${seconds} s`);
  return shots.length;
}

if (values.shots) mkdirSync(values.shots, { recursive: true });
const version = await published(values.commit);
const devices = values.device ? [values.device] : Object.keys(DEVICES);
const mistakes = await Promise.all(devices.map(device => visit(device, version)));
process.exit(mistakes.some(Boolean) ? 1 : 0);
