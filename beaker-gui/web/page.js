// What the page does for beaker: files, the web worker, the history, and what browsers know about the screen. It has the
// functions of beaker-gui/src/web.rs.

// A preview is in pr/<number>/ and uses the models of the main site.
const SITE = new URL('./', location.href.replace(/[?#].*/, ''));
const MODELS = new URL(/\/pr\/\d+\/$/.test(SITE.pathname) ? '../../models/' : 'models/', SITE);
const RAW = '.cr2,.cr3,.nef,.arw,.dng,.raf,.orf,.rw2,.pef,.srw';

const isTouch = matchMedia('(pointer: coarse)').matches;
const { connection } = navigator;

// With ?frames, a line says how smoothly the last scroll went.
const frames = new URLSearchParams(location.search).has('frames') ? await import('./frames.js') : null;

// ── Files ──────────────────────────────────────────────────────────────────

// The sizes of the owner's photos, by the paths that beaker knows them by. The worker has the files.
const known = new Map();

let removing = 0; // How many times the worker still has to delete all photos

let adding = 0; // How many times somebody has chosen files that beaker does not know yet

// Returns the paths of the files that somebody has chosen.
async function add(chosen) {
  adding++;
  try {
    if (!removing) await own(); // Another tab may have added photos. But the removed ones would come back from the list
    return keep(chosen);
  } finally {
    adding--;
  }
}

function keep(chosen) {
  const added = [];
  const paths = [...chosen].map(file => {
    const name = file.webkitRelativePath || file.name;
    // Phones call every photo "image.jpg", so other files get other names. The time of a file is no help, because phones
    // make a new copy each time.
    for (let k = 1; ; k++) {
      const path = k === 1 ? name : name.replace(/(\.[^.]*)?$/, ` (${k})$1`);
      if (known.has(path) && known.get(path) !== file.size) continue;
      known.set(path, file.size);
      added.push([path, file]);
      return path;
    }
  });
  send('files', added);
  given.push(...added);
  // Or the browser may delete them when it needs the room.
  navigator.storage?.persist?.().catch(() => {});
  return [...new Set(paths)].sort();
}

function pick(folder) {
  return new Promise(resolve => {
    const input = Object.assign(document.createElement('input'), { type: 'file', multiple: true, webkitdirectory: folder });
    if (!folder) input.accept = isTouch ? 'image/jpeg,image/png,image/webp,image/tiff' : `image/*,${RAW}`;
    input.onchange = () => resolve(add(input.files));
    input.oncancel = () => resolve([]);
    beaker.input = input; // Safari drops the dialog if nothing holds the element
    input.click();
  });
}

let dropped = [];
for (const type of ['dragenter', 'dragover']) {
  addEventListener(type, event => event.preventDefault());
}
addEventListener('drop', event => {
  event.preventDefault();
  event.stopImmediatePropagation(); // Or egui reads all of them into its memory
  event.target.dispatchEvent(new DragEvent('dragleave')); // Browsers don't send one now, and "Drop to open" would stay
  const files = [...event.dataTransfer.files]; // They are only there now
  add(files).then(paths => {
    dropped.push(...paths);
    beaker.wake?.();
  });
}, { capture: true });

// ── The worker ─────────────────────────────────────────────────────────────

const RUNTIME = new URL('./runtime/', SITE).href;
const EXAMPLES = new URL('./examples/', SITE).href;
const BACKGROUNDS = new URL('./backgrounds/', SITE).href;
const TITLES = new URL('./fonts/', SITE).href;
const HOLDS = 'beaker large photo';
const AVOID = 'beaker photos to avoid';
let worker, app, isReady, isRunning = false;
let sent = 0;
// For the next worker: all files that were chosen, and what cannot be stored
const given = [];
let lines = {};

function send(...message) {
  sent++;
  worker.postMessage(message);
}

// Photos that ended the page or a worker for lack of memory are not tried again.
const avoid = JSON.parse(stored(AVOID) ?? '[]');

function avoids(path) {
  avoid.push(path);
  store(AVOID, JSON.stringify(avoid));
}

// Phones reload a page that has used too much memory. The first time, something else may have been the reason.
function look() {
  const { path, times } = JSON.parse(stored(HOLDS) ?? '{}');
  if (path && times > 1) avoids(path);
  return path && times < 2 ? times : 0;
}
const reloads = look();
if (!reloads) store(HOLDS, '{}');
let holding; // The large photo in the worker
function noteLarge() {
  const isAtWork = holding && !document.hidden;
  store(HOLDS, JSON.stringify(isAtWork ? { path: holding, times: reloads + 1 } : {}));
}
addEventListener('pagehide', () => store(HOLDS, '{}')); // Closed by somebody, not by a lack of memory
// Phones also close pages that nobody looks at.
document.addEventListener('visibilitychange', noteLarge);

function startWorker() {
  worker?.terminate();
  worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module', name: 'beaker photos' });
  [sent, removing] = [0, 0];
  send('start', { models: MODELS.href, runtime: RUNTIME, examples: EXAMPLES, density: devicePixelRatio, avoid, lines });
  if (given.length) send('files', given);
  if (module) send('program', module);
  worker.onmessage = ({ data }) => (isRunning ? hear(data) : isReady.then(() => hear(data)));
  worker.onerror = event => {
    event.preventDefault();
    fail({ failed: event.message ?? 'the worker does not start' });
  };
}

function hear(data) {
  if (data.made) made = data.made;
  if (data.text) app.hear(data.text, data.pixels);
  if (data.own) app.hear_own(data.own);
  if (data.hasRemoved) removing--;
  if (data.lines) {
    const [name, more] = data.lines;
    lines[name] = `${lines[name] ?? ''}${more}\n`;
  }
  if ('holds' in data) {
    holding = data.holds;
    noteLarge();
  }
  if (data.failed) fail(data);
  // Nothing is on the way, so a new worker can take over.
  if (data.rests === sent && data.bytes > (isTouch ? 150e6 : 300e6)) restart();
}

function restart() {
  startWorker();
  app.resume();
}

let failures = 0;
function fail({ failed, held }) {
  console.warn(`beaker: starting the worker again: ${failed}`);
  if (held) avoids(held);
  holding = undefined;
  noteLarge();
  if (!module) setTimeout(() => isReady.then(restart), 2000); // The connection is broken: see `load`
  else if (++failures < 10 || held) restart();
  else app.give_up(failed);
}

// The program that both kinds of workers run. Its download begins once the page's program has been compiled.
const PROGRAM = new URL('beaker-work_bg.wasm', import.meta.url).href;
const SCRIPTS = ['worker.js', 'studio.js', 'beaker-work.js'].map(name => new URL(name, import.meta.url));
const LONGEST_WAIT = 30_000;
let module;
let coming = { done: 0, total: 0, moved: Date.now() };
let hasProgram;
const programIsHere = new Promise(resolve => { hasProgram = resolve; });

navigator.serviceWorker?.addEventListener('message', ({ data: { url, loaded, size } }) => {
  if (url?.endsWith('/beaker-gui_bg.wasm') && loaded === size) loadTables();
  if (url !== PROGRAM || !size || module) return;
  // Beaker draws the whole page each time, so it only hears of every tenth of a megabyte.
  const isNew = Math.floor(loaded / 1e5) !== Math.floor(coming.done / 1e5) || loaded === size;
  coming = { done: loaded, total: size, moved: Date.now() };
  if (isNew) beaker.wake?.();
});

async function script(url) {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`the server answered ${answer.status}`);
  await answer.text(); // Now the service worker has it, so the workers can import it
}

async function load() {
  await loadTables(); // Photos are only shown once these are here, so they don't share the connection
  for (let wait = 1000; !module; wait = Math.min(2 * wait, LONGEST_WAIT)) {
    try {
      [module] = await Promise.all([WebAssembly.compileStreaming(fetch(PROGRAM)), ...SCRIPTS.map(script)]);
    } catch ({ message }) {
      console.warn(`beaker: loading the program of the workers again: ${message}`);
      coming = { done: 0, total: 0, moved: Date.now(), problem: message };
      beaker.wake?.();
      await new Promise(resolve => {
        setTimeout(resolve, wait);
        addEventListener('online', resolve, { once: true });
      });
    }
  }
  if (worker) send('program', module);
  hasProgram();
  beaker.wake?.();
  file(list('species')); // Also for somebody who is offline later
}

// The workers that make collages, by their numbers, and what they were told before they started.
const studios = new Map();
let lastStart = programIsHere;

// One after the other: WebKit refuses to import beaker-work.js for two workers that start at the same moment.
function openStudio(id) {
  const told = [];
  studios.set(id, { postMessage: message => told.push(message), terminate() {} });
  lastStart = lastStart.then(() => studios.has(id) && new Promise(started => {
    const studio = new Worker(new URL('studio.js', import.meta.url), { type: 'module', name: 'beaker collages' });
    studio.onmessage = ({ data: [text, bytes] }) => (text ? app.hear_studio(id, text, bytes) : started());
    studio.onerror = event => {
      event.preventDefault();
      console.warn(`beaker: a collage failed: ${event.message ?? 'the worker does not start'}`);
      started();
      closeStudio(id);
      app.hear_studio(id);
    };
    [[null, null, module], ...told].forEach(message => studio.postMessage(message));
    studios.set(id, studio);
  }));
}

function closeStudio(id) {
  studios.get(id)?.terminate();
  studios.delete(id);
}

// ── Finished files ─────────────────────────────────────────────────────────

let made; // The files that the worker has made, and an archive of them
const MOST_TO_SHARE = 100;

// Browsers only share files right after a touch, so the file has to be there before.
function canShare(name, type) {
  return isTouch && !!quietly(() => navigator.canShare?.({ files: [new File(['x'], name, { type })] }));
}

function share(name, type, bytes) {
  navigator.share({ files: [new File([bytes], name, { type })] }).catch(() => {}); // Closed by somebody
}

const canShareFiles = () => isTouch && made?.files.length <= MOST_TO_SHARE && !!quietly(() => navigator.canShare?.({ files: made.files }));

function handOver(isShared) {
  if (!made?.files.length) return;
  const { files, archive } = made;
  if (isShared) navigator.share({ files }).then(() => app.shared(), () => {}); // Closed by somebody
  else give(files.length > 1 ? archive : files[0]);
}

const download = (name, type, bytes) => give(new File([bytes], name, { type }));

// WebKit does not go back if a download starts before it has.
let isBack = Promise.resolve();

function back() {
  isBack = new Promise(resolve => {
    addEventListener('popstate', resolve, { once: true });
    setTimeout(resolve, 500);
  });
  history.back();
}

function give(file) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = file.name;
  isBack.then(() => link.click());
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}

// The paths of the photos that are stored, as JSON for `work::web::Own`. The worker counts their sizes later.
async function own() {
  try {
    let directory = await navigator.storage.getDirectory();
    for (const name of ['beaker', 'gui']) directory = await directory.getDirectoryHandle(name);
    const list = await (await (await directory.getFileHandle('photos.jsonl')).getFile()).text();
    for (const line of list.split('\n')) {
      try {
        const { path, size } = JSON.parse(line);
        known.set(path, size);
      } catch {} // Cut off when the page was closed
    }
  } catch {} // Nothing is stored
  return JSON.stringify({ paths: [...known.keys()].sort(), bytes: 0, without_original: 0 });
}

function removeOwn(kept) {
  for (const path of known.keys()) if (!kept.includes(path)) known.delete(path);
  given.splice(0, given.length, ...given.filter(([path]) => kept.includes(path)));
  avoid.length = 0;
  lines = {};
  store(AVOID, '[]');
  removing++;
  send('removeOwn');
  if (given.length) send('files', given);
}

// ── Thumbnails of the examples ─────────────────────────────────────────────

// Until the worker has its program, the page makes them with the browser's own decoder.
const painter = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
const MARK = [40, 120, 200];

// The pixels of an example photo in this size. `part` has the four sides of a part of it, or is empty.
async function tile(path, part, wide, high) {
  const answer = await fetch(new URL(path.replace(/^examples/, '.'), EXAMPLES));
  if (!answer.ok) throw new Error(`it could not be loaded (${answer.status})`);
  // Chromium skips pixels if it makes a part less than half as large in one step, and grass then looks like noise.
  let [width, height] = [wide, high];
  while (part[2] > 2 * width) [width, height] = [2 * width, 2 * height];
  const options = { resizeWidth: width, resizeHeight: height, resizeQuality: 'medium', colorSpaceConversion: 'none' };
  const picture = await createImageBitmap(await answer.blob(), ...part, options);
  [painter.canvas.width, painter.canvas.height] = [wide, high + 1];
  painter.imageSmoothingQuality = 'medium';
  painter.drawImage(picture, 0, 0, wide, high);
  picture.close();
  // Some browsers return false pixels, because a canvas can be used to track people. The last row shows whether this one does.
  painter.fillStyle = `rgb(${MARK})`;
  painter.fillRect(0, high, wide, 1);
  const pixels = new Uint8Array(painter.getImageData(0, 0, wide, high + 1).data.buffer);
  const end = 4 * wide * high;
  if (pixels.subarray(end).some((value, i) => Math.abs(value - (MARK[i % 4] ?? 255)) > 2)) {
    throw new Error('this browser does not return the pixels of a canvas');
  }
  return pixels.subarray(0, end);
}

// ── The history ────────────────────────────────────────────────────────────

const VIA = ['in', 'tab'];

const showsRate = new URLSearchParams(location.search).has('fps');
const address = () => location.hash || '#species';
const via = () => Math.max(0, VIA.indexOf(history.state?.via ?? 'tab'));
const push = (address, via) => {
  history.pushState({ via: VIA[via] }, '', address);
  if (/\/[ps]-/.test(address)) file(list('species')); // The name of a bird can be corrected on the page of a photo
};
const replace = (address, via) => history.replaceState({ via: VIA[via] }, '', address);

// ── The screen ─────────────────────────────────────────────────────────────

const canvas = document.getElementById('beaker');
// By default, browsers draw every pixel with four samples. That is more than half of the work of the graphics chip, and
// egui smooths its edges by itself.
canvas.getContext = kind => HTMLCanvasElement.prototype.getContext.call(canvas, kind, { antialias: false, alpha: false, depth: false });

const probe = document.getElementById('safe');
let safe = [0, 0, 0, 0];
let page = [0, 0]; // The width and height without the on-screen keyboard

function measure() {
  const style = getComputedStyle(probe);
  safe = ['Top', 'Right', 'Bottom', 'Left'].map(side => parseFloat(style[`padding${side}`]) || 0);
  // The canvas goes on below the keyboard, so that beaker keeps its layout. Safari and Chrome only make the visible part
  // of the page smaller. Some browsers make all of it smaller, so its height is the one from before.
  const isTyping = isTouch && document.activeElement?.type === 'text';
  if (!isTyping || innerWidth !== page[0]) page = [innerWidth, innerHeight];
  const visible = visualViewport?.scale === 1 ? Math.min(visualViewport.height, innerHeight) : innerHeight;
  const covered = page[1] - visible;
  const hasKeyboard = isTyping && covered > 100;
  canvas.style.height = hasKeyboard ? `${page[1]}px` : '100%';
  if (hasKeyboard) {
    scrollTo(0, 0);
    safe[2] = covered;
  }
}
for (const target of [window, visualViewport]) {
  target?.addEventListener('resize', () => {
    measure();
    beaker.wake?.();
  });
}
visualViewport?.addEventListener('scroll', () => scrollTo(0, 0));
measure();

// A mouse wheel moves by notches, and egui turns each of them into a short movement. A trackpad already moves smoothly.
let hasNotches = false;
addEventListener('wheel', ({ deltaMode, wheelDeltaY }) => {
  hasNotches = deltaMode !== 0 || (!!wheelDeltaY && wheelDeltaY % 120 === 0);
}, { capture: true, passive: true });

// eframe already draws a frame at `pointerdown`, before `touchstart` tells egui that it was a finger.
let isFinger = false;
addEventListener('pointerdown', ({ pointerType }) => { isFinger = pointerType !== 'mouse'; }, { capture: true, passive: true });

// iPhones only show the keyboard if a field gets the focus while a finger is lifted. In egui, a field that a button
// opens gets it some frames later. So the hidden field of eframe gets it at once, and keeps it until egui follows.
let field = null; // The sides of a button that opens a text field
let start = null;
addEventListener('touchstart', ({ touches }) => {
  start = touches.length === 1 ? { x: touches[0].clientX, y: touches[0].clientY, time: Date.now() } : null;
}, { capture: true, passive: true });
addEventListener('touchend', ({ changedTouches: [{ clientX: x, clientY: y }] }) => {
  const isTap = start && Math.hypot(x - start.x, y - start.y) < 6 && Date.now() - start.time < 400;
  if (!isTap || !field || x < field[0] || y < field[1] || x > field[2] || y > field[3]) return;
  const input = canvas.parentNode.querySelector('input[type=text]');
  if (!input) return;
  input.focus({ preventScroll: true });
  input.blur = canvas.focus = () => {};
  setTimeout(() => { delete input.blur; delete canvas.focus; }, 500);
}, { capture: true, passive: true });

// Safari enlarges the page with two fingers, and a long touch opens a menu.
for (const type of ['gesturestart', 'contextmenu', 'dblclick']) {
  addEventListener(type, event => event.preventDefault(), { passive: false });
}

// The game owns one context. A hidden tab may stop drawing frames before the game can pause it.
function treeAudio() {
  const audio = quietly(() => new AudioContext());
  if (!audio) return;
  let paused = false;
  function resume() {
    if (!paused && !document.hidden && audio.state !== 'running') audio.resume().catch(() => {});
  }
  function sync() {
    if (paused || document.hidden) audio.suspend().catch(() => {});
    else resume();
  }

  // Some browsers only allow resume inside a user gesture, before the next game frame.
  const gestures = ['pointerup', 'touchend', 'keydown'];
  for (const event of gestures) addEventListener(event, resume, true);
  document.addEventListener('visibilitychange', sync);
  sync();

  return {
    seconds: () => audio.currentTime,
    pause(value) {
      paused = value;
      sync();
    },
    close() {
      for (const event of gestures) removeEventListener(event, resume, true);
      document.removeEventListener('visibilitychange', sync);
      audio.close().catch(() => {});
    },
    play(bytes, level) {
      const gain = audio.createGain();
      gain.gain.value = level;
      gain.connect(audio.destination);
      const source = audio.createBufferSource();
      source.connect(gain);
      let done = false;
      source.onended = () => { done = true; };
      // The WebAssembly view expires on return. A bird may leave while its recording decodes.
      audio.decodeAudioData(bytes.slice().buffer).then(buffer => {
        if (done) return;
        source.buffer = buffer;
        source.start();
      }).catch(() => { done = true; });
      return {
        ended: () => done,
        fade: volume => gain.gain.setTargetAtTime(volume, audio.currentTime, 0.15),
        stop() {
          if (!done && source.buffer) source.stop();
          done = true;
          gain.disconnect();
        },
      };
    },
  };
}

// The browser releases the lock when the page is hidden.
let lock, isWorking = false;
async function stayAwake(isWanted) {
  isWorking = isWanted;
  if (!isWanted) {
    await lock?.release().catch(() => {});
    lock = null;
  } else if (!lock || lock.released) {
    lock = await navigator.wakeLock?.request('screen').catch(() => null);
  }
}
document.addEventListener('visibilitychange', () => { if (isWorking && !document.hidden) stayAwake(true); });

// WebKit runs a frame while a link opens a new tab. eframe is busy at that moment, and never draws again. It starts anew
// when it hears that the page was hidden or shown.
const openLink = window.open;
window.open = (...link) => {
  setTimeout(() => document.dispatchEvent(new Event('visibilitychange')), 100);
  return openLink.apply(window, link);
};

// ── Settings ───────────────────────────────────────────────────────────────

function quietly(act) {
  try {
    return act();
  } catch {
    return undefined; // Without cookies there is no storage
  }
}

function stored(key) {
  return quietly(() => localStorage.getItem(key)) ?? undefined;
}

function store(key, text) {
  quietly(() => localStorage.setItem(key, text));
}

// Deletes all that beaker stores in this browser but the settings, and loads the page like on the first visit. Returns false
// if another tab uses a file.
async function startAnew() {
  worker.terminate();
  const root = await navigator.storage?.getDirectory?.().catch(() => null);
  for (let wait = 50; root; wait *= 2) {
    try {
      await root.removeEntry('beaker', { recursive: true });
      break;
    } catch (error) {
      if (error.name === 'NotFoundError') break;
      if (wait > 2000) {
        restart();
        return false;
      }
      await new Promise(resolve => setTimeout(resolve, wait)); // The worker has just ended
    }
  }
  store(AVOID, '[]');
  await caches.delete(`site ${SITE.href}`); // See sw.js
  await (await navigator.serviceWorker?.getRegistration())?.unregister();
  history.replaceState(null, '', location.pathname + location.search);
  location.reload();
  return true;
}

// ── Files that beaker asks for once it needs them ──────────────────────────

async function bytes(url) {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`the server answered ${answer.status}`);
  return new Uint8Array(await answer.arrayBuffer());
}

// Those that have arrived or are asked for, those without which beaker goes on for now, and those on their way
const files = new Map(), missing = new Set(), arriving = new Set();
function file(url) {
  if (!files.has(url)) {
    files.set(url, undefined);
    arriving.add(url);
    bytes(url).finally(() => arriving.delete(url)).then(file => {
      files.set(url, file);
      missing.delete(url);
      if (areHere()) hasTables();
    }, async () => {
      missing.add(url);
      beaker.wake?.();
      await new Promise(resolve => setTimeout(resolve, 5000));
      files.delete(url); // So the next frame tries it again
    }).then(() => beaker.wake?.());
  }
  return files.get(url);
}

const background = name => `${BACKGROUNDS}${name}.webp`, font = name => `${TITLES}${name}.ttf`;
const list = name => new URL(`${name}.txt`, import.meta.url).href;
// What the library knows about all species. It is not in the page's program, so that the first picture is there earlier. It
// comes while that program is compiled, and before the program of the workers. Photos wait for it, because their order depends
// on it. If it is not here after a while, they go on without it. A version is only used offline once it has its tables: see
// index.html.
const TABLES = ['families', 'traits'].map(list);
const LONGEST_FOR_TABLES = 5000;
let hasTables, loading;
const tablesAreHere = new Promise(resolve => { hasTables = resolve; });
const areHere = () => TABLES.every(url => files.get(url));
function loadTables() {
  loading ??= new Promise(resolve => {
    TABLES.forEach(file);
    tablesAreHere.then(resolve);
    setTimeout(() => {
      TABLES.filter(url => !files.get(url)).forEach(url => missing.add(url));
      if (!areHere()) beaker.wake?.();
      resolve();
    }, LONGEST_FOR_TABLES);
  });
  return loading;
}
// On a later visit, they come from the cache and need no connection, so they can come before the program has been compiled.
globalThis.caches?.match(TABLES.at(-1)).then(isStored => isStored && loadTables(), () => {});
const FONTS = ['SourceSans3', 'Literata', 'Literata-Italic'].map(name => new URL(`${name}.ttf`, import.meta.url).href);
let letters, areLettersComing = false;
function askForLetters() {
  if (letters) return;
  areLettersComing = true;
  letters = Promise.all(FONTS.map(bytes)).then(fonts => app.has_letters(...fonts), () => { letters = null; });
  letters.finally(() => { areLettersComing = false; });
}

// What is still to come by itself, in words: what the program waits for (see beaker-gui/src/coming.rs), and the files that the page
// loads. When there is nothing, the page stays as it is until somebody does something. The tests wait for this.
function open() {
  const own = [!isRunning && 'start', !module && 'program', areLettersComing && 'letters', adding && 'photos'].filter(Boolean);
  const coming = [...arriving].map(url => url.split('/').pop());
  return [...new Set([...(isRunning ? app.to_come() : []), ...own, ...coming])];
}

// What is on the screen (see `on_screen` in beaker-gui/src/app.rs), and the version of the page, which is the directory of its files.
const say = () => ({ version: import.meta.url.split('/').at(-2), ...JSON.parse((isRunning && app.say()) || '{}') });

export const beaker = {
  add, pick, own, tile, askForLetters, removeOwn, startAnew, address, via, push, replace, stayAwake, treeAudio, stored, store,
  pickTree() {
    return new Promise((resolve, reject) => {
      const field = document.createElement('input');
      field.type = 'file';
      field.accept = '.json,application/json';
      field.oncancel = () => resolve(null);
      field.onchange = () => {
        const file = field.files[0];
        if (!file) resolve(null);
        else if (file.size > 8388608) reject(new Error('Tree file too large'));
        else resolve(file.text());
      };
      field.click();
    });
  },
  cutout: name => file(`${EXAMPLES}cutouts/${name}`),
  background: name => file(background(name)),
  font: name => file(font(name)),
  isMissing: name => [background, font, list].some(url => missing.has(url(name))),
  list: name => file(list(name)),
  tablesAreHere,
  open, say,
  controls: () => JSON.parse((isRunning && app.controls()) || '[]'),
  // Loads the program of the workers.
  load,
  // Starts the worker. `program` has the functions that beaker-gui exports, once `ready` is resolved.
  begin: (program, ready) => {
    app = frames?.watch(canvas, program) ?? program;
    isReady = ready.then(() => { isRunning = true; });
    startWorker();
    Promise.all([programIsHere, isReady]).then(() => app.has_program());
  },
  programIsHere,
  // How much of that program is here, as JSON for `work::Program`
  program: () => {
    const { done, total, moved } = coming;
    return module ? undefined : JSON.stringify({ ...coming, is_stuck: done < total && Date.now() - moved > 4000 });
  },
  openStudio, closeStudio, canShare, canShareFiles, handOver, share, download,
  askStudio: (id, text, bytes) => studios.get(id)?.postMessage([text, bytes], bytes ? [bytes.buffer] : []),
  // Whether downloads may cost money here. Only some browsers tell.
  isCostly: () => !!connection && (connection.saveData || connection.type === 'cellular'),
  isFast: () => !!module && connection?.effectiveType === '4g' && connection.downlink >= 5 && !beaker.isCostly(),
  models: () => MODELS.href,
  runtime: () => RUNTIME,
  order: text => send('order', text),
  append: (name, lines) => send('append', name, lines),
  back,
  hasNotches: () => hasNotches,
  isFinger: () => isFinger,
  report: () => frames?.report(),
  dropped: () => dropped.splice(0),
  covered: () => safe,
  canPickFolders: () => !isTouch && 'webkitdirectory' in HTMLInputElement.prototype,
  typing: (...sides) => { field = sides[2] > sides[0] ? sides : null; },
  isCalm: () => matchMedia('(prefers-reduced-motion: reduce)').matches,
  showsRate: () => showsRate,
  hasFinger: () => matchMedia('(pointer: coarse)').matches,
  buzz: time => quietly(() => navigator.vibrate?.(time)),
};
