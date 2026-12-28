// Beaker's web worker for photos and pictures. It runs the same program as the page, which finds out that it is in a
// worker and starts beaker-gui/src/work/web/worker.rs. This file has what the browser does for it: it reads photos, and
// stores them and everything about them in the browser's private file system:
//
//   beaker/gui/photos.jsonl      the paths and sizes of the owner's photos
//              records.jsonl     what beaker found in them
//              decisions.jsonl   what the owner decided
//              originals/        the photos, as far as there is room
//              copies/           small pictures of photos and birds

import init, { take_order } from './beaker-gui.js';

const PART = 4 << 20;
// Browsers allow a site up to half of the disk or more. This leaves room for others.
const SHARE_OF_QUOTA = 0.5;
const MOST_BYTES = 10e9;

let site, memory, isStarted = false;
let received = 0; // Messages of the page
const inbox = [];
const files = new Map(); // What was chosen since the page was loaded, by the paths that beaker knows them by

// ── The storage ────────────────────────────────────────────────────────────

const own = new Map(); // The sizes of the owner's photos, by path
const sizes = new Map(); // The sizes of the files, by name. The page shows their sum
const originals = new Set(); // The ids of the photos that are stored
const ids = new Map();
let root; // Undefined if this browser stores nothing, for example in a private window

async function begin() {
  const beaker = await (await navigator.storage.getDirectory()).getDirectoryHandle('beaker', { create: true });
  const gui = await beaker.getDirectoryHandle('gui', { create: true });
  const [originals, copies] = await Promise.all(['originals', 'copies'].map(name => gui.getDirectoryHandle(name, { create: true })));
  root = { '': gui, originals, copies };
  for (const line of (await text('photos.jsonl')).split('\n')) {
    try {
      const { path, size } = JSON.parse(line);
      own.set(path, size);
    } catch {} // Cut off when the page was closed
  }
}

function place(name) {
  const [directory, file] = name.includes('/') ? name.split('/') : ['', name];
  return [root[directory], file];
}

async function open(name, isNew) {
  const [directory, file] = place(name);
  const handle = await directory.getFileHandle(file, { create: isNew });
  if (!isNew) return handle.getFile();
  for (let wait = 5; ; wait *= 2) {
    try {
      return await handle.createSyncAccessHandle();
    } catch (error) {
      if (wait > 1000) throw error; // Another tab or an earlier worker writes to it
      await new Promise(resolve => setTimeout(resolve, wait));
    }
  }
}

async function load(name) {
  try {
    return new Uint8Array(await (await open(name, false)).arrayBuffer());
  } catch {
    return undefined;
  }
}

const text = async name => new TextDecoder().decode(await load(name) ?? new Uint8Array());

// Files are written one after the other. The worker does not end before the last one is written.
let writing = Promise.resolve();
const inTurn = write => {
  const turn = writing.then(() => (root ? write() : false)).catch(() => false);
  writing = turn;
  return turn;
};

const save = (name, bytes) => {
  const content = bytes.slice(); // The program's memory may move
  return inTurn(async () => {
    const file = await open(name, true);
    try {
      file.truncate(0);
      file.write(content, { at: 0 });
    } finally {
      file.close();
    }
    note(name, content.length);
    return true;
  });
};

// A line break comes first, too, for a last line that was cut off.
const append = (name, lines) => inTurn(async () => {
  const file = await open(name, true);
  try {
    file.write(new TextEncoder().encode(`\n${lines}\n`), { at: file.getSize() });
    note(name, file.getSize());
  } finally {
    file.close();
  }
  return true;
});

async function addPhotos(paths, newIds) {
  if (!root) return;
  paths.forEach((path, i) => ids.set(path, newIds[i]));
  const added = paths.filter(path => files.has(path) && !own.has(path));
  const lines = added.map(path => JSON.stringify({ path, size: files.get(path).size }));
  added.forEach(path => own.set(path, files.get(path).size));
  if (lines.length) await append('photos.jsonl', lines.join('\n'));
  // Also those that did not fit before and were added again
  countAll().then(() => {
    const open = paths.filter(path => files.has(path) && !originals.has(ids.get(path)));
    open.forEach(path => inTurn(() => keep(path)));
  });
}

// Copies a photo, unless there is too little room.
async function keep(path) {
  const [file, name] = [files.get(path), ids.get(path)];
  const { quota = 0, usage = 0 } = await navigator.storage.estimate();
  if (!file || usage + file.size > Math.min(quota * SHARE_OF_QUOTA, MOST_BYTES)) return tellOwn();
  const copy = await open(`originals/${name}`, true);
  try {
    copy.truncate(0);
    for (let at = 0; at < file.size; at += PART) {
      copy.write(new Uint8Array(await file.slice(at, at + PART).arrayBuffer()), { at });
    }
    originals.add(name);
    note(`originals/${name}`, file.size);
  } catch {
    copy.truncate(0); // The disk is full
  } finally {
    copy.close();
  }
}

async function fileOf(path, id) {
  if (site.avoid.includes(path)) {
    throw new Error('it needs more memory than this browser has. Add it again in a smaller size');
  }
  const file = files.get(path);
  if (file) return file;
  if (own.has(path)) {
    const stored = await open(`originals/${id}`, false).catch(() => {});
    if (stored?.size === own.get(path)) return stored;
    throw new Error('this browser had no room to keep it. Add it again to see it in full');
  }
  // One of the example photos
  const answer = await fetch(new URL(path.replace(/^examples/, '.'), site.examples));
  if (!answer.ok) throw new Error(`it could not be loaded (${answer.status})`);
  return answer.blob();
}

const readPhoto = async (path, id, most) => {
  const file = await fileOf(path, id);
  return new Uint8Array(await (most ? file.slice(0, most) : file).arrayBuffer());
};

// ── Files for the owner ────────────────────────────────────────────────────

const TYPES = {
  jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp', tif: 'image/tiff', tiff: 'image/tiff',
  csv: 'text/csv', txt: 'text/plain', jsonl: 'application/jsonl', xmp: 'application/rdf+xml',
};
let made = { files: [], parts: [] };

function add(name, start, content) {
  const type = TYPES[name.split('.').pop().toLowerCase()] ?? 'application/octet-stream';
  const file = new File([content], name.split('/').pop(), { type });
  made.files.push(file);
  made.parts.push(start, file);
}

function giveFiles(name, end) {
  const archive = new File([...made.parts, end.slice()], name, { type: 'application/zip' });
  postMessage({ made: { files: made.files, archive } });
  made = { files: [], parts: [] };
}

let counting;
function countAll() {
  counting ??= (async () => {
    for (const [directory, handle] of Object.entries(root)) {
      for await (const [name, file] of handle.entries()) {
        if (file.kind !== 'file') continue;
        const { size } = await file.getFile();
        sizes.set(directory ? `${directory}/${name}` : name, size);
        if (directory === 'originals' && size) originals.add(name);
      }
    }
    tellOwn();
  })().catch(() => {});
  return counting;
}

let telling;
function note(name, size) {
  sizes.set(name, size);
  telling ??= setTimeout(tellOwn, 500);
}

function tellOwn() {
  clearTimeout(telling);
  telling = undefined;
  const bytes = [...sizes.values()].reduce((sum, size) => sum + size, 0);
  const without = [...own.keys()].filter(path => ids.has(path) && !originals.has(ids.get(path)));
  postMessage({ own: JSON.stringify({ paths: [...own.keys()].sort(), bytes, without_original: without.length }) });
}

// ── The page ───────────────────────────────────────────────────────────────

let resting;
const { port1, port2 } = new MessageChannel();
const breaths = [];
port1.onmessage = () => breaths.shift()();

globalThis.beaker = {
  load, save, append, addPhotos, readPhoto, giveFiles,
  beginFiles: () => { made = { files: [], parts: [] }; },
  // The memory of the program may move, so everything is copied before anything else happens.
  addFile: (name, start, bytes) => add(name, start.slice(), bytes.slice()),
  addOriginal: (name, start, path, id) => {
    const copy = start.slice();
    return fileOf(path, id).then(file => add(name, copy, file));
  },
  isOwn: path => own.has(path),
  density: () => site.density,
  models: () => site.models,
  runtime: () => site.runtime,
  tell: (text, pixels) => postMessage({ text, pixels }, pixels ? [pixels.buffer] : []),
  // Unlike a timer, a message to oneself is not delayed.
  breathe: () => new Promise(resolve => { breaths.push(resolve); port2.postMessage(0); }),
  holds: (path, isLarge) => {
    held = path;
    if (isLarge || holdsLarge) postMessage({ holds: isLarge ? path : undefined });
    holdsLarge = isLarge;
  },
  // WebAssembly keeps the memory of the largest photo, so the page starts a new worker instead.
  rest: () => {
    clearTimeout(resting);
    resting = setTimeout(async () => {
      await writing;
      postMessage({ rests: received, bytes: memory.buffer.byteLength });
    }, 5000);
  },
};

// The program cannot go on after it has run out of memory, or after any other panic.
let held, holdsLarge = false;
let hasFailed = false;
for (const type of ['error', 'unhandledrejection']) {
  addEventListener(type, async event => {
    if (hasFailed) return;
    hasFailed = true;
    event.preventDefault();
    const { message } = event.reason ?? event.error ?? event;
    await writing;
    postMessage({ failed: String(message), held });
  });
}

const answers = {
  async start(module, about) {
    site = about;
    await begin().catch(() => { root = undefined; });
    ({ memory } = await init({ module_or_path: module }));
    isStarted = true;
    inbox.splice(0).forEach(order => take_order(order));
    if (root) countAll();
  },
  files: chosen => chosen.forEach(([path, file]) => files.set(path, file)),
  order: text => (isStarted ? take_order(text) : inbox.push(text)),
  append,
  removeOwn: () => {
    [own, ids, sizes, originals, files].forEach(all => all.clear());
    inTurn(async () => {
      for (const [directory, handle] of Object.entries(root)) {
        for await (const [name, { kind }] of handle.entries()) {
          if (kind === 'file') await handle.removeEntry(name).catch(() => {});
        }
        sizes.clear();
      }
      tellOwn();
    });
  },
};

onmessage = ({ data: [question, ...details] }) => {
  received++;
  clearTimeout(resting);
  return answers[question](...details);
};
