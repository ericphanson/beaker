// Beaker's web worker for photos and pictures. Its program, which starts beaker-gui/src/work/web/worker.rs, can come some
// time after this file. This has what the browser does for it: it reads photos, and stores them and everything about them
// in the browser's private file system:
//
//   beaker/gui/photos.jsonl      the paths and sizes of the owner's photos
//              records.jsonl     what beaker found in them
//              decisions.jsonl   what the owner decided
//              originals/        the photos, as far as there is room
//              copies/           small pictures of photos and birds

const PART = 4 << 20;
// Browsers allow a site up to half of the disk or more. This leaves room for others.
const SHARE_OF_QUOTA = 0.5;
const MOST_BYTES = 10e9;

let site, memory;
let program; // The functions of beaker-work, once it runs
let received = 0; // Messages of the page
const inbox = [];
const files = new Map(); // What was chosen since the page was loaded, by the paths that beaker knows them by

// ── The storage ────────────────────────────────────────────────────────────

const own = new Map(); // The sizes of the owner's photos, by path
const sizes = new Map(); // The sizes of the files, by name. The page shows their sum
const ids = new Map();
// Undefined if this browser stores nothing, for example in a private window. Then the page keeps the lines of the files.
let root;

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
  if (!root) return site.lines[name] && new TextEncoder().encode(site.lines[name]);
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
// The program waits for a promise, also if there is no storage.
const append = async (name, lines) => (root ? store(name, lines) : keepLines(name, lines));

function keepLines(name, lines) {
  site.lines[name] = `${site.lines[name] ?? ''}${lines}\n`;
  postMessage({ lines: [name, lines] });
}

const store = (name, lines) => inTurn(async () => {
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
  paths.forEach((path, i) => ids.set(path, newIds[i]));
  const added = paths.filter(path => files.has(path) && !own.has(path));
  const lines = added.map(path => JSON.stringify({ path, size: files.get(path).size }));
  added.forEach(path => own.set(path, files.get(path).size));
  if (!root) return;
  if (lines.length) await append('photos.jsonl', lines.join('\n'));
  // Also those that did not fit before, or not completely, and were added again
  countAll().then(() => {
    // The page may have heard the sizes before these photos were opened. Then it doesn't know yet that some have no whole copy.
    if (paths.some(path => own.has(path) && !files.has(path) && !isStored(path))) tellOwn();
    const open = paths.filter(path => files.has(path) && !isStored(path));
    copying = copying.then(async () => {
      for (const path of open) if (!hasFailed) await keep(path).catch(() => {});
    });
  });
}

const isStored = path => sizes.get(`originals/${ids.get(path)}`) === own.get(path);

// Photos are large, so nothing else waits for them.
let copying = Promise.resolve();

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
    note(`originals/${name}`, file.size);
  } catch {
    copy.truncate(0); // The disk is full
  } finally {
    copy.close();
  }
}

// Downloads of the example photos that beaker needs next. One after the other, each would wait for its answer first.
const ahead = new Map();
const fetchExample = path => fetch(new URL(path.replace(/^examples/, '.'), site.examples));

function lookAhead(paths) {
  for (const path of paths.filter(path => !ahead.has(path))) {
    ahead.set(path, fetchExample(path));
    ahead.get(path).catch(() => {}); // `fileOf` reports it
  }
}

async function fileOf(path, id) {
  if (site.avoid.includes(path)) {
    throw new Error('it needs more memory than this browser has. Add it again in a smaller size');
  }
  if (own.has(path)) {
    // The file that was chosen can be on a card that is gone by now.
    const stored = await open(`originals/${id}`, false).catch(() => {});
    if (stored?.size === own.get(path)) return stored;
  }
  const file = files.get(path);
  if (file) return file;
  if (own.has(path)) throw new Error('this browser had no room to keep it. Add it again to see it in full');
  // One of the example photos
  const early = ahead.get(path);
  ahead.delete(path);
  const answer = await (early ?? fetchExample(path));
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

function add(to, name, start, content) {
  const type = TYPES[name.split('.').pop().toLowerCase()] ?? 'application/octet-stream';
  const file = new File([content], name.split('/').pop(), { type });
  to.files.push(file);
  to.parts.push(start, file);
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
  const without = [...own.keys()].filter(path => ids.has(path) && !isStored(path));
  postMessage({ own: JSON.stringify({ paths: [...own.keys()].sort(), bytes, without_original: without.length }) });
}

// ── The page ───────────────────────────────────────────────────────────────

let resting;
const { port1, port2 } = new MessageChannel();
const breaths = [];
port1.onmessage = () => breaths.shift()();

globalThis.beaker = {
  load, save, append, addPhotos, readPhoto, lookAhead, giveFiles,
  beginFiles: () => { made = { files: [], parts: [] }; },
  // The memory of the program may move, so everything is copied before anything else happens.
  addFile: (name, start, bytes) => add(made, name, start.slice(), bytes.slice()),
  addOriginal: (name, start, path, id) => {
    const [to, copy] = [made, start.slice()]; // Other files may be made by then
    return fileOf(path, id).then(file => add(to, name, copy, file));
  },
  isOwn: path => own.has(path),
  canStore: () => !!root,
  density: () => site.density,
  models: () => site.models,
  runtime: () => site.runtime,
  tell: (text, pixels) => postMessage({ text, pixels }, pixels ? [pixels.buffer] : []),
  // Unlike a timer, a message to oneself is not delayed.
  breathe: () => new Promise(resolve => { breaths.push(resolve); port2.postMessage(0); }),
  holds: (path, large) => {
    held = path;
    if (large !== heldLarge) postMessage({ holds: large });
    heldLarge = large;
  },
  // WebAssembly keeps the memory of the largest photo, so the page starts a new worker instead.
  rest: () => {
    clearTimeout(resting);
    resting = setTimeout(async () => {
      await Promise.all([writing, copying]);
      postMessage({ rests: received, bytes: memory.buffer.byteLength });
    }, 5000);
  },
};

// The program cannot go on after it has run out of memory, or after any other panic.
let held, heldLarge;
let hasFailed = false;
for (const type of ['error', 'unhandledrejection']) {
  addEventListener(type, async event => {
    if (hasFailed) return;
    hasFailed = true;
    event.preventDefault();
    const { message } = event.reason ?? event.error ?? event;
    await Promise.all([writing, copying]);
    postMessage({ failed: String(message), held });
  });
}

let hasBegun;
const answers = {
  start: about => {
    site = about;
    hasBegun = begin().catch(() => { root = undefined; });
  },
  async program(module) {
    const work = await import('./beaker-work.js');
    await hasBegun;
    ({ memory } = await work.default({ module_or_path: module }));
    program = work;
    inbox.splice(0).forEach(order => program.take_order(order));
    if (root) countAll();
  },
  files: chosen => chosen.forEach(([path, file]) => files.set(path, file)),
  order: text => (program ? program.take_order(text) : inbox.push(text)),
  append,
  removeOwn: () => {
    [own, ids, sizes, files].forEach(all => all.clear());
    [site.avoid, site.lines] = [[], {}];
    // The next photo can have the same name.
    program?.forget_photos();
    const copied = copying;
    inTurn(async () => {
      await copied;
      for (const [directory, handle] of Object.entries(root)) {
        for await (const [name, { kind }] of handle.entries()) {
          if (kind === 'file') await handle.removeEntry(name).catch(() => {});
        }
        sizes.clear();
      }
      tellOwn();
    }).then(() => postMessage({ hasRemoved: true }));
  },
};

onmessage = ({ data: [question, ...details] }) => {
  received++;
  clearTimeout(resting);
  return answers[question](...details);
};
