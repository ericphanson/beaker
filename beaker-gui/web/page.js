// What the page does for beaker: files, pictures, models, the history, and what browsers know about the screen. It has
// the functions of beaker-gui/src/web.rs.

// A preview is in pr/<number>/ and uses the models of the main site.
const SITE = new URL('./', location.href.replace(/[?#].*/, ''));
const MODELS = new URL(/\/pr\/\d+\/$/.test(SITE.pathname) ? '../../models/' : 'models/', SITE);
const DETECTOR = 'bird-orientation-detector-v2.1.0/bird-orientation-detector-v2.1.0.onnx';
const KEPT = 'beaker models';
const RAW = '.cr2,.cr3,.nef,.arw,.dng,.raf,.orf,.rw2,.pef,.srw';

const isTouch = matchMedia('(pointer: coarse)').matches;

// ── Files ──────────────────────────────────────────────────────────────────

const files = new Map(); // By the paths that beaker knows them by

function keep(chosen) {
  const paths = [...chosen].map(file => {
    const name = file.webkitRelativePath || file.name;
    // Phones call every photo "image.jpg", so other files get other names.
    for (let k = 1; ; k++) {
      const path = k === 1 ? name : name.replace(/(\.[^.]*)?$/, ` (${k})$1`);
      const known = files.get(path);
      const isSame = known && known.size === file.size && known.lastModified === file.lastModified;
      if (known && !isSame) continue;
      files.set(path, file);
      return path;
    }
  });
  return [...new Set(paths)].sort();
}

function pick(folder) {
  return new Promise(resolve => {
    const input = Object.assign(document.createElement('input'), { type: 'file', multiple: true, webkitdirectory: folder });
    if (!folder) input.accept = isTouch ? 'image/jpeg,image/png,image/webp,image/tiff' : `image/*,${RAW}`;
    input.onchange = () => resolve(keep(input.files));
    input.oncancel = () => resolve([]);
    beaker.input = input; // Safari drops the dialog if nothing holds the element
    input.click();
  });
}

async function blob(path) {
  const file = files.get(path);
  if (file) return file;
  // One of the example photos
  const answer = await fetch(new URL(path.replace(/^examples/, './examples'), SITE));
  if (!answer.ok) throw new Error(`The photo could not be loaded (${answer.status})`);
  const loaded = await answer.blob();
  files.set(path, loaded);
  return loaded;
}

let dropped = [];
for (const type of ['dragenter', 'dragover']) {
  addEventListener(type, event => event.preventDefault());
}
addEventListener('drop', event => {
  event.preventDefault();
  event.stopImmediatePropagation(); // Or egui reads all of them into its memory
  dropped.push(...keep(event.dataTransfer.files));
  beaker.wake?.();
}, { capture: true });

// ── Pictures ───────────────────────────────────────────────────────────────

// Decoded photos take a lot of memory, 4 bytes for each pixel, so only the last ones are kept, and large ones are
// decoded one after the other. A small copy of each stays, which is enough for most tiles.
const MOST_PIXELS = isTouch ? 30e6 : 120e6;
const COPY = 640;
const decoded = new Map();
const copies = new Map();
let line = Promise.resolve();

async function whole(path) {
  const known = decoded.get(path);
  if (known) {
    decoded.delete(path);
    decoded.set(path, known);
    return known;
  }
  const bitmap = blob(path).then(file => {
    const load = () => createImageBitmap(file, { imageOrientation: 'from-image' });
    if (file.size < 1e6) return load();
    const next = line.then(load);
    line = next.catch(() => {});
    return next;
  });
  decoded.set(path, bitmap);
  try {
    await bitmap;
  } catch (error) {
    decoded.delete(path);
    throw error;
  }
  let pixels = 0;
  for (const [other, promise] of [...decoded].reverse()) {
    const { width, height } = await promise.catch(() => ({ width: 0, height: 0 }));
    pixels += width * height;
    if (pixels > MOST_PIXELS && other !== path) {
      decoded.delete(other);
      // Another tile may still be drawn from it.
      setTimeout(() => promise.then(image => copies.get(other)?.image !== image && image.close(), () => {}), 2000);
    }
  }
  return bitmap;
}

function canvas(width, height) {
  if (self.OffscreenCanvas) return new OffscreenCanvas(width, height);
  return Object.assign(document.createElement('canvas'), { width, height });
}

function draw(image, from, [width, height]) {
  const target = canvas(width, height);
  const context = target.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  // Browsers lose detail when they shrink a picture to less than half in one step.
  let [source, [x, y, w, h]] = [image, from];
  while (w > 2 * width && h > 2 * height) {
    const half = canvas(Math.ceil(w / 2), Math.ceil(h / 2));
    const small = half.getContext('2d', { willReadFrequently: true });
    small.imageSmoothingQuality = 'high';
    small.drawImage(source, x, y, w, h, 0, 0, half.width, half.height);
    [source, x, y, w, h] = [half, 0, 0, half.width, half.height];
  }
  context.drawImage(source, x, y, w, h, 0, 0, width, height);
  return target;
}

// The pixels of a part of a photo in another size, as RGBA. A width of 0 stands for all of the photo.
async function tile(path, x, y, w, h, width, height) {
  const copy = copies.get(path);
  if (copy) {
    const { width: full, height: high } = copy.size;
    const [partWidth, partHeight] = w ? [w, h] : [full, high];
    const scale = copy.image.width / full;
    if (partWidth * scale >= width || scale >= 1) {
      const part = [w ? x : 0, w ? y : 0, partWidth, partHeight].map(side => side * scale);
      return pixels(draw(copy.image, part, [width, height]));
    }
  }
  const image = await whole(path);
  if (!copy) {
    const scale = Math.min(1, COPY / Math.max(image.width, image.height));
    const size = [image.width, image.height].map(side => Math.max(1, Math.round(side * scale)));
    const small = scale < 1 ? draw(image, [0, 0, image.width, image.height], size) : image;
    copies.set(path, { image: small, size: { width: image.width, height: image.height } });
    if (copies.size > (isTouch ? 150 : 800)) copies.delete(copies.keys().next().value);
  }
  return pixels(draw(image, w ? [x, y, w, h] : [0, 0, image.width, image.height], [width, height]));
}

function pixels(target) {
  return target.getContext('2d').getImageData(0, 0, target.width, target.height).data;
}

// ── Models ─────────────────────────────────────────────────────────────────

const url = new URL(DETECTOR, MODELS).href;
let hasDetector = false;
let ort, session;

async function look() {
  hasDetector = Boolean(await (await caches.open(KEPT)).match(url));
}

// Browsers without a cache, such as those in a private window, download the model each time.
async function detector(tell) {
  const cache = await caches.open(KEPT).catch(() => null);
  let bytes = await cache?.match(url).then(answer => answer?.arrayBuffer());
  if (!bytes) {
    const stopped = () => { throw new Error('The model could not be downloaded. Check the connection and try again.'); };
    const answer = await fetch(url).catch(stopped);
    if (!answer.ok) throw new Error(`The model could not be downloaded. The server answered ${answer.status}.`);
    const all = Number(answer.headers.get('Content-Length')) || 0;
    const parts = [];
    let done = 0;
    for (const reader = answer.body.getReader(); ;) {
      const { done: isOver, value } = await reader.read().catch(stopped);
      if (isOver) break;
      parts.push(value);
      tell(done += value.length, all);
    }
    bytes = await new Blob(parts).arrayBuffer();
    await cache?.put(url, new Response(bytes)).catch(() => {});
    hasDetector = Boolean(cache);
    // Or the browser may throw it away when it needs the room.
    navigator.storage?.persist?.().catch(() => {});
  }
  if (!session) {
    ort = await import('../ort/ort.wasm.min.mjs');
    ort.env.wasm.wasmPaths = new URL('../ort/', import.meta.url).href;
    ort.env.wasm.proxy = true; // Run the model in a worker
    session = ort.InferenceSession.create(new Uint8Array(bytes.slice()), { executionProviders: ['wasm'] });
    session.catch(() => { session = null; });
  }
  await session;
  return new Uint8Array(bytes);
}

async function detect(input, side) {
  const photo = new ort.Tensor('float32', input, [1, 3, side, side]);
  const outputs = await (await session).run({ photo });
  return ['boxes', 'logits', 'directions', 'pose', 'habitat'].map(name => outputs[name].data);
}

// ── The history ────────────────────────────────────────────────────────────

const VIA = ['in', 'tab'];

// An address in the owner's photos leads nowhere after a reload, because the page has lost them.
if (history.state?.own) history.replaceState(null, '', '#life');

const address = () => location.hash || '#life';
const via = () => Math.max(0, VIA.indexOf(history.state?.via ?? 'tab'));
const push = (address, via, own) => history.pushState({ via: VIA[via], own }, '', address);
const replace = (address, via, own) => history.replaceState({ via: VIA[via], own }, '', address);

// ── The screen ─────────────────────────────────────────────────────────────

const probe = document.getElementById('safe');
let safe = [0, 0, 0, 0];

function measure() {
  const style = getComputedStyle(probe);
  safe = ['Top', 'Right', 'Bottom', 'Left'].map(side => parseFloat(style[`padding${side}`]) || 0);
  // Above the keyboard, the canvas is as high as what can be seen.
  const view = visualViewport;
  const isTyping = view && view.scale === 1 && innerHeight - view.height > 100;
  document.getElementById('beaker').style.height = isTyping ? `${view.height}px` : '100%';
  if (isTyping) {
    scrollTo(0, 0);
    safe[2] = 0;
  }
}
for (const target of [window, visualViewport]) target?.addEventListener('resize', measure);
visualViewport?.addEventListener('scroll', () => scrollTo(0, 0));
measure();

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
  const canvas = document.getElementById('beaker');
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

let lock;
async function stayAwake(isWanted) {
  if (!isWanted) {
    await lock?.release().catch(() => {});
    lock = null;
  } else if (!lock || lock.released) {
    lock = await navigator.wakeLock?.request('screen').catch(() => null);
  }
}

// ── Settings ───────────────────────────────────────────────────────────────

const quietly = act => {
  try {
    return act();
  } catch {
    return undefined; // Without cookies there is no storage
  }
};

export const beaker = {
  files, keep, pick, tile, detector, detect, address, via, push, replace, stayAwake,
  back: () => history.back(),
  read: async path => new Uint8Array(await (await blob(path)).arrayBuffer()),
  dropped: () => dropped.splice(0),
  hasDetector: () => hasDetector,
  covered: () => safe,
  canPickFolders: () => !isTouch && 'webkitdirectory' in HTMLInputElement.prototype,
  typing: (...sides) => { field = sides[2] > sides[0] ? sides : null; },
  isCalm: () => matchMedia('(prefers-reduced-motion: reduce)').matches,
  hasFinger: () => matchMedia('(pointer: coarse)').matches,
  buzz: time => quietly(() => navigator.vibrate?.(time)),
  stored: key => quietly(() => localStorage.getItem(key)) ?? undefined,
  store: (key, text) => quietly(() => localStorage.setItem(key, text)),
};
await look().catch(() => {});
