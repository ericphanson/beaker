// The site's service worker. GitHub Pages cannot send the two headers that let threads share memory, so this adds them.
// It also keeps the site for offline use.
//
// index.html comes from the network whenever there is one, so a new version appears on the next visit. The other files are
// in directories named after their version (just web-build), so they never change and come from the cache.
//
// A new index.html is only used offline once the page has said that it has started, because the connection can break
// before its files have arrived. The files of the version before stay, because another tab may still run it.
//
// GitHub's CDN can answer with an old copy for ten minutes, even after a deployment, and also keeps "not found" that long.
// Its servers switch to a new version one after the other, in about a minute. See `fresh`.
//
// Programs, fonts and the list of species are downloaded in Zstandard, which takes a quarter to a third less than the gzip
// of GitHub Pages. The build adds the library `fzstd` to the top of this file, because browsers do not unpack Zstandard for
// scripts.
//
// This leaves everything else alone: previews in pr/ have a service worker of their own, and beaker stores the models.

const CACHE = `site ${registration.scope}`;
const [NEXT, LAST] = ['next', 'last'].map(name => `${registration.scope}${name}.html`); // Beside the present index.html

addEventListener('install', () => skipWaiting());
addEventListener('activate', event => event.waitUntil(clients.claim()));
addEventListener('fetch', event => {
  const { method } = event.request;
  const url = event.request.url.replace(/[?#].*/, '');
  if (method !== 'GET' || !url.startsWith(registration.scope)) return;
  const answer = coming.get(url) ?? find(url, event);
  coming.delete(url);
  if (answer) event.respondWith(answer);
});

// Returns nothing for what this file leaves alone. `event` keeps the service worker alive.
function find(url, event) {
  const path = url.slice(registration.scope.length);
  if (path === '' || path === 'index.html') return page(event);
  // Up to beaker 0.8, `runtime` was called `ort`, and a tab with such a version may still be open
  if (/^(app|ort|runtime|examples|backgrounds|fonts)-[^/]+\/.*(?<!\.model)$/.test(path)) return file(url, event, path);
}

// On the first visit the page loads a second time, and tells before what it is going to need. So the downloads begin at
// once and all together. Each answer can be used once.
const coming = new Map();

addEventListener('message', event => {
  const { soon = [], started } = event.data;
  for (const url of soon) {
    const answer = find(url, event);
    coming.set(url, answer);
    event.waitUntil(answer.catch(() => {}));
  }
  if (started) event.waitUntil(update(started));
});

async function page(event) {
  const cache = await caches.open(CACHE);
  const answer = await fresh('index.html').catch(() => null);
  if (!answer) return await cache.match(registration.scope) ?? Response.error(); // Offline
  const response = isolated(answer);
  response.headers.set('Cache-Control', 'no-cache'); // Or Safari can show an old page without asking this worker
  if (response.ok) event.waitUntil(cache.put(NEXT, response.clone()));
  return response;
}

// The browser's own cache needs no second copy.
async function file(url, event, path) {
  const cache = await caches.open(CACHE);
  const name = registration.scope + path.replace(/\/+/g, '/'); // A retry has more slashes, see `fresh`
  const kept = await cache.match(name);
  if (kept) return kept;
  let answer = await (/\.(wasm|ttf|txt)$/.test(path) && unpacked(url)) || await fetch(url, { cache: 'no-store' });
  // beaker/src/session_web.js asks again itself for what runs the models, because the page shows that it waits
  for (let wait = path.startsWith('runtime-') ? Infinity : 1000; answer.status === 404 && wait < 60_000; wait *= 2) {
    await new Promise(resolve => setTimeout(resolve, wait));
    answer = await fresh(path);
  }
  const response = isolated(answer);
  if (response.ok) event.waitUntil(cache.put(name, response.clone()));
  return response;
}

// Returns nothing if the smaller file is not there. Tells the pages how much of it has arrived.
async function unpacked(url) {
  const answer = await fetch(`${url}.zst`, { cache: 'no-store' }).catch(() => null);
  if (!answer?.ok) return;
  const size = Number(answer.headers.get('Content-Length'));
  let zstd, bytes = 0;
  const unpack = new TransformStream({
    start: out => { zstd = new fzstd.Decompress(part => part.length && out.enqueue(part)); },
    transform(part) {
      bytes += part.length;
      if (size) tell({ url, loaded: bytes, size });
      zstd.push(part);
    },
    flush() {
      zstd.push(new Uint8Array(), true);
      if (size) tell({ url, loaded: size, size }); // GitHub compresses this file, too, and `size` is the compressed size
    },
  });
  return new Response(answer.body.pipeThrough(unpack), { headers: { 'Content-Type': 'application/wasm' } });
}

async function tell(message) {
  for (const page of await clients.matchAll({ includeUncontrolled: true })) page.postMessage(message);
}

// Loads a file past the CDN, which ignores queries but takes a path with more slashes for another file. Their number
// changes every 5 seconds and repeats after ten minutes, when the CDN has dropped its copy.
function fresh(path) {
  const slashes = '/'.repeat(1 + Math.floor(Date.now() / 5000) % 121);
  return fetch(registration.scope + slashes + path, { cache: 'no-store' });
}

// The page of the version whose files are in this directory has started. Drops all versions but this one and the last.
async function update(directory) {
  const cache = await caches.open(CACHE);
  const html = async url => (await cache.match(url))?.text();
  const [next, now] = [await html(NEXT), await html(registration.scope)];
  if (!next?.includes(directory)) return;
  if (now !== next) {
    if (now) await cache.put(LAST, await cache.match(registration.scope));
    await cache.put(registration.scope, await cache.match(NEXT));
  }
  const used = next + (await html(LAST) ?? '');
  for (const { url } of await cache.keys()) {
    const [directory, file] = url.slice(registration.scope.length).split('/');
    if (file && !used.includes(directory)) await cache.delete(url);
  }
}

function isolated({ body, status, statusText, headers: original }) {
  const headers = new Headers(original);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(body, { status, statusText, headers });
}
