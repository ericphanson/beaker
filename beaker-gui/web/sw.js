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
// This leaves everything else alone: previews in pr/ have a service worker of their own, and the page keeps the models.

const CACHE = `site ${registration.scope}`;
const [NEXT, LAST] = ['next', 'last'].map(name => `${registration.scope}${name}.html`); // Beside the present index.html

addEventListener('install', () => skipWaiting());
addEventListener('activate', event => event.waitUntil(clients.claim()));
addEventListener('fetch', event => {
  const { url, method } = event.request;
  if (method !== 'GET' || !url.startsWith(registration.scope)) return;
  const path = url.slice(registration.scope.length).replace(/[?#].*/, '');
  if (path === '' || path === 'index.html') event.respondWith(page(event));
  if (/^(app|ort|examples)-[^/]+\//.test(path)) event.respondWith(file(event, path));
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

async function file(event, path) {
  const cache = await caches.open(CACHE);
  const kept = await cache.match(event.request);
  if (kept) return kept;
  let answer = await fetch(event.request);
  for (let wait = 1000; answer.status === 404 && wait < 60_000; wait *= 2) {
    await new Promise(resolve => setTimeout(resolve, wait));
    answer = await fresh(path);
  }
  const response = isolated(answer);
  if (response.ok) event.waitUntil(cache.put(event.request, response.clone()));
  return response;
}

// Loads a file past the CDN, which ignores queries but takes a path with more slashes for another file. Their number
// changes every 5 seconds and repeats after ten minutes, when the CDN has dropped its copy.
function fresh(path) {
  const slashes = '/'.repeat(1 + Math.floor(Date.now() / 5000) % 121);
  return fetch(registration.scope + slashes + path, { cache: 'no-store' });
}

// The page of the version whose files are in this directory has started. Drops all versions but this one and the last.
addEventListener('message', event => event.waitUntil(update(event.data.started)));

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
