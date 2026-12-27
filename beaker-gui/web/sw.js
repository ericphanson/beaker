// The site's service worker. GitHub Pages cannot send the two headers that let threads share memory, so this adds them.
// It also keeps the site for offline use.
//
// index.html comes from the network whenever there is one, so a new version appears on the next visit. The other files are
// in directories named after their version (just web-build), so they never change and come from the cache.
//
// GitHub's CDN keeps every answer for ten minutes, also "not found", no matter whether there was a deployment since. And
// its servers switch to a new version one after the other, in about a minute. See `fresh`.
//
// This leaves everything else alone: previews in pr/ have a service worker of their own, and the page keeps the models.

const CACHE = `site ${registration.scope}`;

addEventListener('install', () => skipWaiting());
addEventListener('activate', event => event.waitUntil(clients.claim()));
addEventListener('fetch', event => {
  const { url, method } = event.request;
  if (method !== 'GET' || !url.startsWith(registration.scope)) return;
  const path = url.slice(registration.scope.length).replace(/[?#].*/, '');
  if (path === '' || path === 'index.html') event.respondWith(page(event));
  if (/^(app|ort)-[^/]+\//.test(path)) event.respondWith(file(event, path));
});

async function page(event) {
  const cache = await caches.open(CACHE);
  try {
    const response = isolated(await fresh('index.html'));
    response.headers.set('Cache-Control', 'no-cache'); // Or Safari can show an old page without asking this worker
    if (response.ok) event.waitUntil(update(cache, response.clone()));
    return response;
  } catch (error) { // Offline
    return await cache.match(registration.scope) ?? Response.error();
  }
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

// Loads a file past the CDN. It ignores the query, but takes a path with some letters written as %XX for another file.
function fresh(path) {
  const escape = letter => Math.random() < 0.5 ? letter : `%${letter.charCodeAt(0).toString(16)}`;
  return fetch(registration.scope + path.replace(/[a-z]/g, escape), { cache: 'no-store' });
}

// Keeps the page, and drops the files of older versions.
async function update(cache, response) {
  await cache.put(registration.scope, response.clone());
  const html = await response.text();
  for (const { url } of await cache.keys()) {
    const [directory] = url.slice(registration.scope.length).split('/');
    if (!html.includes(directory)) await cache.delete(url);
  }
}

function isolated({ body, status, statusText, headers: original }) {
  const headers = new Headers(original);
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  return new Response(body, { status, statusText, headers });
}
