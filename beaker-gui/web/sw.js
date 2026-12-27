// The site's service worker. GitHub Pages cannot send the two headers that let threads share memory, so this adds them.
// It also keeps the site for offline use.
//
// index.html comes from the network whenever there is one, so a new version appears on the next visit. The other files are
// in directories named after their version (just web-build), so they never change and come from the cache.
// It leaves everything else alone: previews in pr/ have a service worker of their own, and the page keeps the models.

const CACHE = `site ${registration.scope}`;

addEventListener('install', () => skipWaiting());
addEventListener('activate', event => event.waitUntil(clients.claim()));
addEventListener('fetch', event => {
  const { url, method } = event.request;
  if (method !== 'GET' || !url.startsWith(registration.scope)) return;
  const path = url.slice(registration.scope.length).replace(/[?#].*/, '');
  if (path === '' || path === 'index.html') event.respondWith(page(event));
  if (/^(app|ort)-[^/]+\//.test(path)) event.respondWith(file(event));
});

async function page(event) {
  const cache = await caches.open(CACHE);
  try {
    const response = isolated(await fetch(event.request.url, { cache: 'no-cache' }));
    response.headers.set('Cache-Control', 'no-cache'); // Or Safari can show an old page without asking this worker
    if (response.ok) event.waitUntil(update(cache, response.clone()));
    return response;
  } catch (error) { // Offline
    return await cache.match(registration.scope) ?? Response.error();
  }
}

async function file(event) {
  const cache = await caches.open(CACHE);
  const kept = await cache.match(event.request);
  if (kept) return kept;
  const response = isolated(await fetch(event.request));
  if (response.ok) event.waitUntil(cache.put(event.request, response.clone()));
  return response;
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
