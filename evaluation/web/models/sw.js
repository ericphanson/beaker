// Adds the headers that threads need, and caches the models and ONNX Runtime, so that later visits also work offline.
const KEEP = 'beaker-bench-1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) =>
  e.waitUntil(
    (async () => {
      for (const k of await caches.keys()) if (k !== KEEP) await caches.delete(k);
      await self.clients.claim();
    })(),
  ),
);
self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.method !== 'GET' || (r.cache === 'only-if-cached' && r.mode !== 'same-origin')) return;
  e.respondWith(
    (async () => {
      // The models and ONNX Runtime never change under the same name. Everything else is requested first, so that updates are noticed.
      const lasting = /\/(m|ort)\/|cdn\.jsdelivr\.net/.test(r.url),
        cache = await caches.open(KEEP);
      let answer = lasting ? await cache.match(r.url) : null;
      if (!answer) {
        try {
          answer = await fetch(r);
          if (answer.status === 200) await cache.put(r.url, answer.clone()).catch(() => {});
        } catch (error) {
          answer = await cache.match(r.url);
          if (!answer) throw error;
        }
      }
      if (answer.status === 0) return answer;
      const headers = new Headers(answer.headers);
      headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
      return new Response(answer.body, { status: answer.status, statusText: answer.statusText, headers });
    })(),
  );
});
