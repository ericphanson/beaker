// Serves the site on this computer the way GitHub Pages does: below the root, cached for ten minutes, and without the
// headers for shared memory.
//
//   node serve.mjs SITE [PORT]

import { createReadStream, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';

const BASE = '/beaker/';
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
};

// `site` is a function, so that a test can put another version in its place.
export async function serve(site, port = 0) {
  const server = createServer((request, response) => {
    const answer = (status, headers) => response.writeHead(status, { 'Cache-Control': 'max-age=600', ...headers });
    const path = normalize(decodeURIComponent(new URL(request.url, 'http://localhost').pathname));
    if (!path.startsWith(BASE)) return answer(404).end();
    let file = join(site(), path.slice(BASE.length));
    let found = statSync(file, { throwIfNoEntry: false });
    if (found?.isDirectory()) {
      if (!path.endsWith('/')) return answer(301, { Location: `${path}/` }).end();
      file = join(file, 'index.html');
      found = statSync(file, { throwIfNoEntry: false });
    }
    if (!found?.isFile()) return answer(404).end();
    const etag = `"${found.mtimeMs}-${found.size}"`;
    if (request.headers['if-none-match'] === etag) return answer(304, { ETag: etag }).end();
    answer(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream', 'Content-Length': found.size, ETag: etag });
    createReadStream(file).pipe(response);
  });
  await new Promise(resolve => server.listen(port, '127.0.0.1', resolve));
  const close = () => { server.close(); server.closeAllConnections(); };
  return { address: `http://localhost:${server.address().port}${BASE}`, close };
}

if (import.meta.main) {
  const [site, port = 8080] = process.argv.slice(2);
  console.log((await serve(() => site, Number(port))).address);
}
