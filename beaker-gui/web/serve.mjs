// Serves the site on this computer the way GitHub Pages does: below the root, without the headers for shared memory, and
// behind a CDN that keeps every answer for ten minutes.
//
//   node serve.mjs SITE [PORT]

import { createReadStream, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';

const BASE = '/beaker/';
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
};

// `site` returns the directory for a path, so that a test can put another version in its place. With null, the connection
// breaks.
export async function serve(site, port = 0) {
  const cdn = new Map(); // The file for each spelling of a path, or undefined if there was none
  const find = path => {
    const file = join(site(path), path.slice(BASE.length));
    const stat = path.startsWith(BASE) && statSync(file, { throwIfNoEntry: false });
    if (stat && stat.isDirectory() && path.endsWith('/')) return find(`${path}index.html`);
    return stat ? file : undefined;
  };
  const server = createServer((request, response) => {
    const answer = (status, headers) => response.writeHead(status, { 'Cache-Control': 'max-age=600', ...headers });
    const { pathname } = new URL(request.url, 'http://localhost');
    const path = normalize(decodeURIComponent(pathname));
    if (site(path) === null) return response.destroy();
    if (!cdn.has(pathname)) {
      cdn.set(pathname, find(path));
      setTimeout(() => cdn.delete(pathname), 600_000).unref();
    }
    const file = cdn.get(pathname), stat = file && statSync(file);
    if (!stat) return answer(404).end();
    if (stat.isDirectory()) return answer(301, { Location: `${path}/` }).end();
    const etag = `"${stat.mtimeMs}-${stat.size}"`;
    if (request.headers['if-none-match'] === etag) return answer(304, { ETag: etag }).end();
    answer(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream', 'Content-Length': stat.size, ETag: etag });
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
