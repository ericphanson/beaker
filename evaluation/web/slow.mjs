// What visit.mjs and compare.mjs share: slow lines, and the processes of a browser. slow.py imitates a slow processor.

import { execFileSync } from 'node:child_process';
import { createServer, request } from 'node:http';
import { connect } from 'node:net';
import { Transform } from 'node:stream';

// Bits per second, and the milliseconds from a request to its answer. With `local`, downloads take next to no time.
export const LINES = {
  poor: { bits: 1.6e6, trip: 150 }, '4g': { bits: 9e6, trip: 60 }, wifi: { bits: 50e6, trip: 10 }, local: { bits: 1e9, trip: 1 },
};
export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// The processes of the browser with this profile, without the one that draws, and their memory in MB
export function processes(profile) {
  const lines = execFileSync('ps', ['-eo', 'pid,ppid,rss,args'], { maxBuffer: 1e8 }).toString().split('\n').slice(1);
  const all = lines.map(line => line.trim().match(/^(\d+) +(\d+) +(\d+) (.*)/)).filter(Boolean);
  const ours = new Set(all.filter(([, , , , args]) => args.includes(profile)).map(([, pid]) => pid));
  for (let count = 0; count !== ours.size;) {
    count = ours.size;
    for (const [, pid, parent] of all) if (ours.has(parent)) ours.add(pid);
  }
  const found = all.filter(([, pid, , , args]) => ours.has(pid) && !args.includes('--type=gpu-process'));
  return found.map(([, , , size, args]) => ({ args, size: size / 1024 }));
}

// A proxy for the pages of other sites, which imitates a slow line that all connections share. It cannot look into them, so
// `bytes` counts everything that arrives, including what TLS adds.
export async function proxy(line) {
  const state = { bytes: 0 };
  let free = 0; // When the line has sent everything so far
  const slow = isDown => {
    let last = Promise.resolve();
    return new Transform({
      highWaterMark: 1 << 20,
      transform(piece, _, done) {
        const now = performance.now();
        let sent = now;
        if (isDown) {
          state.bytes += piece.length;
          sent = free = Math.max(free, now) + 8000 * piece.length / line.bits;
        }
        const arrives = sleep(sent - now + line.trip / 2);
        last = last.then(() => arrives).then(() => this.push(piece));
        // The next piece may follow as soon as the line is free. That is before this one has arrived.
        sleep(Math.max(0, sent - now - 5)).then(() => done());
      },
      flush(done) { last.then(() => done()); },
    });
  };
  const server = createServer((question, answer) => {
    const { hostname, port, pathname, search } = new URL(question.url);
    const { method, headers } = question;
    const ask = request({ hostname, port, path: pathname + search, method, headers }, found => {
      answer.writeHead(found.statusCode, found.headers);
      found.pipe(slow(true)).pipe(answer);
    });
    ask.on('error', () => answer.destroy());
    question.pipe(slow(false)).pipe(ask);
  });
  server.on('connect', ({ url }, client, head) => {
    const [, host, port] = url.match(/^(.*):(\d+)$/);
    const site = connect(Number(port), host.replace(/^\[|\]$/g, ''), () => {
      client.write('HTTP/1.1 200 OK\r\n\r\n');
      if (head.length) site.write(head);
      client.pipe(slow(false)).pipe(site);
      site.pipe(slow(true)).pipe(client);
    });
    const end = () => { client.destroy(); site.destroy(); };
    client.on('error', end).on('close', end);
    site.on('error', end); // Not when it closes, because pieces may still be on the line
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const close = () => { server.close(); server.closeAllConnections(); };
  return Object.assign(state, { address: `http://127.0.0.1:${server.address().port}`, close });
}
