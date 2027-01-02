// What visit.mjs and waits.mjs share: slow lines, and how to measure a browser. slow.py imitates a slow processor.

import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';

// The version that also tests the website
export const playwright = createRequire(new URL('../../beaker-gui/web/', import.meta.url))('playwright');

// Bits per second, and the milliseconds from a request to its answer. With `local`, downloads take next to no time.
export const LINES = {
  poor: { bits: 1.6e6, trip: 150 }, '4g': { bits: 9e6, trip: 60 }, wifi: { bits: 50e6, trip: 10 }, local: { bits: 1e9, trip: 1 },
};

// Runs in the page before anything else. Until the worker has its program, the page makes the tiles of the examples itself.
// Calls `window.hasTile` for each, with the time, and whether it makes no more.
export const watchTiles = () => {
  let own, pending = 0;
  Object.defineProperty(window, 'beaker', { configurable: true, get: () => own, set: beaker => {
    own = beaker;
    const { tile } = beaker;
    beaker.tile = tile && (async (...details) => {
      pending++;
      const pixels = await tile(...details).finally(() => { pending--; });
      const at = performance.timeOrigin + performance.now();
      setTimeout(() => window.hasTile(at, !pending), 50); // Beaker begins the next one meanwhile
      return pixels;
    });
  } });
};

// Runs in the page before anything else. Calls `window.hasCut` whenever all birds are cut out that the page has asked for last.
export const watchCuts = () => {
  let birds = new Set();
  const Real = Worker;
  window.Worker = class extends Real {
    constructor(...details) {
      super(...details);
      this.addEventListener('message', ({ data: { text } }) => {
        const [, answer] = text ? JSON.parse(text) : [];
        const [bird, result] = answer?.Cut ?? answer?.Traced ?? answer?.Joints ?? [];
        // First, each bird comes as a round piece of its photo.
        const isRound = answer?.Cut && result.Ok?.[2];
        if (!isRound && birds.delete(bird) && !birds.size) window.hasCut();
      });
    }
    postMessage(message, ...others) {
      const order = Array.isArray(message) && message[0] === 'order' && JSON.parse(message[1])[1];
      if (order?.Cut) birds = new Set((order.Cut.wants ?? order.Cut).cuts.map(({ number }) => number));
      super.postMessage(message, ...others);
    }
  };
};
export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// How long a loop takes in the page, in milliseconds: how fast this processor is, and whether something else keeps it busy.
export const loop = page => page.evaluate(() => {
  let start, sum = 1;
  // The first time, the browser has yet to optimize it.
  for (let round = 0; round < 2; round++) {
    start = performance.now();
    for (let k = 0; k < 2e8; k++) sum = (Math.imul(sum, 48271) + k) | 0;
  }
  return performance.now() - start + (sum && 0);
});

// The memory of the largest process of the browser with this profile and of all of them, in MB
export const memory = profile => {
  const lines = execFileSync('ps', ['-eo', 'pid,ppid,rss,args'], { maxBuffer: 1e8 }).toString().split('\n').slice(1);
  const all = lines.map(line => line.trim().match(/^(\d+) +(\d+) +(\d+) (.*)/)).filter(Boolean);
  const ours = new Set(all.filter(([, , , , args]) => args.includes(profile)).map(([, pid]) => pid));
  for (let count = 0; count !== ours.size;) {
    count = ours.size;
    for (const [, pid, parent] of all) if (ours.has(parent)) ours.add(pid);
  }
  const sizes = all.filter(([, pid, , , args]) => ours.has(pid) && !args.includes('--type=gpu-process')).map(([, , , size]) => size / 1024);
  return [Math.max(0, ...sizes), sizes.reduce((sum, size) => sum + size, 0)];
};
