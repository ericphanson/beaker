// The slow lines of visit.mjs and waits.mjs. slow.py imitates a slow processor.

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
export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
