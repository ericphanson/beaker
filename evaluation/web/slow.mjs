// The slow lines of visit.mjs and waits.mjs. slow.py imitates a slow processor.

// Bits per second, and the milliseconds from a request to its answer. With `local`, downloads take next to no time.
export const LINES = {
  poor: { bits: 1.6e6, trip: 150 }, '4g': { bits: 9e6, trip: 60 }, wifi: { bits: 50e6, trip: 10 }, local: { bits: 1e9, trip: 1 },
};
export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
