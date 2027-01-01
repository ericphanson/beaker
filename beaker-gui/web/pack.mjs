// Writes a version of each file in Zstandard beside it, which sw.js unpacks: node pack.mjs FILE...

import { readFile, writeFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { promisify } from 'node:util';
import { constants, zstdCompress } from 'node:zlib';

// fzstd copies the window for each block, so a larger one takes ten times as long to unpack.
const params = { [constants.ZSTD_c_compressionLevel]: 19, [constants.ZSTD_c_windowLog]: 22 };

// On a slow connection, nobody can do anything before the page has its program. See docs/web-speed.md.
// On the branch eph/animation it is higher until the page Animation has become smaller. On main it is 1,660,000.
const MOST = { 'beaker-gui_bg.wasm': 1_760_000 };

await Promise.all(process.argv.slice(2).map(async file => {
  const small = await promisify(zstdCompress)(await readFile(file), { params });
  const most = MOST[basename(file)];
  if (small.length > most) throw new Error(`${file} has ${small.length} bytes when compressed, and the limit is ${most}`);
  await writeFile(`${file}.zst`, small);
}));
