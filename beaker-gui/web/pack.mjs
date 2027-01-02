// Writes a version of each file in Zstandard beside it, which sw.js unpacks: node pack.mjs FILE...

import { appendFile, readFile, writeFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { promisify } from 'node:util';
import { constants, zstdCompress } from 'node:zlib';

// fzstd copies the window for each block, so a larger one takes ten times as long to unpack.
const params = { [constants.ZSTD_c_compressionLevel]: process.env.PROFILE === 'web-quick' ? 3 : 19, [constants.ZSTD_c_windowLog]: 22 };

await Promise.all(process.argv.slice(2).map(async file => {
  const small = await promisify(zstdCompress)(await readFile(file), { params });
  const size = `${basename(file)}: ${small.length.toLocaleString('en')} bytes when compressed`;
  console.log(size);
  // On a slow connection, nobody can do anything before the page has its program. See evaluation/web/SPEED.md.
  const summary = process.env.GITHUB_STEP_SUMMARY;
  if (summary && basename(file) === 'beaker-gui_bg.wasm') await appendFile(summary, `${size}\n`);
  await writeFile(`${file}.zst`, small);
}));
