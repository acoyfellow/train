import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const models = [
  { name: 'ROUTER', file: path.resolve(root, '../05-layer05/router.tbin') },
  { name: 'GUARD', file: path.resolve(root, '../05-layer05/guard.tbin') },
  { name: 'NIGHTGLASS', file: process.env.NIGHTGLASS_TBIN || '/home/user/work/nightglass/src/nightglass.tbin' },
];

let h = '#pragma once\n#include <stdint.h>\n';
for (const m of models) {
  const buf = fs.readFileSync(m.file);
  h += `static const uint32_t ${m.name}_TBIN_LEN = ${buf.length};\n`;
  h += `static const uint8_t ${m.name}_TBIN[] = {\n`;
  for (let i = 0; i < buf.length; i += 16) {
    const slice = Array.from(buf.subarray(i, i + 16)).map((b) => '0x' + b.toString(16).padStart(2, '0'));
    h += '  ' + slice.join(',') + ',\n';
  }
  h += '};\n';
}
const outPath = path.join(root, 'main/models_tbin.h');
fs.writeFileSync(outPath, h);
console.log('Wrote', outPath);
