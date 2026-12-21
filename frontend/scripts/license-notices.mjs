// Preserve runtime dependency notices alongside the distributed browser assets.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const lock = JSON.parse(readFileSync(resolve(root, 'package-lock.json'), 'utf8'));
const records = ['BioAgent frontend: Apache-2.0. Third-party packages retain their licenses.\n'];
for (const [path, entry] of Object.entries(lock.packages)) {
  if (!path.startsWith('node_modules/') || entry.dev) continue;
  const directory = resolve(root, path);
  const info = JSON.parse(readFileSync(resolve(directory, 'package.json'), 'utf8'));
  records.push(`\n=== ${info.name}@${info.version} ===\nLicense: ${info.license || 'Review required'}\n`);
  const notices = readdirSync(directory).filter(name => /^(licen[sc]e|copying|notice)(\.|$)/i.test(name));
  for (const name of notices) {
    records.push(`\n${name}\n${readFileSync(resolve(directory, name), 'utf8')}\n`);
  }
  if (!notices.length) records.push('No top-level license text found; review package source before distribution.\n');
}
writeFileSync(resolve(root, 'dist/THIRD_PARTY_NOTICES.txt'), records.join(''), 'utf8');
