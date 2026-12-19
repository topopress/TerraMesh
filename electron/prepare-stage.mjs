import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');
const stageDir = path.join(rootDir, 'build-stage');

const rootPkg = JSON.parse(fs.readFileSync(path.join(rootDir, 'package.json'), 'utf8'));

if (!fs.existsSync(path.join(rootDir, 'dist', 'index.html'))) {
  console.error('Error: dist/index.html not found. Run npm run build before staging Electron app.');
  process.exit(1);
}

fs.rmSync(stageDir, { recursive: true, force: true });
fs.mkdirSync(path.join(stageDir, 'electron'), { recursive: true });

// Copy Vite production web bundle
fs.cpSync(path.join(rootDir, 'dist'), path.join(stageDir, 'dist'), {
  recursive: true,
  force: true,
});

// Copy Electron runtime entrypoints
fs.copyFileSync(
  path.join(rootDir, 'electron', 'main.cjs'),
  path.join(stageDir, 'electron', 'main.cjs')
);
fs.copyFileSync(
  path.join(rootDir, 'electron', 'preload.cjs'),
  path.join(stageDir, 'electron', 'preload.cjs')
);

// Write minimal production package.json with zero runtime dependencies
// (all frontend code is bundled by Vite into dist/, preventing node_modules scanning/peer errors)
const stagePkg = {
  name: rootPkg.name || 'terramesh',
  productName: 'TerraMesh',
  version: rootPkg.version || '1.0.0',
  description:
    rootPkg.description ||
    'Drone photogrammetry workstation for 3D meshes, orthomosaics, GCP marking, and LAS/SLPK/DXF export.',
  author: rootPkg.author || 'TerraMesh',
  main: 'electron/main.cjs',
  dependencies: {},
};

fs.writeFileSync(path.join(stageDir, 'package.json'), JSON.stringify(stagePkg, null, 2) + '\n');
console.log(`Staged Electron production app in ${stageDir}`);
