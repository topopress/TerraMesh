const { app, BrowserWindow, shell, ipcMain, dialog } = require('electron');
const path = require('path');
const fs = require('fs');

// Enable full GPU acceleration (WebGPU + Hardware WebGL2 rasterization) on Windows desktops
app.commandLine.appendSwitch('enable-gpu-rasterization');
app.commandLine.appendSwitch('enable-zero-copy');
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.commandLine.appendSwitch('enable-unsafe-webgpu');
// Allow large multi-hundred-image photogrammetry projects (20M–100M+ dense points) to use workstation RAM
app.commandLine.appendSwitch('js-flags', '--max-old-space-size=16384');

let splashWindow = null;
let mainWindow = null;

function getDefaultProjectsDirPath() {
  return path.join(app.getPath('documents'), 'TerraMesh', 'Projects');
}

function resolveSafeSubpath(rootDir, relPath) {
  if (typeof relPath !== 'string' || !relPath.trim()) {
    throw new Error('Invalid relative artifact path.');
  }
  const normalizedRel = relPath.replace(/\\/g, '/').replace(/^\/+/, '');
  const rootResolved = path.resolve(rootDir);
  const fullResolved = path.resolve(rootResolved, normalizedRel);
  const rootPrefix = rootResolved.endsWith(path.sep) ? rootResolved : rootResolved + path.sep;
  if (fullResolved !== rootResolved && !fullResolved.startsWith(rootPrefix)) {
    throw new Error(`Unsafe path outside project directory: ${relPath}`);
  }
  return fullResolved;
}

function registerProjectIpcHandlers() {
  ipcMain.handle('project:getDefaultDir', async () => {
    const dir = getDefaultProjectsDirPath();
    try {
      fs.mkdirSync(dir, { recursive: true });
    } catch {
      // Directory will be created on project save if Documents is temporarily unavailable
    }
    return dir;
  });

  ipcMain.handle('project:selectFolder', async (_event, defaultPath) => {
    const fallback = defaultPath && typeof defaultPath === 'string' ? defaultPath : getDefaultProjectsDirPath();
    const res = await dialog.showOpenDialog(mainWindow || undefined, {
      title: 'Select TerraMesh Projects Folder',
      defaultPath: fallback,
      properties: ['openDirectory', 'createDirectory'],
    });
    if (res.canceled || !res.filePaths || res.filePaths.length === 0) return null;
    return res.filePaths[0];
  });

  ipcMain.handle('project:openFileDialog', async (_event, defaultPath) => {
    const fallback = defaultPath && typeof defaultPath === 'string' ? defaultPath : getDefaultProjectsDirPath();
    const res = await dialog.showOpenDialog(mainWindow || undefined, {
      title: 'Open TerraMesh Project (.tmproj)',
      defaultPath: fallback,
      properties: ['openFile'],
      filters: [
        { name: 'TerraMesh Project', extensions: ['tmproj'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });
    if (res.canceled || !res.filePaths || res.filePaths.length === 0) return null;
    return res.filePaths[0];
  });

  ipcMain.handle('project:saveWorkspace', async (_event, payload) => {
    if (!payload || typeof payload !== 'object') {
      return { ok: false, error: 'Missing project payload.' };
    }
    const { projectDir, manifestFileName, manifestJson, files } = payload;
    if (typeof projectDir !== 'string' || !projectDir.trim()) {
      return { ok: false, error: 'Invalid project directory.' };
    }
    if (typeof manifestFileName !== 'string' || !manifestFileName.trim() || manifestFileName.includes('/') || manifestFileName.includes('\\')) {
      return { ok: false, error: 'Invalid manifest file name.' };
    }

    try {
      const rootDir = path.resolve(projectDir);
      fs.mkdirSync(rootDir, { recursive: true });
      // Ensure standard TerraMesh / Pix4D-style folder structure always exists
      fs.mkdirSync(path.join(rootDir, '1_initial'), { recursive: true });
      fs.mkdirSync(path.join(rootDir, '2_densification'), { recursive: true });
      fs.mkdirSync(path.join(rootDir, '3_dsm_ortho'), { recursive: true });

      const manifestPath = resolveSafeSubpath(rootDir, manifestFileName);
      fs.writeFileSync(manifestPath, manifestJson, 'utf8');

      let totalBytes = Buffer.byteLength(manifestJson, 'utf8');

      if (Array.isArray(files)) {
        for (const entry of files) {
          if (!entry || typeof entry.relPath !== 'string') continue;
          const targetPath = resolveSafeSubpath(rootDir, entry.relPath);
          fs.mkdirSync(path.dirname(targetPath), { recursive: true });
          const buf =
            typeof entry.data === 'string'
              ? Buffer.from(entry.data, 'utf8')
              : Buffer.from(entry.data.buffer, entry.data.byteOffset, entry.data.byteLength);
          fs.writeFileSync(targetPath, buf);
          totalBytes += buf.byteLength;
        }
      }

      return {
        ok: true,
        projectDir: rootDir,
        projectFilePath: manifestPath,
        sizeBytes: totalBytes,
      };
    } catch (err) {
      return {
        ok: false,
        error: err && err.message ? err.message : 'Failed to save project workspace to disk.',
      };
    }
  });

  ipcMain.handle('project:loadWorkspace', async (_event, projectFilePath) => {
    if (typeof projectFilePath !== 'string' || !projectFilePath.trim()) {
      return { ok: false, error: 'Invalid project file path.' };
    }
    try {
      const resolvedFile = path.resolve(projectFilePath);
      if (!fs.existsSync(resolvedFile)) {
        return { ok: false, error: `Project file not found: ${resolvedFile}` };
      }

      const rawBuf = fs.readFileSync(resolvedFile);
      // Detect if user opened a browser-exported ZIP-packed .tmproj archive
      if (rawBuf.length >= 4 && rawBuf[0] === 0x50 && rawBuf[1] === 0x4b && rawBuf[2] === 0x03 && rawBuf[3] === 0x04) {
        return {
          ok: true,
          isZipArchive: true,
          projectDir: path.dirname(resolvedFile),
          projectFilePath: resolvedFile,
          zipBytes: new Uint8Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength),
        };
      }

      const manifestText = rawBuf.toString('utf8');
      const manifest = JSON.parse(manifestText);
      const rootDir = path.dirname(resolvedFile);
      const files = {};

      const artifactPaths = [];
      if (manifest && manifest.artifacts && typeof manifest.artifacts === 'object') {
        for (const val of Object.values(manifest.artifacts)) {
          if (typeof val === 'string') artifactPaths.push(val);
        }
      }
      if (manifest && Array.isArray(manifest.imageFiles)) {
        for (const imgEntry of manifest.imageFiles) {
          if (imgEntry && typeof imgEntry.relPath === 'string') {
            artifactPaths.push(imgEntry.relPath);
          }
        }
      }

      for (const relPath of artifactPaths) {
        try {
          const full = resolveSafeSubpath(rootDir, relPath);
          if (fs.existsSync(full)) {
            const dataBuf = fs.readFileSync(full);
            files[relPath] = new Uint8Array(dataBuf.buffer, dataBuf.byteOffset, dataBuf.byteLength);
          }
        } catch {
          // Skip unreadable optional artifact
        }
      }

      return {
        ok: true,
        isZipArchive: false,
        projectDir: rootDir,
        projectFilePath: resolvedFile,
        manifest,
        files,
      };
    } catch (err) {
      return {
        ok: false,
        error: err && err.message ? err.message : 'Failed to load project workspace from disk.',
      };
    }
  });
}

function sendSplashProgress(percent, message) {
  if (splashWindow && !splashWindow.isDestroyed() && splashWindow.webContents) {
    splashWindow.webContents.send('splash:progress', { percent, message });
  }
}

function getAppIconPath() {
  const candidates =
    process.platform === 'win32'
      ? [
          path.join(__dirname, 'icons', 'icon.ico'),
          path.join(__dirname, 'icons', 'icon.png'),
          path.join(__dirname, '..', 'dist', 'assets', 'aistudio', 'terramesh-icon.png'),
        ]
      : [
          path.join(__dirname, 'icons', 'icon.png'),
          path.join(__dirname, '..', 'dist', 'assets', 'aistudio', 'terramesh-icon.png'),
        ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return candidates[0];
}

function createSplashWindow() {
  const iconPath = getAppIconPath();

  splashWindow = new BrowserWindow({
    width: 520,
    height: 380,
    resizable: false,
    movable: true,
    minimizable: false,
    maximizable: false,
    frame: false,
    alwaysOnTop: true,
    center: true,
    show: false,
    backgroundColor: '#0d1117',
    icon: iconPath,
    webPreferences: {
      preload: path.join(__dirname, 'splash-preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  splashWindow.loadFile(path.join(__dirname, 'splash.html'));

  splashWindow.once('ready-to-show', () => {
    if (splashWindow && !splashWindow.isDestroyed()) {
      splashWindow.show();
      sendSplashProgress(15, 'Starting TerraMesh runtime...');
    }
  });

  splashWindow.on('closed', () => {
    splashWindow = null;
  });
}

function createMainWindow() {
  const splashShownAt = Date.now();
  const minSplashDurationMs = 1500;
  const iconPath = getAppIconPath();

  mainWindow = new BrowserWindow({
    width: 1480,
    height: 940,
    minWidth: 1120,
    minHeight: 720,
    show: false,
    backgroundColor: '#0d1117',
    title: 'TerraMesh — Drone Photogrammetry Workstation',
    icon: iconPath,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      webgl: true,
      sandbox: true,
    },
  });

  let revealed = false;
  const revealMainWindow = () => {
    if (revealed || !mainWindow || mainWindow.isDestroyed()) return;
    revealed = true;

    sendSplashProgress(100, 'Launching TerraMesh workstation...');
    const elapsed = Date.now() - splashShownAt;
    const waitMs = Math.max(220, minSplashDurationMs - elapsed);

    setTimeout(() => {
      if (splashWindow && !splashWindow.isDestroyed()) {
        splashWindow.close();
      }
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.show();
        mainWindow.focus();
      }
    }, waitMs);
  };

  mainWindow.webContents.on('did-start-loading', () => {
    sendSplashProgress(32, 'Initializing GPU acceleration & WebGL2 engine...');
  });

  mainWindow.webContents.on('dom-ready', () => {
    sendSplashProgress(64, 'Loading coordinate systems & photogrammetry modules...');
  });

  mainWindow.webContents.on('did-finish-load', () => {
    sendSplashProgress(88, 'Preparing 3D rayCloud & project workspace...');
  });

  mainWindow.once('ready-to-show', () => {
    revealMainWindow();
  });

  // Fallback in case ready-to-show is delayed
  mainWindow.webContents.once('did-finish-load', () => {
    setTimeout(() => {
      revealMainWindow();
    }, 650);
  });

  if (process.env.ELECTRON_DEV_URL) {
    mainWindow.loadURL(process.env.ELECTRON_DEV_URL);
  } else {
    mainWindow.loadFile(path.join(__dirname, '..', 'dist', 'index.html'));
  }

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: 'deny' };
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.whenReady().then(() => {
  registerProjectIpcHandlers();
  createSplashWindow();
  createMainWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createSplashWindow();
      createMainWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
