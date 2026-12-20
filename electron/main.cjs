const { app, BrowserWindow, shell } = require('electron');
const path = require('path');

// Enable full GPU acceleration (WebGPU + Hardware WebGL2 rasterization) on Windows desktops
app.commandLine.appendSwitch('enable-gpu-rasterization');
app.commandLine.appendSwitch('enable-zero-copy');
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.commandLine.appendSwitch('enable-unsafe-webgpu');
// Allow large multi-hundred-image photogrammetry projects (20M–100M+ dense points) to use workstation RAM
app.commandLine.appendSwitch('js-flags', '--max-old-space-size=16384');

let splashWindow = null;
let mainWindow = null;

function sendSplashProgress(percent, message) {
  if (splashWindow && !splashWindow.isDestroyed() && splashWindow.webContents) {
    splashWindow.webContents.send('splash:progress', { percent, message });
  }
}

function createSplashWindow() {
  const iconPath = path.join(__dirname, '..', 'dist', 'assets', 'aistudio', 'mesh_only_f24e297d.png');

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
  const iconPath = path.join(__dirname, '..', 'dist', 'assets', 'aistudio', 'mesh_only_f24e297d.png');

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
