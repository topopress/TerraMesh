const { contextBridge } = require('electron');

contextBridge.exposeInMainWorld('terrameshDesktop', {
  isDesktop: true,
  platform: process.platform,
  arch: process.arch,
});
