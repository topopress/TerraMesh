const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('terraSplash', {
  onProgress: (callback) => {
    if (typeof callback !== 'function') return;
    ipcRenderer.on('splash:progress', (_event, payload) => {
      callback(payload);
    });
  },
});
