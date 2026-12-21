const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('terrameshDesktop', {
  isDesktop: true,
  platform: process.platform,
  arch: process.arch,
  getDefaultProjectsDir: () => ipcRenderer.invoke('project:getDefaultDir'),
  selectProjectFolder: (defaultPath) => ipcRenderer.invoke('project:selectFolder', defaultPath),
  openProjectDialog: (defaultPath) => ipcRenderer.invoke('project:openFileDialog', defaultPath),
  saveProjectWorkspace: (payload) => ipcRenderer.invoke('project:saveWorkspace', payload),
  loadProjectWorkspace: (projectFilePath) =>
    ipcRenderer.invoke('project:loadWorkspace', projectFilePath),
});
