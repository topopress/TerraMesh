import type { CRSDefinition, LocalSiteCalibration, TerrainDataset } from '../../types/photogrammetry';
import { localToWGS84, projectWGS84ToCRS } from '../geospatial/crsDatabase';
import { renderOrthomosaicCanvas } from '../geospatial/terrainEngine';

export function triggerFileDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

/**
 * Exports a high-resolution Orthomosaic or DSM PNG alongside a matching georeferenced
 * ESRI/GIS World File (.pgw) calculated in the user's active State Plane / Custom CRS.
 */
export async function exportOrthomosaicAndWorldFile(
  terrain: TerrainDataset,
  crs: CRSDefinition,
  mode: 'rgb' | 'dsm' | 'hillshade',
  siteCal?: LocalSiteCalibration
): Promise<{ pngBlob: Blob; pgwText: string; width: number; height: number }> {
  const width = terrain.orthoWidth ?? 2400;
  const height =
    terrain.orthoWidth && terrain.orthoHeight
      ? terrain.orthoHeight
      : Math.max(256, Math.round((width * terrain.depthM) / Math.max(1, terrain.widthM)));
  const canvas = renderOrthomosaicCanvas(terrain, mode, width, height);

  const pngBlob: Blob = await new Promise((resolve) =>
    canvas.toBlob((b) => resolve(b || new Blob()), 'image/png')
  );

  // Top-left (NW) and Bottom-right (SE) corners in active CRS
  const nwWgs = localToWGS84(
    -terrain.widthM / 2,
    0,
    -terrain.depthM / 2,
    terrain.originLat,
    terrain.originLon,
    terrain.baseElevationM
  );
  const seWgs = localToWGS84(
    terrain.widthM / 2,
    0,
    terrain.depthM / 2,
    terrain.originLat,
    terrain.originLon,
    terrain.baseElevationM
  );

  const nw = projectWGS84ToCRS(nwWgs.lat, nwWgs.lon, nwWgs.elevationM, crs, siteCal);
  const se = projectWGS84ToCRS(seWgs.lat, seWgs.lon, seWgs.elevationM, crs, siteCal);

  const pixelSizeX = (se.easting - nw.easting) / width;
  const pixelSizeY = (se.northing - nw.northing) / height; // Negative (north-up)

  // Standard 6-line ESRI World File (.pgw)
  const pgwText = [
    pixelSizeX.toFixed(8),
    '0.00000000',
    '0.00000000',
    pixelSizeY.toFixed(8),
    (nw.easting + pixelSizeX * 0.5).toFixed(6),
    (nw.northing + pixelSizeY * 0.5).toFixed(6),
  ].join('\r\n') + '\r\n';

  return { pngBlob, pgwText, width, height };
}
