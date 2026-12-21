import type {
  CRSDefinition,
  DroneImage,
  LocalSiteCalibration,
  TerrainDataset,
} from '../../types/photogrammetry';
import { localToWGS84, projectWGS84ToCRS } from '../geospatial/crsDatabase';
import {
  isCellCovered,
  projectWorldToDroneImage,
  renderOrthomosaicCanvas,
} from '../geospatial/terrainEngine';

/**
 * Evaluates whether a world (localX, localZ) coordinate lies inside the real reconstructed
 * drone flight coverage area (using terrain.coverageMask or calibrated camera frustums).
 */
export function isInsideSurveyFootprint(
  localX: number,
  localZ: number,
  terrain: TerrainDataset,
  images?: DroneImage[]
): boolean {
  if (terrain.coverageMask && terrain.coverageMask.length > 0 && terrain.hasReconstructedSurface) {
    return isCellCovered(terrain, localX, localZ);
  }

  if (images && images.length > 0) {
    for (let i = 0; i < images.length; i++) {
      if (projectWorldToDroneImage(localX, 0, localZ, images[i]) !== null) {
        return true;
      }
    }
    return false;
  }

  return false;
}

/**
 * Renders an orthomosaic canvas WITH true alpha transparency outside the real drone coverage area
 * (or filled with a clean solid background for JPEG export).
 */
export function renderTransparentOrthomosaicCanvas(
  terrain: TerrainDataset,
  mode: 'rgb' | 'dsm' | 'hillshade',
  width: number,
  height: number,
  options?: {
    transparentOutside?: boolean;
    opaqueBackgroundHex?: string;
    images?: DroneImage[];
  }
): HTMLCanvasElement {
  const transparentOutside = options?.transparentOutside ?? true;

  // Fast path for high-res Step 3 RGB orthomosaic (avoids 67M-pixel JS loop & double copies!)
  if (mode === 'rgb' && terrain.orthoRgba && terrain.orthoWidth && terrain.orthoHeight) {
    const baseCanvas = renderOrthomosaicCanvas(terrain, 'rgb', width, height);
    if (transparentOutside) {
      return baseCanvas;
    }
    const outCanvas = document.createElement('canvas');
    outCanvas.width = width;
    outCanvas.height = height;
    const outCtx = outCanvas.getContext('2d');
    if (!outCtx) return baseCanvas;
    outCtx.fillStyle = options?.opaqueBackgroundHex || '#ffffff';
    outCtx.fillRect(0, 0, width, height);
    outCtx.drawImage(baseCanvas, 0, 0, width, height);
    return outCanvas;
  }

  const baseCanvas = renderOrthomosaicCanvas(terrain, mode, width, height);
  const ctx = baseCanvas.getContext('2d');
  if (!ctx) return baseCanvas;

  const imgData = ctx.getImageData(0, 0, width, height);
  const data = imgData.data;

  // Parse optional opaque background for JPEG
  let bgR = 255;
  let bgG = 255;
  let bgB = 255;
  if (options?.opaqueBackgroundHex) {
    const hex = options.opaqueBackgroundHex.replace('#', '');
    if (hex.length === 6) {
      bgR = parseInt(hex.slice(0, 2), 16);
      bgG = parseInt(hex.slice(2, 4), 16);
      bgB = parseInt(hex.slice(4, 6), 16);
    }
  }

  const hasTrueAlpha = Boolean(terrain.coverageMask && terrain.hasReconstructedSurface);

  for (let py = 0; py < height; py++) {
    const localZ = -terrain.depthM / 2 + (py / Math.max(1, height - 1)) * terrain.depthM;
    for (let px = 0; px < width; px++) {
      const idx = (py * width + px) * 4;
      const localX = -terrain.widthM / 2 + (px / Math.max(1, width - 1)) * terrain.widthM;
      const inside = hasTrueAlpha
        ? data[idx + 3] > 20
        : isInsideSurveyFootprint(localX, localZ, terrain, options?.images);

      if (!inside) {
        if (transparentOutside) {
          data[idx] = 0;
          data[idx + 1] = 0;
          data[idx + 2] = 0;
          data[idx + 3] = 0;
        } else {
          data[idx] = bgR;
          data[idx + 1] = bgG;
          data[idx + 2] = bgB;
          data[idx + 3] = 255;
        }
      } else if (!transparentOutside && data[idx + 3] < 255) {
        const a = data[idx + 3] / 255;
        data[idx] = Math.round(data[idx] * a + bgR * (1 - a));
        data[idx + 1] = Math.round(data[idx + 1] * a + bgG * (1 - a));
        data[idx + 2] = Math.round(data[idx + 2] * a + bgB * (1 - a));
        data[idx + 3] = 255;
      }
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return baseCanvas;
}

/**
 * Writes a spec-compliant Little-Endian RGBA GeoTIFF 1.1 (.tif) binary file
 * with embedded Alpha Transparency (ExtraSamples = 2, Unassociated Alpha) AND
 * full GeoTIFF spatial reference tags:
 *  - ModelPixelScaleTag (33550)
 *  - ModelTiepointTag (33922)
 *  - GeoKeyDirectoryTag (34735) with ProjectedCSTypeGeoKey (EPSG) & linear units
 *  - GeoAsciiParamsTag (34737)
 */
export function exportOrthomosaicToGeoTIFF(
  terrain: TerrainDataset,
  crs: CRSDefinition,
  mode: 'rgb' | 'dsm' | 'hillshade',
  siteCal?: LocalSiteCalibration,
  images?: DroneImage[],
  requestedWidth?: number
): Blob {
  const nativeW = terrain.orthoWidth ?? 2048;
  const width = requestedWidth ?? nativeW;
  const height =
    terrain.orthoWidth && terrain.orthoHeight && width === terrain.orthoWidth
      ? terrain.orthoHeight
      : Math.max(256, Math.round((width * terrain.depthM) / Math.max(1, terrain.widthM)));

  let rgba: Uint8ClampedArray;
  if (
    mode === 'rgb' &&
    terrain.orthoRgba &&
    terrain.orthoWidth === width &&
    terrain.orthoHeight === height
  ) {
    // Zero-copy direct stream from native Step 3 high-res orthomosaic buffer!
    rgba = terrain.orthoRgba;
  } else {
    const canvas = renderTransparentOrthomosaicCanvas(terrain, mode, width, height, {
      transparentOutside: true,
      images,
    });
    const ctx = canvas.getContext('2d');
    rgba = ctx ? ctx.getImageData(0, 0, width, height).data : new Uint8ClampedArray(width * height * 4);
  }

  // Compute top-left (NW) and bottom-right (SE) coordinates in active CRS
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

  const scaleX = Math.abs((se.easting - nw.easting) / width);
  const scaleY = Math.abs((nw.northing - se.northing) / height);

  const isGeographic = crs.category === 'geographic' || crs.units === 'deg';
  const epsgNum = parseInt(crs.epsg.replace(/\D/g, ''), 10) || (isGeographic ? 4326 : 32767);
  const linearUnitCode = crs.units === 'us-ft' ? 9003 : crs.units === 'ft' ? 9002 : 9001;

  // GeoAsciiParamsTag string (must end with '|' + null terminator)
  const asciiStr = `${crs.name} (${crs.epsg})|${crs.proj4}|\0`;
  const asciiBytes = new Uint8Array(asciiStr.length);
  for (let i = 0; i < asciiStr.length; i++) {
    asciiBytes[i] = asciiStr.charCodeAt(i) & 0x7f;
  }

  // GeoKeyDirectoryTag (uint16 array: header [1, 1, 0, numKeys] + 4 uint16 per key)
  const geoKeys: number[] = isGeographic
    ? [
        1, 1, 0, 4,
        1024, 0, 1, 2, // GTModelTypeGeoKey = ModelTypeGeographic
        1025, 0, 1, 1, // GTRasterTypeGeoKey = RasterPixelIsArea
        1026, 34737, asciiStr.length - 1, 0, // GTCitationGeoKey
        2048, 0, 1, 4326, // GeographicTypeGeoKey = WGS84
      ]
    : [
        1, 1, 0, 5,
        1024, 0, 1, 1, // GTModelTypeGeoKey = ModelTypeProjected
        1025, 0, 1, 1, // GTRasterTypeGeoKey = RasterPixelIsArea
        1026, 34737, asciiStr.length - 1, 0, // GTCitationGeoKey
        3072, 0, 1, epsgNum, // ProjectedCSTypeGeoKey
        3076, 0, 1, linearUnitCode, // ProjLinearUnitsGeoKey (9001=m, 9003=ftUS)
      ];

  // TIFF IFD entries (sorted ascending by tag ID as required by TIFF 6.0 spec)
  // 16 tags total:
  // 256 ImageWidth
  // 257 ImageLength
  // 258 BitsPerSample (4 x SHORT = 8 bytes -> out-of-line)
  // 259 Compression (1 = Uncompressed)
  // 262 PhotometricInterpretation (2 = RGB)
  // 273 StripOffsets (single contiguous strip)
  // 277 SamplesPerPixel (4 = RGBA)
  // 278 RowsPerStrip (height)
  // 279 StripByteCounts (width * height * 4)
  // 284 PlanarConfiguration (1 = Chunky RGBA)
  // 305 Software (ASCII -> out-of-line)
  // 338 ExtraSamples (2 = Unassociated Alpha for full transparency!)
  // 33550 ModelPixelScaleTag (3 x DOUBLE = 24 bytes)
  // 33922 ModelTiepointTag (6 x DOUBLE = 48 bytes)
  // 34735 GeoKeyDirectoryTag (N x SHORT)
  // 34737 GeoAsciiParamsTag (ASCII)
  const softwareStr = 'TerraMesh Photogrammetry Workstation\0';
  const numTags = 16;

  const headerSize = 8;
  const ifdSize = 2 + numTags * 12 + 4; // count + entries + nextIFDOffset(0)
  const extraDataStart = headerSize + ifdSize;

  // Out-of-line tag payload offsets (aligned cleanly on 8-byte boundaries)
  const align8 = (n: number) => (n + 7) & ~7;

  const bitsPerSampleOffset = align8(extraDataStart); // 8 bytes
  const softwareOffset = align8(bitsPerSampleOffset + 8); // softwareStr.length
  const pixelScaleOffset = align8(softwareOffset + softwareStr.length); // 24 bytes
  const tiepointOffset = align8(pixelScaleOffset + 24); // 48 bytes
  const geoKeyOffset = align8(tiepointOffset + 48); // geoKeys.length * 2
  const geoAsciiOffset = align8(geoKeyOffset + geoKeys.length * 2); // asciiBytes.length
  const pixelDataOffset = align8(geoAsciiOffset + asciiBytes.length);

  const stripByteCount = width * height * 4;

  // Allocate ONLY the tiny TIFF header + GeoTIFF IFD tags (~600 bytes) and stream pixel data directly
  // into Blob parts (avoids duplicating 256MB+ buffers for 8192x8192 high-res orthomosaics!)
  const headerBuffer = new ArrayBuffer(pixelDataOffset);
  const view = new DataView(headerBuffer);
  const bytes = new Uint8Array(headerBuffer);

  // TIFF Header (Little-Endian)
  view.setUint8(0, 0x49); // 'I'
  view.setUint8(1, 0x49); // 'I'
  view.setUint16(2, 42, true); // TIFF magic
  view.setUint32(4, headerSize, true); // Offset to first IFD

  // IFD Entry writer
  view.setUint16(headerSize, numTags, true);
  let entryPtr = headerSize + 2;
  const writeTag = (tag: number, type: number, count: number, valueOrOffset: number) => {
    view.setUint16(entryPtr, tag, true);
    view.setUint16(entryPtr + 2, type, true);
    view.setUint32(entryPtr + 4, count, true);
    if (type === 3 && count === 1) {
      // Inline SHORT
      view.setUint16(entryPtr + 8, valueOrOffset, true);
      view.setUint16(entryPtr + 10, 0, true);
    } else {
      view.setUint32(entryPtr + 8, valueOrOffset, true);
    }
    entryPtr += 12;
  };

  // TIFF field types: 2=ASCII, 3=SHORT, 4=LONG, 12=DOUBLE
  writeTag(256, 4, 1, width);
  writeTag(257, 4, 1, height);
  writeTag(258, 3, 4, bitsPerSampleOffset);
  writeTag(259, 3, 1, 1); // Uncompressed
  writeTag(262, 3, 1, 2); // RGB
  writeTag(273, 4, 1, pixelDataOffset);
  writeTag(277, 3, 1, 4); // 4 samples per pixel (R, G, B, Alpha)
  writeTag(278, 4, 1, height);
  writeTag(279, 4, 1, stripByteCount);
  writeTag(284, 3, 1, 1); // Chunky interleaved
  writeTag(305, 2, softwareStr.length, softwareOffset);
  writeTag(338, 3, 1, 2); // ExtraSamples: 2 = Unassociated alpha transparency
  writeTag(33550, 12, 3, pixelScaleOffset);
  writeTag(33922, 12, 6, tiepointOffset);
  writeTag(34735, 3, geoKeys.length, geoKeyOffset);
  writeTag(34737, 2, asciiBytes.length, geoAsciiOffset);

  // Next IFD offset = 0
  view.setUint32(entryPtr, 0, true);

  // Write out-of-line tag values
  for (let i = 0; i < 4; i++) {
    view.setUint16(bitsPerSampleOffset + i * 2, 8, true);
  }
  for (let i = 0; i < softwareStr.length; i++) {
    bytes[softwareOffset + i] = softwareStr.charCodeAt(i) & 0x7f;
  }

  // ModelPixelScaleTag: [scaleX, scaleY, 0]
  view.setFloat64(pixelScaleOffset, scaleX, true);
  view.setFloat64(pixelScaleOffset + 8, scaleY, true);
  view.setFloat64(pixelScaleOffset + 16, 0.0, true);

  // ModelTiepointTag: [i=0, j=0, k=0, X=nw.easting, Y=nw.northing, Z=0]
  view.setFloat64(tiepointOffset, 0.0, true);
  view.setFloat64(tiepointOffset + 8, 0.0, true);
  view.setFloat64(tiepointOffset + 16, 0.0, true);
  view.setFloat64(tiepointOffset + 24, nw.easting, true);
  view.setFloat64(tiepointOffset + 32, nw.northing, true);
  view.setFloat64(tiepointOffset + 40, 0.0, true);

  // GeoKeyDirectoryTag
  for (let i = 0; i < geoKeys.length; i++) {
    view.setUint16(geoKeyOffset + i * 2, geoKeys[i], true);
  }

  // GeoAsciiParamsTag
  bytes.set(asciiBytes, geoAsciiOffset);

  const pixelView = new Uint8Array(rgba.buffer as ArrayBuffer, rgba.byteOffset, stripByteCount);
  return new Blob([headerBuffer, pixelView], { type: 'image/tiff' });
}

/**
 * Exports the orthomosaic as a high-quality JPEG (.jpg) with a matching ESRI JPEG World File (.jgw)
 * projected in the active State Plane / UTM / Custom CRS.
 */
export async function exportOrthomosaicToJpgAndJgw(
  terrain: TerrainDataset,
  crs: CRSDefinition,
  mode: 'rgb' | 'dsm' | 'hillshade',
  siteCal?: LocalSiteCalibration,
  images?: DroneImage[],
  requestedWidth?: number,
  jpegQuality = 0.94
): Promise<{ jpgBlob: Blob; jgwText: string; width: number; height: number }> {
  const width = requestedWidth ?? terrain.orthoWidth ?? 2400;
  const height =
    terrain.orthoWidth && terrain.orthoHeight && width === terrain.orthoWidth
      ? terrain.orthoHeight
      : Math.max(256, Math.round((width * terrain.depthM) / Math.max(1, terrain.widthM)));
  const canvas = renderTransparentOrthomosaicCanvas(terrain, mode, width, height, {
    transparentOutside: false,
    opaqueBackgroundHex: '#ffffff',
    images,
  });

  const jpgBlob: Blob = await new Promise((resolve) =>
    canvas.toBlob((b) => resolve(b || new Blob()), 'image/jpeg', jpegQuality)
  );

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

  // Standard 6-line ESRI JGW World File
  const jgwText =
    [
      pixelSizeX.toFixed(8),
      '0.00000000',
      '0.00000000',
      pixelSizeY.toFixed(8),
      (nw.easting + pixelSizeX * 0.5).toFixed(6),
      (nw.northing + pixelSizeY * 0.5).toFixed(6),
    ].join('\r\n') + '\r\n';

  return { jpgBlob, jgwText, width, height };
}
