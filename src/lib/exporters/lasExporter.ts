import type { CRSDefinition, LocalSiteCalibration, TerrainDataset } from '../../types/photogrammetry';
import { localToWGS84, projectWGS84ToCRS } from '../geospatial/crsDatabase';

function writeAscii(view: DataView, offset: number, str: string, maxLen: number): void {
  for (let i = 0; i < maxLen; i++) {
    view.setUint8(offset + i, i < str.length ? str.charCodeAt(i) & 0x7f : 0);
  }
}

/**
 * Generates a spec-compliant ASPRS LAS 1.2 binary point cloud (.las) using
 * Point Data Record Format 2 (X, Y, Z scaled int32, Intensity, Classification, 16-bit RGB),
 * plus a CRS PROJ4/WKT Variable Length Record (VLR) projected into the user's active CRS!
 */
export function exportPointCloudToLAS(
  terrain: TerrainDataset,
  crs: CRSDefinition,
  siteCal?: LocalSiteCalibration
): Blob {
  const count = terrain.pointCloudCount;
  const positions = terrain.pointPositions;
  const colors = terrain.pointColors;
  const classes = terrain.pointClassifications;

  // Project all points into the active State Plane / UTM / Custom CRS
  const projX = new Float64Array(count);
  const projY = new Float64Array(count);
  const projZ = new Float64Array(count);

  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity,
    minZ = Infinity,
    maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const lx = positions[i * 3];
    const ly = positions[i * 3 + 1];
    const lz = positions[i * 3 + 2];
    const wgs = localToWGS84(
      lx,
      ly,
      lz,
      terrain.originLat,
      terrain.originLon,
      terrain.baseElevationM
    );
    const p = projectWGS84ToCRS(wgs.lat, wgs.lon, wgs.elevationM, crs, siteCal);
    projX[i] = p.easting;
    projY[i] = p.northing;
    projZ[i] = p.elevation;

    if (p.easting < minX) minX = p.easting;
    if (p.easting > maxX) maxX = p.easting;
    if (p.northing < minY) minY = p.northing;
    if (p.northing > maxY) maxY = p.northing;
    if (p.elevation < minZ) minZ = p.elevation;
    if (p.elevation > maxZ) maxZ = p.elevation;
  }

  // VLR for CRS WKT / PROJ4 description (User ID: LASF_Projection, Record ID: 2112)
  const wktPayload = `PROJCS["${crs.name}",GEOGCS["${crs.datum}"],AUTHORITY["${crs.epsg}"],PROJ4["${crs.proj4}"]]`;
  const vlrDataLen = wktPayload.length + 1;
  const vlrHeaderLen = 54;
  const publicHeaderLen = 227;
  const offsetToPointData = publicHeaderLen + vlrHeaderLen + vlrDataLen;
  const pointRecordLen = 26; // Format 2: 20 bytes core + 6 bytes RGB

  const totalBytes = offsetToPointData + count * pointRecordLen;
  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);

  // Public Header Block (LAS 1.2)
  writeAscii(view, 0, 'LASF', 4);
  view.setUint16(4, 0, true); // File Source ID
  view.setUint16(6, 0, true); // Global Encoding
  // Project ID GUID (bytes 8..23 = zeros)
  view.setUint8(24, 1); // Version Major
  view.setUint8(25, 2); // Version Minor
  writeAscii(view, 26, 'TerraMesh Photogrammetry', 32); // System Identifier
  writeAscii(view, 58, 'TerraMesh Workstation 1.0', 32); // Generating Software

  const now = new Date();
  const startOfYear = new Date(now.getFullYear(), 0, 0);
  const dayOfYear = Math.floor((now.getTime() - startOfYear.getTime()) / 86400000);
  view.setUint16(90, dayOfYear, true);
  view.setUint16(92, now.getFullYear(), true);
  view.setUint16(94, publicHeaderLen, true); // Header Size
  view.setUint32(96, offsetToPointData, true); // Offset to Point Data
  view.setUint32(100, 1, true); // Number of VLRs
  view.setUint8(104, 2); // Point Data Record Format 2 (RGB)
  view.setUint16(105, pointRecordLen, true); // Point Data Record Length
  view.setUint32(107, count, true); // Number of point records
  view.setUint32(111, count, true); // Number of points by return 1

  const scale = crs.units === 'deg' ? 1e-7 : 0.001;
  view.setFloat64(131, scale, true); // X scale
  view.setFloat64(139, scale, true); // Y scale
  view.setFloat64(147, 0.001, true); // Z scale
  view.setFloat64(155, minX, true); // X offset
  view.setFloat64(163, minY, true); // Y offset
  view.setFloat64(171, minZ, true); // Z offset

  view.setFloat64(179, maxX, true);
  view.setFloat64(187, minX, true);
  view.setFloat64(195, maxY, true);
  view.setFloat64(203, minY, true);
  view.setFloat64(211, maxZ, true);
  view.setFloat64(219, minZ, true);

  // VLR Header (54 bytes at offset 227)
  let ptr = publicHeaderLen;
  view.setUint16(ptr, 0, true); // Reserved
  writeAscii(view, ptr + 2, 'LASF_Projection', 16);
  view.setUint16(ptr + 18, 2112, true); // OGC Coordinate System WKT
  view.setUint16(ptr + 20, vlrDataLen, true);
  writeAscii(view, ptr + 22, 'CRS Definition', 32);
  ptr += vlrHeaderLen;
  writeAscii(view, ptr, wktPayload, vlrDataLen);
  ptr += vlrDataLen;

  // Point Data Records (Format 2: 26 bytes each)
  for (let i = 0; i < count; i++) {
    const ix = Math.round((projX[i] - minX) / scale);
    const iy = Math.round((projY[i] - minY) / scale);
    const iz = Math.round((projZ[i] - minZ) / 0.001);

    const r = colors[i * 3];
    const g = colors[i * 3 + 1];
    const b = colors[i * 3 + 2];
    const intensity = Math.round(((r * 0.299 + g * 0.587 + b * 0.114) / 255) * 65535);

    view.setInt32(ptr, ix, true);
    view.setInt32(ptr + 4, iy, true);
    view.setInt32(ptr + 8, iz, true);
    view.setUint16(ptr + 12, intensity, true);
    view.setUint8(ptr + 14, 0x11); // Return 1 of 1
    view.setUint8(ptr + 15, classes[i] || 2); // ASPRS Classification
    view.setInt8(ptr + 16, 0); // Scan Angle
    view.setUint8(ptr + 17, 0); // User Data
    view.setUint16(ptr + 18, 1, true); // Point Source ID
    // 16-bit RGB channels (8-bit shifted to 16-bit per ASPRS spec)
    view.setUint16(ptr + 20, r * 257, true);
    view.setUint16(ptr + 22, g * 257, true);
    view.setUint16(ptr + 24, b * 257, true);

    ptr += pointRecordLen;
  }

  return new Blob([buffer], { type: 'application/octet-stream' });
}
