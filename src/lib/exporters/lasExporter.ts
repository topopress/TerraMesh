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
 * plus a CRS PROJ4/WKT Variable Length Record (VLR) projected into the user's active CRS.
 *
 * Uses streaming 1M-point Blob chunks with zero intermediate coordinate arrays so
 * massive 20M–100M+ point clouds export cleanly without exceeding ArrayBuffer or RAM limits!
 */
export function exportPointCloudToLAS(
  terrain: TerrainDataset,
  crs: CRSDefinition,
  siteCal?: LocalSiteCalibration,
  includeDisabled = false
): Blob {
  const totalCount = terrain.pointCloudCount;
  const positions = terrain.pointPositions;
  const colors = terrain.pointColors;
  const classes = terrain.pointClassifications;
  const disabledMask = terrain.pointDisabledMask;
  const originLat = terrain.originLat;
  const originLon = terrain.originLon;
  const baseElevM = terrain.baseElevationM;

  // Pass 1: Stream-compute exact count & projected bounding box with ZERO per-point allocations
  let count = 0;
  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity,
    minZ = Infinity,
    maxZ = -Infinity;

  for (let i = 0; i < totalCount; i++) {
    if (!includeDisabled && disabledMask && disabledMask[i] === 1) continue;
    const o3 = i * 3;
    const wgs = localToWGS84(
      positions[o3],
      positions[o3 + 1],
      positions[o3 + 2],
      originLat,
      originLon,
      baseElevM
    );
    const p = projectWGS84ToCRS(wgs.lat, wgs.lon, wgs.elevationM, crs, siteCal);

    if (p.easting < minX) minX = p.easting;
    if (p.easting > maxX) maxX = p.easting;
    if (p.northing < minY) minY = p.northing;
    if (p.northing > maxY) maxY = p.northing;
    if (p.elevation < minZ) minZ = p.elevation;
    if (p.elevation > maxZ) maxZ = p.elevation;
    count++;
  }

  if (count === 0) {
    minX = 0;
    maxX = 0;
    minY = 0;
    maxY = 0;
    minZ = 0;
    maxZ = 0;
  }

  // VLR for CRS WKT / PROJ4 description (User ID: LASF_Projection, Record ID: 2112)
  const wktPayload = `PROJCS["${crs.name}",GEOGCS["${crs.datum}"],AUTHORITY["${crs.epsg}"],PROJ4["${crs.proj4}"]]`;
  const vlrDataLen = wktPayload.length + 1;
  const vlrHeaderLen = 54;
  const publicHeaderLen = 227;
  const offsetToPointData = publicHeaderLen + vlrHeaderLen + vlrDataLen;
  const pointRecordLen = 26; // Format 2: 20 bytes core + 6 bytes RGB

  // Chunk 0: Public Header Block + VLR
  const headerBuf = new ArrayBuffer(offsetToPointData);
  const hView = new DataView(headerBuf);

  writeAscii(hView, 0, 'LASF', 4);
  hView.setUint16(4, 0, true); // File Source ID
  hView.setUint16(6, 0, true); // Global Encoding
  // Project ID GUID (bytes 8..23 = zeros)
  hView.setUint8(24, 1); // Version Major
  hView.setUint8(25, 2); // Version Minor
  writeAscii(hView, 26, 'TerraMesh Photogrammetry', 32); // System Identifier
  writeAscii(hView, 58, 'TerraMesh Workstation 1.0', 32); // Generating Software

  const now = new Date();
  const startOfYear = new Date(now.getFullYear(), 0, 0);
  const dayOfYear = Math.floor((now.getTime() - startOfYear.getTime()) / 86400000);
  hView.setUint16(90, dayOfYear, true);
  hView.setUint16(92, now.getFullYear(), true);
  hView.setUint16(94, publicHeaderLen, true); // Header Size
  hView.setUint32(96, offsetToPointData, true); // Offset to Point Data
  hView.setUint32(100, 1, true); // Number of VLRs
  hView.setUint8(104, 2); // Point Data Record Format 2 (RGB)
  hView.setUint16(105, pointRecordLen, true); // Point Data Record Length
  hView.setUint32(107, count >>> 0, true); // Number of point records (uint32 supports up to 4.29B)
  hView.setUint32(111, count >>> 0, true); // Number of points by return 1

  const scale = crs.units === 'deg' ? 1e-7 : 0.001;
  const invScale = 1 / scale;
  hView.setFloat64(131, scale, true); // X scale
  hView.setFloat64(139, scale, true); // Y scale
  hView.setFloat64(147, 0.001, true); // Z scale
  hView.setFloat64(155, minX, true); // X offset
  hView.setFloat64(163, minY, true); // Y offset
  hView.setFloat64(171, minZ, true); // Z offset

  hView.setFloat64(179, maxX, true);
  hView.setFloat64(187, minX, true);
  hView.setFloat64(195, maxY, true);
  hView.setFloat64(203, minY, true);
  hView.setFloat64(211, maxZ, true);
  hView.setFloat64(219, minZ, true);

  // VLR Header (54 bytes at offset 227)
  let hPtr = publicHeaderLen;
  hView.setUint16(hPtr, 0, true); // Reserved
  writeAscii(hView, hPtr + 2, 'LASF_Projection', 16);
  hView.setUint16(hPtr + 18, 2112, true); // OGC Coordinate System WKT
  hView.setUint16(hPtr + 20, vlrDataLen, true);
  writeAscii(hView, hPtr + 22, 'CRS Definition', 32);
  hPtr += vlrHeaderLen;
  writeAscii(hView, hPtr, wktPayload, vlrDataLen);

  // Pass 2: Stream point records in 1,000,000-point chunks (26 MB each) into Blob parts
  const CHUNK_PTS = 1_000_000;
  const parts: BlobPart[] = [headerBuf];

  let remaining = count;
  let chunkCap = Math.min(CHUNK_PTS, remaining);
  let chunkBuf = chunkCap > 0 ? new ArrayBuffer(chunkCap * pointRecordLen) : new ArrayBuffer(0);
  let cView = new DataView(chunkBuf);
  let cPtr = 0;
  let writtenInChunk = 0;

  for (let i = 0; i < totalCount; i++) {
    if (!includeDisabled && disabledMask && disabledMask[i] === 1) continue;

    const o3 = i * 3;
    const wgs = localToWGS84(
      positions[o3],
      positions[o3 + 1],
      positions[o3 + 2],
      originLat,
      originLon,
      baseElevM
    );
    const p = projectWGS84ToCRS(wgs.lat, wgs.lon, wgs.elevationM, crs, siteCal);

    const ix = Math.round((p.easting - minX) * invScale);
    const iy = Math.round((p.northing - minY) * invScale);
    const iz = Math.round((p.elevation - minZ) * 1000);

    const r = colors[o3];
    const g = colors[o3 + 1];
    const b = colors[o3 + 2];
    const intensity = Math.round(((r * 0.299 + g * 0.587 + b * 0.114) / 255) * 65535);

    cView.setInt32(cPtr, ix, true);
    cView.setInt32(cPtr + 4, iy, true);
    cView.setInt32(cPtr + 8, iz, true);
    cView.setUint16(cPtr + 12, intensity, true);
    cView.setUint8(cPtr + 14, 0x11); // Return 1 of 1
    cView.setUint8(cPtr + 15, classes[i] || 2); // ASPRS Classification
    cView.setInt8(cPtr + 16, 0); // Scan Angle
    cView.setUint8(cPtr + 17, 0); // User Data
    cView.setUint16(cPtr + 18, 1, true); // Point Source ID
    cView.setUint16(cPtr + 20, r * 257, true);
    cView.setUint16(cPtr + 22, g * 257, true);
    cView.setUint16(cPtr + 24, b * 257, true);

    cPtr += pointRecordLen;
    writtenInChunk++;
    remaining--;

    if (writtenInChunk === chunkCap) {
      parts.push(chunkBuf);
      if (remaining > 0) {
        chunkCap = Math.min(CHUNK_PTS, remaining);
        chunkBuf = new ArrayBuffer(chunkCap * pointRecordLen);
        cView = new DataView(chunkBuf);
        cPtr = 0;
        writtenInChunk = 0;
      }
    }
  }

  return new Blob(parts, { type: 'application/octet-stream' });
}
