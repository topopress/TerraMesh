import type {
  ContourLine,
  CRSDefinition,
  LocalSiteCalibration,
  TerrainDataset,
  UnitSystem,
} from '../../types/photogrammetry';
import { localToWGS84, METERS_TO_US_FT, projectWGS84ToCRS } from '../geospatial/crsDatabase';

/**
 * Generates a valid AutoCAD DXF R12 ASCII file containing true 3D POLYLINE entities
 * on separated CONTOUR_MAJOR (ACI 30 / Amber) and CONTOUR_MINOR (ACI 8 / Gray) layers,
 * with coordinates projected into the user's active State Plane / UTM / Custom CRS,
 * plus optional TEXT elevation labels along major index contours in the project's active units.
 */
export function exportContoursToDXF(
  contours: ContourLine[],
  terrain: TerrainDataset,
  crs: CRSDefinition,
  includeLabels: boolean,
  siteCal?: LocalSiteCalibration,
  unitSystem?: UnitSystem
): Blob {
  const lines: string[] = [];
  const push = (code: number, value: string | number) => {
    lines.push(String(code), String(value));
  };

  const isFeet = unitSystem ? unitSystem === 'us_ft' : crs.units === 'us-ft' || crs.units === 'ft';
  const crsIsFeet = crs.units === 'us-ft' || crs.units === 'ft';
  const elevUnitSuffix = isFeet ? ' ft' : ' m';

  // Compute projected extents for DXF HEADER
  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity,
    minZ = Infinity,
    maxZ = -Infinity;

  const projectedContours = contours.map((c) => {
    const pts = c.points.map((pt) => {
      const localY = c.elevationM - terrain.baseElevationM;
      const wgs = localToWGS84(
        pt.x,
        localY,
        pt.z,
        terrain.originLat,
        terrain.originLon,
        terrain.baseElevationM
      );
      const raw = projectWGS84ToCRS(wgs.lat, wgs.lon, wgs.elevationM, crs, siteCal);
      const elevation =
        isFeet === crsIsFeet
          ? raw.elevation
          : isFeet
            ? raw.elevation * METERS_TO_US_FT
            : raw.elevation / METERS_TO_US_FT;
      const p = { ...raw, elevation };
      if (p.easting < minX) minX = p.easting;
      if (p.easting > maxX) maxX = p.easting;
      if (p.northing < minY) minY = p.northing;
      if (p.northing > maxY) maxY = p.northing;
      if (p.elevation < minZ) minZ = p.elevation;
      if (p.elevation > maxZ) maxZ = p.elevation;
      return p;
    });
    return {
      isMajor: c.isMajor,
      elevationDisplay: isFeet ? c.elevationM * METERS_TO_US_FT : c.elevationM,
      pts,
    };
  });

  if (!Number.isFinite(minX)) {
    minX = 0;
    maxX = 100;
    minY = 0;
    maxY = 100;
    minZ = 0;
    maxZ = 10;
  }

  // 1. HEADER SECTION
  push(0, 'SECTION');
  push(2, 'HEADER');
  push(9, '$ACADVER');
  push(1, 'AC1009'); // AutoCAD R12 (universal CAD/Civil3D/QGIS compatibility)
  push(9, '$INSUNITS');
  push(70, isFeet ? 2 : 6); // 2 = Feet, 6 = Meters
  push(9, '$EXTMIN');
  push(10, minX.toFixed(4));
  push(20, minY.toFixed(4));
  push(30, minZ.toFixed(4));
  push(9, '$EXTMAX');
  push(10, maxX.toFixed(4));
  push(20, maxY.toFixed(4));
  push(30, maxZ.toFixed(4));
  push(0, 'ENDSEC');

  // 2. TABLES SECTION (Layers: CONTOUR_MAJOR, CONTOUR_MINOR, CONTOUR_LABELS)
  push(0, 'SECTION');
  push(2, 'TABLES');
  push(0, 'TABLE');
  push(2, 'LAYER');
  push(70, 3);

  const addLayer = (name: string, colorIndex: number) => {
    push(0, 'LAYER');
    push(2, name);
    push(70, 0);
    push(62, colorIndex);
    push(6, 'CONTINUOUS');
  };

  addLayer('CONTOUR_MAJOR', 30); // Amber/Orange
  addLayer('CONTOUR_MINOR', 8); // Dark Gray
  addLayer('CONTOUR_LABELS', 7); // White

  push(0, 'ENDTAB');
  push(0, 'ENDSEC');

  // 3. ENTITIES SECTION
  push(0, 'SECTION');
  push(2, 'ENTITIES');

  const labelHeight = isFeet ? 4.5 : 1.4;

  for (const contour of projectedContours) {
    if (contour.pts.length < 2) continue;
    const layer = contour.isMajor ? 'CONTOUR_MAJOR' : 'CONTOUR_MINOR';

    // 3D POLYLINE entity
    push(0, 'POLYLINE');
    push(8, layer);
    push(66, 1); // Vertices follow
    push(70, 8); // 3D polyline flag
    push(10, '0.0');
    push(20, '0.0');
    push(30, contour.pts[0].elevation.toFixed(4));

    for (const p of contour.pts) {
      push(0, 'VERTEX');
      push(8, layer);
      push(70, 32); // 3D polyline vertex
      push(10, p.easting.toFixed(4));
      push(20, p.northing.toFixed(4));
      push(30, p.elevation.toFixed(4));
    }

    push(0, 'SEQEND');
    push(8, layer);

    // Optional elevation text label at midpoint of major contours
    if (includeLabels && contour.isMajor && contour.pts.length >= 6) {
      const mid = contour.pts[Math.floor(contour.pts.length / 2)];
      push(0, 'TEXT');
      push(8, 'CONTOUR_LABELS');
      push(10, mid.easting.toFixed(4));
      push(20, mid.northing.toFixed(4));
      push(30, mid.elevation.toFixed(4));
      push(40, labelHeight.toFixed(2));
      push(1, `${contour.elevationDisplay.toFixed(1)}${elevUnitSuffix}`);
    }
  }

  push(0, 'ENDSEC');
  push(0, 'EOF');

  return new Blob([lines.join('\r\n') + '\r\n'], { type: 'application/dxf' });
}
