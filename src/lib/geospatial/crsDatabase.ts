import proj4 from 'proj4';
import type { CRSDefinition, LocalSiteCalibration } from '../../types/photogrammetry';

/**
 * Complete US State Plane Coordinate System (SPCS) generator covering ALL 50 states,
 * DC, and Puerto Rico/USVI across:
 *   - Standard NAD83 (ftUS / ft and Meters, e.g. EPSG:2284 Virginia South ftUS, EPSG:32147 m)
 *   - Standard NAD27 (ftUS, Clarke 1866, e.g. EPSG:32047 Virginia South, EPSG:26741 California I)
 *   - NAD83(2011) (ftUS and Meters, e.g. EPSG:6595 Virginia South ftUS, EPSG:6594 m)
 * Plus NAD83 / NAD27 / WGS 84 UTM Zones & Geographic CRS.
 */
interface RawSPCSZone {
  state: string;
  zone: string;
  // Standard NAD83 (1986) official codes
  nad83EpsgM: string;
  nad83EpsgFt: string;
  nad83FtUnit?: 'us-ft' | 'ft'; // defaults to 'us-ft'; AZ, MI, MT, ND, OR, SC use International Feet ('ft')
  // Standard NAD27 official code (US Survey Feet)
  nad27Epsg?: string;
  nad27X0Ft?: number; // NAD27 false easting in US Survey Feet (defaults: 2,000,000 ft for LCC, 500,000 ft for TM)
  nad27Y0Ft?: number; // NAD27 false northing in US Survey Feet (defaults to 0)
  // NAD83(2011) official codes
  nad83_2011EpsgM: number;
  nad83_2011EpsgFt: number;
  // Projection parameters (without +x_0 / +y_0 / +ellps / +units)
  proj: string;
  x0M: number;
  y0M: number;
}

const US_FT_TO_METERS = 1200 / 3937;

const RAW_SPCS_ZONES: RawSPCSZone[] = [
  // Alabama
  { state: 'Alabama', zone: 'East', nad83EpsgM: 'EPSG:26929', nad83EpsgFt: 'ESRI:102629', nad27Epsg: 'EPSG:26729', nad27X0Ft: 500000, nad83_2011EpsgM: 6355, nad83_2011EpsgFt: 6356, proj: '+proj=tmerc +lat_0=30.5 +lon_0=-85.8333333333333 +k=0.99996', x0M: 200000, y0M: 0 },
  { state: 'Alabama', zone: 'West', nad83EpsgM: 'EPSG:26930', nad83EpsgFt: 'ESRI:102630', nad27Epsg: 'EPSG:26730', nad27X0Ft: 500000, nad83_2011EpsgM: 6357, nad83_2011EpsgFt: 6358, proj: '+proj=tmerc +lat_0=30 +lon_0=-87.5 +k=0.999933333', x0M: 600000, y0M: 0 },
  // Alaska
  { state: 'Alaska', zone: 'Zone 1', nad83EpsgM: 'EPSG:26931', nad83EpsgFt: 'ESRI:102631', nad27Epsg: 'EPSG:26731', nad27X0Ft: 1640416.6667, nad83_2011EpsgM: 6394, nad83_2011EpsgFt: 6395, proj: '+proj=omerc +lat_0=57 +lonc=-133.666666666667 +alpha=323.130102361111 +gamma=323.130102361111 +k=0.9999', x0M: 5000000, y0M: -5000000 },
  { state: 'Alaska', zone: 'Zone 2', nad83EpsgM: 'EPSG:26932', nad83EpsgFt: 'ESRI:102632', nad27Epsg: 'EPSG:26732', nad27X0Ft: 500000, nad83_2011EpsgM: 6396, nad83_2011EpsgFt: 6397, proj: '+proj=tmerc +lat_0=54 +lon_0=-142 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 3', nad83EpsgM: 'EPSG:26933', nad83EpsgFt: 'ESRI:102633', nad27Epsg: 'EPSG:26733', nad27X0Ft: 500000, nad83_2011EpsgM: 6398, nad83_2011EpsgFt: 6399, proj: '+proj=tmerc +lat_0=54 +lon_0=-146 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 4', nad83EpsgM: 'EPSG:26934', nad83EpsgFt: 'ESRI:102634', nad27Epsg: 'EPSG:26734', nad27X0Ft: 500000, nad83_2011EpsgM: 6400, nad83_2011EpsgFt: 6401, proj: '+proj=tmerc +lat_0=54 +lon_0=-150 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 5', nad83EpsgM: 'EPSG:26935', nad83EpsgFt: 'ESRI:102635', nad27Epsg: 'EPSG:26735', nad27X0Ft: 500000, nad83_2011EpsgM: 6402, nad83_2011EpsgFt: 6403, proj: '+proj=tmerc +lat_0=54 +lon_0=-154 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 6', nad83EpsgM: 'EPSG:26936', nad83EpsgFt: 'ESRI:102636', nad27Epsg: 'EPSG:26736', nad27X0Ft: 500000, nad83_2011EpsgM: 6404, nad83_2011EpsgFt: 6405, proj: '+proj=tmerc +lat_0=54 +lon_0=-158 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 7', nad83EpsgM: 'EPSG:26937', nad83EpsgFt: 'ESRI:102637', nad27Epsg: 'EPSG:26737', nad27X0Ft: 700000, nad83_2011EpsgM: 6406, nad83_2011EpsgFt: 6407, proj: '+proj=tmerc +lat_0=54 +lon_0=-162 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 8', nad83EpsgM: 'EPSG:26938', nad83EpsgFt: 'ESRI:102638', nad27Epsg: 'EPSG:26738', nad27X0Ft: 500000, nad83_2011EpsgM: 6408, nad83_2011EpsgFt: 6409, proj: '+proj=tmerc +lat_0=54 +lon_0=-166 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 9', nad83EpsgM: 'EPSG:26939', nad83EpsgFt: 'ESRI:102639', nad27Epsg: 'EPSG:26739', nad27X0Ft: 600000, nad83_2011EpsgM: 6410, nad83_2011EpsgFt: 6411, proj: '+proj=tmerc +lat_0=54 +lon_0=-170 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 10', nad83EpsgM: 'EPSG:26940', nad83EpsgFt: 'ESRI:102640', nad27Epsg: 'EPSG:26740', nad27X0Ft: 3000000, nad83_2011EpsgM: 6412, nad83_2011EpsgFt: 6413, proj: '+proj=lcc +lat_1=53.8333333333333 +lat_2=51.8333333333333 +lat_0=51 +lon_0=-176', x0M: 1000000, y0M: 0 },
  // Arizona
  { state: 'Arizona', zone: 'East', nad83EpsgM: 'EPSG:26948', nad83EpsgFt: 'EPSG:2222', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:26748', nad27X0Ft: 500000, nad83_2011EpsgM: 6405, nad83_2011EpsgFt: 6406, proj: '+proj=tmerc +lat_0=31 +lon_0=-110.166666666667 +k=0.9999', x0M: 213360, y0M: 0 },
  { state: 'Arizona', zone: 'Central', nad83EpsgM: 'EPSG:26949', nad83EpsgFt: 'EPSG:2223', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:26749', nad27X0Ft: 500000, nad83_2011EpsgM: 6407, nad83_2011EpsgFt: 6408, proj: '+proj=tmerc +lat_0=31 +lon_0=-111.916666666667 +k=0.9999', x0M: 213360, y0M: 0 },
  { state: 'Arizona', zone: 'West', nad83EpsgM: 'EPSG:26950', nad83EpsgFt: 'EPSG:2224', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:26750', nad27X0Ft: 500000, nad83_2011EpsgM: 6409, nad83_2011EpsgFt: 6410, proj: '+proj=tmerc +lat_0=31 +lon_0=-113.75 +k=0.999933333', x0M: 213360, y0M: 0 },
  // Arkansas
  { state: 'Arkansas', zone: 'North', nad83EpsgM: 'EPSG:26951', nad83EpsgFt: 'EPSG:3433', nad27Epsg: 'EPSG:26751', nad27X0Ft: 2000000, nad83_2011EpsgM: 6411, nad83_2011EpsgFt: 6412, proj: '+proj=lcc +lat_1=36.2333333333333 +lat_2=34.9333333333333 +lat_0=34.3333333333333 +lon_0=-92', x0M: 400000, y0M: 0 },
  { state: 'Arkansas', zone: 'South', nad83EpsgM: 'EPSG:26952', nad83EpsgFt: 'EPSG:3434', nad27Epsg: 'EPSG:26752', nad27X0Ft: 2000000, nad83_2011EpsgM: 6413, nad83_2011EpsgFt: 6414, proj: '+proj=lcc +lat_1=34.7666666666667 +lat_2=33.3 +lat_0=32.6666666666667 +lon_0=-92', x0M: 400000, y0M: 400000 },
  // California
  { state: 'California', zone: 'Zone 1', nad83EpsgM: 'EPSG:26941', nad83EpsgFt: 'EPSG:2225', nad27Epsg: 'EPSG:26741', nad27X0Ft: 2000000, nad83_2011EpsgM: 6415, nad83_2011EpsgFt: 6416, proj: '+proj=lcc +lat_1=41.6666666666667 +lat_2=40 +lat_0=39.3333333333333 +lon_0=-122', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 2', nad83EpsgM: 'EPSG:26942', nad83EpsgFt: 'EPSG:2226', nad27Epsg: 'EPSG:26742', nad27X0Ft: 2000000, nad83_2011EpsgM: 6417, nad83_2011EpsgFt: 6418, proj: '+proj=lcc +lat_1=39.8333333333333 +lat_2=38.3333333333333 +lat_0=37.6666666666667 +lon_0=-122', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 3', nad83EpsgM: 'EPSG:26943', nad83EpsgFt: 'EPSG:2227', nad27Epsg: 'EPSG:26743', nad27X0Ft: 2000000, nad83_2011EpsgM: 6419, nad83_2011EpsgFt: 6420, proj: '+proj=lcc +lat_1=38.4333333333333 +lat_2=37.0666666666667 +lat_0=36.5 +lon_0=-120.5', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 4', nad83EpsgM: 'EPSG:26944', nad83EpsgFt: 'EPSG:2228', nad27Epsg: 'EPSG:26744', nad27X0Ft: 2000000, nad83_2011EpsgM: 6421, nad83_2011EpsgFt: 6422, proj: '+proj=lcc +lat_1=37.25 +lat_2=36 +lat_0=35.3333333333333 +lon_0=-119', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 5', nad83EpsgM: 'EPSG:26945', nad83EpsgFt: 'EPSG:2229', nad27Epsg: 'EPSG:26745', nad27X0Ft: 2000000, nad83_2011EpsgM: 6423, nad83_2011EpsgFt: 6424, proj: '+proj=lcc +lat_1=35.4666666666667 +lat_2=34.0333333333333 +lat_0=33.5 +lon_0=-118', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 6', nad83EpsgM: 'EPSG:26946', nad83EpsgFt: 'EPSG:2230', nad27Epsg: 'EPSG:26746', nad27X0Ft: 2000000, nad83_2011EpsgM: 6425, nad83_2011EpsgFt: 6426, proj: '+proj=lcc +lat_1=33.8833333333333 +lat_2=32.7833333333333 +lat_0=32.1666666666667 +lon_0=-116.25', x0M: 2000000, y0M: 500000 },
  // Colorado
  { state: 'Colorado', zone: 'North', nad83EpsgM: 'EPSG:26953', nad83EpsgFt: 'EPSG:2231', nad27Epsg: 'EPSG:26753', nad27X0Ft: 2000000, nad83_2011EpsgM: 6427, nad83_2011EpsgFt: 6428, proj: '+proj=lcc +lat_1=40.7833333333333 +lat_2=39.7166666666667 +lat_0=39.3333333333333 +lon_0=-105.5', x0M: 914401.8289, y0M: 304800.6096 },
  { state: 'Colorado', zone: 'Central', nad83EpsgM: 'EPSG:26954', nad83EpsgFt: 'EPSG:2232', nad27Epsg: 'EPSG:26754', nad27X0Ft: 2000000, nad83_2011EpsgM: 6429, nad83_2011EpsgFt: 6430, proj: '+proj=lcc +lat_1=39.75 +lat_2=38.45 +lat_0=37.8333333333333 +lon_0=-105.5', x0M: 914401.8289, y0M: 304800.6096 },
  { state: 'Colorado', zone: 'South', nad83EpsgM: 'EPSG:26955', nad83EpsgFt: 'EPSG:2233', nad27Epsg: 'EPSG:26755', nad27X0Ft: 2000000, nad83_2011EpsgM: 6431, nad83_2011EpsgFt: 6432, proj: '+proj=lcc +lat_1=38.4333333333333 +lat_2=37.2333333333333 +lat_0=36.6666666666667 +lon_0=-105.5', x0M: 914401.8289, y0M: 304800.6096 },
  // Connecticut
  { state: 'Connecticut', zone: 'Statewide', nad83EpsgM: 'EPSG:26956', nad83EpsgFt: 'EPSG:2234', nad27Epsg: 'EPSG:26756', nad27X0Ft: 600000, nad83_2011EpsgM: 6433, nad83_2011EpsgFt: 6434, proj: '+proj=lcc +lat_1=41.8666666666667 +lat_2=41.2 +lat_0=40.8333333333333 +lon_0=-72.75', x0M: 304800.6096, y0M: 152400.3048 },
  // Delaware
  { state: 'Delaware', zone: 'Statewide', nad83EpsgM: 'EPSG:26957', nad83EpsgFt: 'EPSG:2235', nad27Epsg: 'EPSG:26757', nad27X0Ft: 500000, nad83_2011EpsgM: 6435, nad83_2011EpsgFt: 6436, proj: '+proj=tmerc +lat_0=38 +lon_0=-75.4166666666667 +k=0.999995', x0M: 200000, y0M: 0 },
  // Florida
  { state: 'Florida', zone: 'East', nad83EpsgM: 'EPSG:26958', nad83EpsgFt: 'EPSG:2236', nad27Epsg: 'EPSG:26758', nad27X0Ft: 500000, nad83_2011EpsgM: 6437, nad83_2011EpsgFt: 6438, proj: '+proj=tmerc +lat_0=24.3333333333333 +lon_0=-81 +k=0.999941177', x0M: 200000, y0M: 0 },
  { state: 'Florida', zone: 'West', nad83EpsgM: 'EPSG:26959', nad83EpsgFt: 'EPSG:2237', nad27Epsg: 'EPSG:26759', nad27X0Ft: 500000, nad83_2011EpsgM: 6441, nad83_2011EpsgFt: 6442, proj: '+proj=tmerc +lat_0=24.3333333333333 +lon_0=-82 +k=0.999941177', x0M: 200000, y0M: 0 },
  { state: 'Florida', zone: 'North', nad83EpsgM: 'EPSG:26960', nad83EpsgFt: 'EPSG:2238', nad27Epsg: 'EPSG:26760', nad27X0Ft: 2000000, nad83_2011EpsgM: 6439, nad83_2011EpsgFt: 6440, proj: '+proj=lcc +lat_1=30.75 +lat_2=29.5833333333333 +lat_0=29 +lon_0=-84.5', x0M: 600000, y0M: 0 },
  // Georgia
  { state: 'Georgia', zone: 'East', nad83EpsgM: 'EPSG:26966', nad83EpsgFt: 'EPSG:2239', nad27Epsg: 'EPSG:26766', nad27X0Ft: 500000, nad83_2011EpsgM: 6444, nad83_2011EpsgFt: 6445, proj: '+proj=tmerc +lat_0=30 +lon_0=-82.1666666666667 +k=0.9999', x0M: 200000, y0M: 0 },
  { state: 'Georgia', zone: 'West', nad83EpsgM: 'EPSG:26967', nad83EpsgFt: 'EPSG:2240', nad27Epsg: 'EPSG:26767', nad27X0Ft: 500000, nad83_2011EpsgM: 6446, nad83_2011EpsgFt: 6447, proj: '+proj=tmerc +lat_0=30 +lon_0=-84.1666666666667 +k=0.9999', x0M: 700000, y0M: 0 },
  // Hawaii
  { state: 'Hawaii', zone: 'Zone 1', nad83EpsgM: 'EPSG:26961', nad83EpsgFt: 'ESRI:102661', nad27Epsg: 'EPSG:26761', nad27X0Ft: 500000, nad83_2011EpsgM: 6628, nad83_2011EpsgFt: 6633, proj: '+proj=tmerc +lat_0=18.8333333333333 +lon_0=-155.5 +k=0.999966667', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 2', nad83EpsgM: 'EPSG:26962', nad83EpsgFt: 'ESRI:102662', nad27Epsg: 'EPSG:26762', nad27X0Ft: 500000, nad83_2011EpsgM: 6629, nad83_2011EpsgFt: 6634, proj: '+proj=tmerc +lat_0=20.3333333333333 +lon_0=-156.666666666667 +k=0.999966667', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 3', nad83EpsgM: 'EPSG:26963', nad83EpsgFt: 'EPSG:3759', nad27Epsg: 'EPSG:26763', nad27X0Ft: 500000, nad83_2011EpsgM: 6630, nad83_2011EpsgFt: 6635, proj: '+proj=tmerc +lat_0=21.1666666666667 +lon_0=-158 +k=0.99999', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 4', nad83EpsgM: 'EPSG:26964', nad83EpsgFt: 'ESRI:102664', nad27Epsg: 'EPSG:26764', nad27X0Ft: 500000, nad83_2011EpsgM: 6631, nad83_2011EpsgFt: 6636, proj: '+proj=tmerc +lat_0=21.8333333333333 +lon_0=-159.5 +k=0.99999', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 5', nad83EpsgM: 'EPSG:26965', nad83EpsgFt: 'ESRI:102665', nad27Epsg: 'EPSG:26765', nad27X0Ft: 500000, nad83_2011EpsgM: 6632, nad83_2011EpsgFt: 6637, proj: '+proj=tmerc +lat_0=21.6666666666667 +lon_0=-160.166666666667 +k=1', x0M: 500000, y0M: 0 },
  // Idaho
  { state: 'Idaho', zone: 'East', nad83EpsgM: 'EPSG:26968', nad83EpsgFt: 'EPSG:2241', nad27Epsg: 'EPSG:26768', nad27X0Ft: 500000, nad83_2011EpsgM: 6448, nad83_2011EpsgFt: 6449, proj: '+proj=tmerc +lat_0=41.6666666666667 +lon_0=-112.166666666667 +k=0.999947368', x0M: 200000, y0M: 0 },
  { state: 'Idaho', zone: 'Central', nad83EpsgM: 'EPSG:26969', nad83EpsgFt: 'EPSG:2242', nad27Epsg: 'EPSG:26769', nad27X0Ft: 500000, nad83_2011EpsgM: 6450, nad83_2011EpsgFt: 6451, proj: '+proj=tmerc +lat_0=41.6666666666667 +lon_0=-114 +k=0.999947368', x0M: 500000, y0M: 0 },
  { state: 'Idaho', zone: 'West', nad83EpsgM: 'EPSG:26970', nad83EpsgFt: 'EPSG:2243', nad27Epsg: 'EPSG:26770', nad27X0Ft: 500000, nad83_2011EpsgM: 6452, nad83_2011EpsgFt: 6453, proj: '+proj=tmerc +lat_0=41.6666666666667 +lon_0=-115.75 +k=0.999933333', x0M: 800000, y0M: 0 },
  // Illinois
  { state: 'Illinois', zone: 'East', nad83EpsgM: 'EPSG:26971', nad83EpsgFt: 'EPSG:3435', nad27Epsg: 'EPSG:26771', nad27X0Ft: 500000, nad83_2011EpsgM: 6454, nad83_2011EpsgFt: 6455, proj: '+proj=tmerc +lat_0=36.6666666666667 +lon_0=-88.3333333333333 +k=0.999975', x0M: 300000, y0M: 0 },
  { state: 'Illinois', zone: 'West', nad83EpsgM: 'EPSG:26972', nad83EpsgFt: 'EPSG:3436', nad27Epsg: 'EPSG:26772', nad27X0Ft: 500000, nad83_2011EpsgM: 6456, nad83_2011EpsgFt: 6457, proj: '+proj=tmerc +lat_0=36.6666666666667 +lon_0=-90.1666666666667 +k=0.999941177', x0M: 700000, y0M: 0 },
  // Indiana
  { state: 'Indiana', zone: 'East', nad83EpsgM: 'EPSG:26973', nad83EpsgFt: 'EPSG:2965', nad27Epsg: 'EPSG:26773', nad27X0Ft: 500000, nad83_2011EpsgM: 6458, nad83_2011EpsgFt: 6459, proj: '+proj=tmerc +lat_0=37.5 +lon_0=-85.6666666666667 +k=0.999966667', x0M: 100000, y0M: 250000 },
  { state: 'Indiana', zone: 'West', nad83EpsgM: 'EPSG:26974', nad83EpsgFt: 'EPSG:2966', nad27Epsg: 'EPSG:26774', nad27X0Ft: 500000, nad83_2011EpsgM: 6460, nad83_2011EpsgFt: 6461, proj: '+proj=tmerc +lat_0=37.5 +lon_0=-87.0833333333333 +k=0.999966667', x0M: 900000, y0M: 250000 },
  // Iowa
  { state: 'Iowa', zone: 'North', nad83EpsgM: 'EPSG:26975', nad83EpsgFt: 'EPSG:3417', nad27Epsg: 'EPSG:26775', nad27X0Ft: 2000000, nad83_2011EpsgM: 6462, nad83_2011EpsgFt: 6463, proj: '+proj=lcc +lat_1=43.2666666666667 +lat_2=42.0666666666667 +lat_0=41.5 +lon_0=-93.5', x0M: 1500000, y0M: 1000000 },
  { state: 'Iowa', zone: 'South', nad83EpsgM: 'EPSG:26976', nad83EpsgFt: 'EPSG:3418', nad27Epsg: 'EPSG:26776', nad27X0Ft: 2000000, nad83_2011EpsgM: 6464, nad83_2011EpsgFt: 6465, proj: '+proj=lcc +lat_1=41.7833333333333 +lat_2=40.6166666666667 +lat_0=40 +lon_0=-93.5', x0M: 500000, y0M: 0 },
  // Kansas
  { state: 'Kansas', zone: 'North', nad83EpsgM: 'EPSG:26977', nad83EpsgFt: 'EPSG:3419', nad27Epsg: 'EPSG:26777', nad27X0Ft: 2000000, nad83_2011EpsgM: 6466, nad83_2011EpsgFt: 6467, proj: '+proj=lcc +lat_1=39.7833333333333 +lat_2=38.7166666666667 +lat_0=38.3333333333333 +lon_0=-98', x0M: 400000, y0M: 0 },
  { state: 'Kansas', zone: 'South', nad83EpsgM: 'EPSG:26978', nad83EpsgFt: 'EPSG:3420', nad27Epsg: 'EPSG:26778', nad27X0Ft: 2000000, nad83_2011EpsgM: 6468, nad83_2011EpsgFt: 6469, proj: '+proj=lcc +lat_1=38.5666666666667 +lat_2=37.2666666666667 +lat_0=36.6666666666667 +lon_0=-98.5', x0M: 400000, y0M: 400000 },
  // Kentucky
  { state: 'Kentucky', zone: 'Single Zone', nad83EpsgM: 'EPSG:3088', nad83EpsgFt: 'EPSG:3089', nad83_2011EpsgM: 6470, nad83_2011EpsgFt: 6471, proj: '+proj=lcc +lat_1=37.0833333333333 +lat_2=38.6666666666667 +lat_0=36.3333333333333 +lon_0=-85.75', x0M: 1500000, y0M: 1000000 },
  { state: 'Kentucky', zone: 'North', nad83EpsgM: 'EPSG:26979', nad83EpsgFt: 'EPSG:2246', nad27Epsg: 'EPSG:26779', nad27X0Ft: 2000000, nad83_2011EpsgM: 6472, nad83_2011EpsgFt: 6473, proj: '+proj=lcc +lat_1=37.9666666666667 +lat_2=38.9666666666667 +lat_0=37.5 +lon_0=-84.25', x0M: 500000, y0M: 0 },
  { state: 'Kentucky', zone: 'South', nad83EpsgM: 'EPSG:26980', nad83EpsgFt: 'EPSG:2247', nad27Epsg: 'EPSG:26780', nad27X0Ft: 2000000, nad83_2011EpsgM: 6474, nad83_2011EpsgFt: 6475, proj: '+proj=lcc +lat_1=36.7333333333333 +lat_2=37.9333333333333 +lat_0=36.3333333333333 +lon_0=-85.75', x0M: 500000, y0M: 500000 },
  // Louisiana
  { state: 'Louisiana', zone: 'North', nad83EpsgM: 'EPSG:26981', nad83EpsgFt: 'EPSG:3451', nad27Epsg: 'EPSG:26781', nad27X0Ft: 2000000, nad83_2011EpsgM: 6476, nad83_2011EpsgFt: 6477, proj: '+proj=lcc +lat_1=32.6666666666667 +lat_2=31.1666666666667 +lat_0=30.5 +lon_0=-92.5', x0M: 1000000, y0M: 0 },
  { state: 'Louisiana', zone: 'South', nad83EpsgM: 'EPSG:26982', nad83EpsgFt: 'EPSG:3452', nad27Epsg: 'EPSG:26782', nad27X0Ft: 2000000, nad83_2011EpsgM: 6478, nad83_2011EpsgFt: 6479, proj: '+proj=lcc +lat_1=30.7 +lat_2=29.3 +lat_0=28.5 +lon_0=-91.3333333333333', x0M: 1000000, y0M: 0 },
  // Maine
  { state: 'Maine', zone: 'East', nad83EpsgM: 'EPSG:26983', nad83EpsgFt: 'EPSG:26847', nad27Epsg: 'EPSG:26783', nad27X0Ft: 500000, nad83_2011EpsgM: 6483, nad83_2011EpsgFt: 6484, proj: '+proj=tmerc +lat_0=43.6666666666667 +lon_0=-68.5 +k=0.9999', x0M: 300000, y0M: 0 },
  { state: 'Maine', zone: 'West', nad83EpsgM: 'EPSG:26984', nad83EpsgFt: 'EPSG:26848', nad27Epsg: 'EPSG:26784', nad27X0Ft: 500000, nad83_2011EpsgM: 6485, nad83_2011EpsgFt: 6486, proj: '+proj=tmerc +lat_0=42.8333333333333 +lon_0=-70.1666666666667 +k=0.999966667', x0M: 900000, y0M: 0 },
  // Maryland & DC
  { state: 'Maryland', zone: 'Statewide (incl. DC)', nad83EpsgM: 'EPSG:26985', nad83EpsgFt: 'EPSG:2248', nad27Epsg: 'EPSG:26785', nad27X0Ft: 800000, nad83_2011EpsgM: 6487, nad83_2011EpsgFt: 6488, proj: '+proj=lcc +lat_1=39.45 +lat_2=38.3 +lat_0=37.6666666666667 +lon_0=-77', x0M: 400000, y0M: 0 },
  // Massachusetts
  { state: 'Massachusetts', zone: 'Mainland', nad83EpsgM: 'EPSG:26986', nad83EpsgFt: 'EPSG:2249', nad27Epsg: 'EPSG:26786', nad27X0Ft: 600000, nad83_2011EpsgM: 6491, nad83_2011EpsgFt: 6492, proj: '+proj=lcc +lat_1=42.6833333333333 +lat_2=41.7166666666667 +lat_0=41 +lon_0=-71.5', x0M: 200000, y0M: 750000 },
  { state: 'Massachusetts', zone: 'Island', nad83EpsgM: 'EPSG:26987', nad83EpsgFt: 'EPSG:2250', nad27Epsg: 'EPSG:26787', nad27X0Ft: 200000, nad83_2011EpsgM: 6489, nad83_2011EpsgFt: 6490, proj: '+proj=lcc +lat_1=41.4833333333333 +lat_2=41.2833333333333 +lat_0=41 +lon_0=-70.5', x0M: 500000, y0M: 0 },
  // Michigan
  { state: 'Michigan', zone: 'North', nad83EpsgM: 'EPSG:26988', nad83EpsgFt: 'EPSG:2251', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:26788', nad27X0Ft: 2000000, nad83_2011EpsgM: 6494, nad83_2011EpsgFt: 6495, proj: '+proj=lcc +lat_1=47.0833333333333 +lat_2=45.4833333333333 +lat_0=44.7833333333333 +lon_0=-87', x0M: 8000000, y0M: 0 },
  { state: 'Michigan', zone: 'Central', nad83EpsgM: 'EPSG:26989', nad83EpsgFt: 'EPSG:2252', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:26789', nad27X0Ft: 2000000, nad83_2011EpsgM: 6496, nad83_2011EpsgFt: 6497, proj: '+proj=lcc +lat_1=45.7 +lat_2=44.1833333333333 +lat_0=43.3166666666667 +lon_0=-84.3666666666667', x0M: 6000000, y0M: 0 },
  { state: 'Michigan', zone: 'South', nad83EpsgM: 'EPSG:26990', nad83EpsgFt: 'EPSG:2253', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:26790', nad27X0Ft: 2000000, nad83_2011EpsgM: 6498, nad83_2011EpsgFt: 6499, proj: '+proj=lcc +lat_1=43.6666666666667 +lat_2=42.1 +lat_0=41.5 +lon_0=-84.3666666666667', x0M: 4000000, y0M: 0 },
  // Minnesota
  { state: 'Minnesota', zone: 'North', nad83EpsgM: 'EPSG:26991', nad83EpsgFt: 'EPSG:26849', nad27Epsg: 'EPSG:26791', nad27X0Ft: 2000000, nad83_2011EpsgM: 6500, nad83_2011EpsgFt: 6501, proj: '+proj=lcc +lat_1=48.6333333333333 +lat_2=47.0333333333333 +lat_0=46.5 +lon_0=-93.1', x0M: 800000, y0M: 100000 },
  { state: 'Minnesota', zone: 'Central', nad83EpsgM: 'EPSG:26992', nad83EpsgFt: 'EPSG:26850', nad27Epsg: 'EPSG:26792', nad27X0Ft: 2000000, nad83_2011EpsgM: 6502, nad83_2011EpsgFt: 6503, proj: '+proj=lcc +lat_1=47.05 +lat_2=45.6166666666667 +lat_0=45 +lon_0=-94.25', x0M: 800000, y0M: 100000 },
  { state: 'Minnesota', zone: 'South', nad83EpsgM: 'EPSG:26993', nad83EpsgFt: 'EPSG:26851', nad27Epsg: 'EPSG:26793', nad27X0Ft: 2000000, nad83_2011EpsgM: 6504, nad83_2011EpsgFt: 6505, proj: '+proj=lcc +lat_1=45.2166666666667 +lat_2=43.7833333333333 +lat_0=43 +lon_0=-94', x0M: 800000, y0M: 100000 },
  // Mississippi
  { state: 'Mississippi', zone: 'East', nad83EpsgM: 'EPSG:26994', nad83EpsgFt: 'EPSG:2254', nad27Epsg: 'EPSG:26794', nad27X0Ft: 500000, nad83_2011EpsgM: 6506, nad83_2011EpsgFt: 6507, proj: '+proj=tmerc +lat_0=29.5 +lon_0=-88.8333333333333 +k=0.99995', x0M: 300000, y0M: 0 },
  { state: 'Mississippi', zone: 'West', nad83EpsgM: 'EPSG:26995', nad83EpsgFt: 'EPSG:2255', nad27Epsg: 'EPSG:26795', nad27X0Ft: 500000, nad83_2011EpsgM: 6508, nad83_2011EpsgFt: 6509, proj: '+proj=tmerc +lat_0=29.5 +lon_0=-90.3333333333333 +k=0.99995', x0M: 700000, y0M: 0 },
  // Missouri
  { state: 'Missouri', zone: 'East', nad83EpsgM: 'EPSG:26996', nad83EpsgFt: 'ESRI:102696', nad27Epsg: 'EPSG:26796', nad27X0Ft: 500000, nad83_2011EpsgM: 6510, nad83_2011EpsgFt: 6511, proj: '+proj=tmerc +lat_0=35.8333333333333 +lon_0=-90.5 +k=0.999933333', x0M: 250000, y0M: 0 },
  { state: 'Missouri', zone: 'Central', nad83EpsgM: 'EPSG:26997', nad83EpsgFt: 'ESRI:102697', nad27Epsg: 'EPSG:26797', nad27X0Ft: 500000, nad83_2011EpsgM: 6512, nad83_2011EpsgFt: 6513, proj: '+proj=tmerc +lat_0=35.8333333333333 +lon_0=-92.5 +k=0.999933333', x0M: 500000, y0M: 0 },
  { state: 'Missouri', zone: 'West', nad83EpsgM: 'EPSG:26998', nad83EpsgFt: 'ESRI:102698', nad27Epsg: 'EPSG:26798', nad27X0Ft: 500000, nad83_2011EpsgM: 6514, nad83_2011EpsgFt: 6515, proj: '+proj=tmerc +lat_0=36.1666666666667 +lon_0=-94.5 +k=0.999941177', x0M: 850000, y0M: 0 },
  // Montana
  { state: 'Montana', zone: 'Statewide', nad83EpsgM: 'EPSG:32100', nad83EpsgFt: 'EPSG:2256', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:32002', nad27X0Ft: 2000000, nad83_2011EpsgM: 6514, nad83_2011EpsgFt: 6515, proj: '+proj=lcc +lat_1=49 +lat_2=45 +lat_0=44.25 +lon_0=-109.5', x0M: 600000, y0M: 0 },
  // Nebraska
  { state: 'Nebraska', zone: 'Statewide', nad83EpsgM: 'EPSG:32104', nad83EpsgFt: 'EPSG:26852', nad27Epsg: 'EPSG:32006', nad27X0Ft: 2000000, nad83_2011EpsgM: 6516, nad83_2011EpsgFt: 6517, proj: '+proj=lcc +lat_1=43 +lat_2=40 +lat_0=39.8333333333333 +lon_0=-100', x0M: 500000, y0M: 0 },
  // Nevada
  { state: 'Nevada', zone: 'East', nad83EpsgM: 'EPSG:32107', nad83EpsgFt: 'EPSG:3421', nad27Epsg: 'EPSG:32007', nad27X0Ft: 500000, nad83_2011EpsgM: 6518, nad83_2011EpsgFt: 6519, proj: '+proj=tmerc +lat_0=34.75 +lon_0=-115.583333333333 +k=0.9999', x0M: 200000, y0M: 8000000 },
  { state: 'Nevada', zone: 'Central', nad83EpsgM: 'EPSG:32108', nad83EpsgFt: 'EPSG:3422', nad27Epsg: 'EPSG:32008', nad27X0Ft: 500000, nad83_2011EpsgM: 6520, nad83_2011EpsgFt: 6521, proj: '+proj=tmerc +lat_0=34.75 +lon_0=-116.666666666667 +k=0.9999', x0M: 500000, y0M: 6000000 },
  { state: 'Nevada', zone: 'West', nad83EpsgM: 'EPSG:32109', nad83EpsgFt: 'EPSG:3423', nad27Epsg: 'EPSG:32009', nad27X0Ft: 500000, nad83_2011EpsgM: 6522, nad83_2011EpsgFt: 6523, proj: '+proj=tmerc +lat_0=34.75 +lon_0=-118.583333333333 +k=0.9999', x0M: 800000, y0M: 4000000 },
  // New Hampshire
  { state: 'New Hampshire', zone: 'Statewide', nad83EpsgM: 'EPSG:32110', nad83EpsgFt: 'EPSG:3437', nad27Epsg: 'EPSG:32010', nad27X0Ft: 500000, nad83_2011EpsgM: 6524, nad83_2011EpsgFt: 6525, proj: '+proj=tmerc +lat_0=42.5 +lon_0=-71.6666666666667 +k=0.999966667', x0M: 300000, y0M: 0 },
  // New Jersey
  { state: 'New Jersey', zone: 'Statewide', nad83EpsgM: 'EPSG:32111', nad83EpsgFt: 'EPSG:3424', nad27Epsg: 'EPSG:32011', nad27X0Ft: 2000000, nad83_2011EpsgM: 6526, nad83_2011EpsgFt: 6527, proj: '+proj=tmerc +lat_0=38.8333333333333 +lon_0=-74.5 +k=0.9999', x0M: 150000, y0M: 0 },
  // New Mexico
  { state: 'New Mexico', zone: 'East', nad83EpsgM: 'EPSG:32112', nad83EpsgFt: 'EPSG:2257', nad27Epsg: 'EPSG:32012', nad27X0Ft: 500000, nad83_2011EpsgM: 6528, nad83_2011EpsgFt: 6529, proj: '+proj=tmerc +lat_0=31 +lon_0=-104.333333333333 +k=0.999909091', x0M: 165000, y0M: 0 },
  { state: 'New Mexico', zone: 'Central', nad83EpsgM: 'EPSG:32113', nad83EpsgFt: 'EPSG:2258', nad27Epsg: 'EPSG:32013', nad27X0Ft: 500000, nad83_2011EpsgM: 6530, nad83_2011EpsgFt: 6531, proj: '+proj=tmerc +lat_0=31 +lon_0=-106.25 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'New Mexico', zone: 'West', nad83EpsgM: 'EPSG:32114', nad83EpsgFt: 'EPSG:2259', nad27Epsg: 'EPSG:32014', nad27X0Ft: 500000, nad83_2011EpsgM: 6532, nad83_2011EpsgFt: 6533, proj: '+proj=tmerc +lat_0=31 +lon_0=-107.833333333333 +k=0.999916667', x0M: 830000, y0M: 0 },
  // New York
  { state: 'New York', zone: 'East', nad83EpsgM: 'EPSG:32115', nad83EpsgFt: 'EPSG:2260', nad27Epsg: 'EPSG:32015', nad27X0Ft: 500000, nad83_2011EpsgM: 6534, nad83_2011EpsgFt: 6535, proj: '+proj=tmerc +lat_0=38.8333333333333 +lon_0=-74.5 +k=0.9999', x0M: 150000, y0M: 0 },
  { state: 'New York', zone: 'Central', nad83EpsgM: 'EPSG:32116', nad83EpsgFt: 'EPSG:2261', nad27Epsg: 'EPSG:32016', nad27X0Ft: 500000, nad83_2011EpsgM: 6536, nad83_2011EpsgFt: 6537, proj: '+proj=tmerc +lat_0=40 +lon_0=-76.5833333333333 +k=0.9999375', x0M: 250000, y0M: 0 },
  { state: 'New York', zone: 'West', nad83EpsgM: 'EPSG:32117', nad83EpsgFt: 'EPSG:2262', nad27Epsg: 'EPSG:32017', nad27X0Ft: 500000, nad83_2011EpsgM: 6538, nad83_2011EpsgFt: 6539, proj: '+proj=tmerc +lat_0=40 +lon_0=-78.5833333333333 +k=0.9999375', x0M: 350000, y0M: 0 },
  { state: 'New York', zone: 'Long Island', nad83EpsgM: 'EPSG:32118', nad83EpsgFt: 'EPSG:2263', nad27Epsg: 'EPSG:32018', nad27X0Ft: 2000000, nad83_2011EpsgM: 6538, nad83_2011EpsgFt: 6539, proj: '+proj=lcc +lat_1=41.0333333333333 +lat_2=40.6666666666667 +lat_0=40.1666666666667 +lon_0=-74', x0M: 300000, y0M: 0 },
  // North Carolina
  { state: 'North Carolina', zone: 'Statewide', nad83EpsgM: 'EPSG:32119', nad83EpsgFt: 'EPSG:2264', nad27Epsg: 'EPSG:32019', nad27X0Ft: 2000000, nad83_2011EpsgM: 6542, nad83_2011EpsgFt: 6543, proj: '+proj=lcc +lat_1=36.1666666666667 +lat_2=34.3333333333333 +lat_0=33.75 +lon_0=-79', x0M: 609601.22, y0M: 0 },
  // North Dakota
  { state: 'North Dakota', zone: 'North', nad83EpsgM: 'EPSG:32120', nad83EpsgFt: 'EPSG:2265', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:32020', nad27X0Ft: 2000000, nad83_2011EpsgM: 6544, nad83_2011EpsgFt: 6545, proj: '+proj=lcc +lat_1=48.7333333333333 +lat_2=47.4333333333333 +lat_0=47 +lon_0=-100.5', x0M: 600000, y0M: 0 },
  { state: 'North Dakota', zone: 'South', nad83EpsgM: 'EPSG:32121', nad83EpsgFt: 'EPSG:2266', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:32021', nad27X0Ft: 2000000, nad83_2011EpsgM: 6546, nad83_2011EpsgFt: 6547, proj: '+proj=lcc +lat_1=47.4833333333333 +lat_2=46.1833333333333 +lat_0=45.6666666666667 +lon_0=-100.5', x0M: 600000, y0M: 0 },
  // Ohio
  { state: 'Ohio', zone: 'North', nad83EpsgM: 'EPSG:32122', nad83EpsgFt: 'EPSG:3734', nad27Epsg: 'EPSG:32022', nad27X0Ft: 2000000, nad83_2011EpsgM: 6548, nad83_2011EpsgFt: 6549, proj: '+proj=lcc +lat_1=41.7 +lat_2=40.4333333333333 +lat_0=39.6666666666667 +lon_0=-82.5', x0M: 600000, y0M: 0 },
  { state: 'Ohio', zone: 'South', nad83EpsgM: 'EPSG:32123', nad83EpsgFt: 'EPSG:3735', nad27Epsg: 'EPSG:32023', nad27X0Ft: 2000000, nad83_2011EpsgM: 6550, nad83_2011EpsgFt: 6551, proj: '+proj=lcc +lat_1=40.0333333333333 +lat_2=38.7333333333333 +lat_0=38 +lon_0=-82.5', x0M: 600000, y0M: 0 },
  // Oklahoma
  { state: 'Oklahoma', zone: 'North', nad83EpsgM: 'EPSG:32124', nad83EpsgFt: 'EPSG:2267', nad27Epsg: 'EPSG:32024', nad27X0Ft: 2000000, nad83_2011EpsgM: 6552, nad83_2011EpsgFt: 6553, proj: '+proj=lcc +lat_1=36.7666666666667 +lat_2=35.5666666666667 +lat_0=35 +lon_0=-98', x0M: 600000, y0M: 0 },
  { state: 'Oklahoma', zone: 'South', nad83EpsgM: 'EPSG:32125', nad83EpsgFt: 'EPSG:2268', nad27Epsg: 'EPSG:32025', nad27X0Ft: 2000000, nad83_2011EpsgM: 6554, nad83_2011EpsgFt: 6555, proj: '+proj=lcc +lat_1=35.2333333333333 +lat_2=33.9333333333333 +lat_0=33.3333333333333 +lon_0=-98', x0M: 600000, y0M: 0 },
  // Oregon
  { state: 'Oregon', zone: 'North', nad83EpsgM: 'EPSG:32126', nad83EpsgFt: 'EPSG:2269', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:32026', nad27X0Ft: 2000000, nad83_2011EpsgM: 6558, nad83_2011EpsgFt: 6559, proj: '+proj=lcc +lat_1=46 +lat_2=44.3333333333333 +lat_0=43.6666666666667 +lon_0=-120.5', x0M: 2500000, y0M: 0 },
  { state: 'Oregon', zone: 'South', nad83EpsgM: 'EPSG:32127', nad83EpsgFt: 'EPSG:2270', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:32027', nad27X0Ft: 2000000, nad83_2011EpsgM: 6560, nad83_2011EpsgFt: 6561, proj: '+proj=lcc +lat_1=44 +lat_2=42.3333333333333 +lat_0=41.6666666666667 +lon_0=-120.5', x0M: 1500000, y0M: 0 },
  // Pennsylvania
  { state: 'Pennsylvania', zone: 'North', nad83EpsgM: 'EPSG:32128', nad83EpsgFt: 'EPSG:2271', nad27Epsg: 'EPSG:32028', nad27X0Ft: 2000000, nad83_2011EpsgM: 6562, nad83_2011EpsgFt: 6563, proj: '+proj=lcc +lat_1=41.95 +lat_2=40.8833333333333 +lat_0=40.1666666666667 +lon_0=-77.75', x0M: 600000, y0M: 0 },
  { state: 'Pennsylvania', zone: 'South', nad83EpsgM: 'EPSG:32129', nad83EpsgFt: 'EPSG:2272', nad27Epsg: 'EPSG:32029', nad27X0Ft: 2000000, nad83_2011EpsgM: 6564, nad83_2011EpsgFt: 6565, proj: '+proj=lcc +lat_1=40.9666666666667 +lat_2=39.9333333333333 +lat_0=39.3333333333333 +lon_0=-77.75', x0M: 600000, y0M: 0 },
  // Rhode Island
  { state: 'Rhode Island', zone: 'Statewide', nad83EpsgM: 'EPSG:32130', nad83EpsgFt: 'EPSG:3438', nad27Epsg: 'EPSG:32030', nad27X0Ft: 500000, nad83_2011EpsgM: 6567, nad83_2011EpsgFt: 6568, proj: '+proj=tmerc +lat_0=41.0833333333333 +lon_0=-71.5 +k=0.99999375', x0M: 100000, y0M: 0 },
  // South Carolina
  { state: 'South Carolina', zone: 'Statewide', nad83EpsgM: 'EPSG:32133', nad83EpsgFt: 'EPSG:2273', nad83FtUnit: 'ft', nad27Epsg: 'EPSG:32031', nad27X0Ft: 2000000, nad83_2011EpsgM: 6569, nad83_2011EpsgFt: 6570, proj: '+proj=lcc +lat_1=34.8333333333333 +lat_2=32.5 +lat_0=31.8333333333333 +lon_0=-81', x0M: 609600, y0M: 0 },
  // South Dakota
  { state: 'South Dakota', zone: 'North', nad83EpsgM: 'EPSG:32134', nad83EpsgFt: 'EPSG:3454', nad27Epsg: 'EPSG:32034', nad27X0Ft: 2000000, nad83_2011EpsgM: 6571, nad83_2011EpsgFt: 6572, proj: '+proj=lcc +lat_1=45.6833333333333 +lat_2=44.4166666666667 +lat_0=43.8333333333333 +lon_0=-100', x0M: 600000, y0M: 0 },
  { state: 'South Dakota', zone: 'South', nad83EpsgM: 'EPSG:32135', nad83EpsgFt: 'EPSG:3455', nad27Epsg: 'EPSG:32035', nad27X0Ft: 2000000, nad83_2011EpsgM: 6573, nad83_2011EpsgFt: 6574, proj: '+proj=lcc +lat_1=44.4 +lat_2=42.8333333333333 +lat_0=42.3333333333333 +lon_0=-100.333333333333', x0M: 600000, y0M: 0 },
  // Tennessee
  { state: 'Tennessee', zone: 'Statewide', nad83EpsgM: 'EPSG:32136', nad83EpsgFt: 'EPSG:2274', nad27Epsg: 'EPSG:32036', nad27X0Ft: 2000000, nad27Y0Ft: 100000, nad83_2011EpsgM: 6575, nad83_2011EpsgFt: 6576, proj: '+proj=lcc +lat_1=36.4166666666667 +lat_2=35.25 +lat_0=34.3333333333333 +lon_0=-86', x0M: 600000, y0M: 0 },
  // Texas
  { state: 'Texas', zone: 'North', nad83EpsgM: 'EPSG:32137', nad83EpsgFt: 'EPSG:2275', nad27Epsg: 'EPSG:32037', nad27X0Ft: 2000000, nad83_2011EpsgM: 6579, nad83_2011EpsgFt: 6580, proj: '+proj=lcc +lat_1=36.1833333333333 +lat_2=34.65 +lat_0=34 +lon_0=-101.5', x0M: 200000, y0M: 1000000 },
  { state: 'Texas', zone: 'North Central', nad83EpsgM: 'EPSG:32138', nad83EpsgFt: 'EPSG:2276', nad27Epsg: 'EPSG:32038', nad27X0Ft: 2000000, nad83_2011EpsgM: 6583, nad83_2011EpsgFt: 6584, proj: '+proj=lcc +lat_1=33.9666666666667 +lat_2=32.1333333333333 +lat_0=31.6666666666667 +lon_0=-98.5', x0M: 600000, y0M: 2000000 },
  { state: 'Texas', zone: 'Central', nad83EpsgM: 'EPSG:32139', nad83EpsgFt: 'EPSG:2277', nad27Epsg: 'EPSG:32039', nad27X0Ft: 2000000, nad83_2011EpsgM: 6577, nad83_2011EpsgFt: 6578, proj: '+proj=lcc +lat_1=31.8833333333333 +lat_2=30.1166666666667 +lat_0=29.6666666666667 +lon_0=-100.333333333333', x0M: 700000, y0M: 3000000 },
  { state: 'Texas', zone: 'South Central', nad83EpsgM: 'EPSG:32140', nad83EpsgFt: 'EPSG:2278', nad27Epsg: 'EPSG:32040', nad27X0Ft: 2000000, nad83_2011EpsgM: 6587, nad83_2011EpsgFt: 6588, proj: '+proj=lcc +lat_1=30.2833333333333 +lat_2=28.3833333333333 +lat_0=27.8333333333333 +lon_0=-99', x0M: 600000, y0M: 4000000 },
  { state: 'Texas', zone: 'South', nad83EpsgM: 'EPSG:32141', nad83EpsgFt: 'EPSG:2279', nad27Epsg: 'EPSG:32041', nad27X0Ft: 2000000, nad83_2011EpsgM: 6585, nad83_2011EpsgFt: 6586, proj: '+proj=lcc +lat_1=27.8333333333333 +lat_2=26.1666666666667 +lat_0=25.6666666666667 +lon_0=-98.5', x0M: 300000, y0M: 5000000 },
  // Utah
  { state: 'Utah', zone: 'North', nad83EpsgM: 'EPSG:32142', nad83EpsgFt: 'EPSG:3560', nad27Epsg: 'EPSG:32042', nad27X0Ft: 2000000, nad83_2011EpsgM: 6620, nad83_2011EpsgFt: 6623, proj: '+proj=lcc +lat_1=41.7833333333333 +lat_2=40.7166666666667 +lat_0=40.3333333333333 +lon_0=-111.5', x0M: 500000, y0M: 1000000 },
  { state: 'Utah', zone: 'Central', nad83EpsgM: 'EPSG:32143', nad83EpsgFt: 'EPSG:3566', nad27Epsg: 'EPSG:32043', nad27X0Ft: 2000000, nad83_2011EpsgM: 6619, nad83_2011EpsgFt: 6622, proj: '+proj=lcc +lat_1=40.65 +lat_2=39.0166666666667 +lat_0=38.3333333333333 +lon_0=-111.5', x0M: 500000, y0M: 2000000 },
  { state: 'Utah', zone: 'South', nad83EpsgM: 'EPSG:32144', nad83EpsgFt: 'EPSG:3567', nad27Epsg: 'EPSG:32044', nad27X0Ft: 2000000, nad83_2011EpsgM: 6621, nad83_2011EpsgFt: 6624, proj: '+proj=lcc +lat_1=38.35 +lat_2=37.2166666666667 +lat_0=36.6666666666667 +lon_0=-111.5', x0M: 500000, y0M: 3000000 },
  // Vermont
  { state: 'Vermont', zone: 'Statewide', nad83EpsgM: 'EPSG:32145', nad83EpsgFt: 'EPSG:5646', nad27Epsg: 'EPSG:32045', nad27X0Ft: 500000, nad83_2011EpsgM: 6589, nad83_2011EpsgFt: 6590, proj: '+proj=tmerc +lat_0=42.5 +lon_0=-72.5 +k=0.999964286', x0M: 500000, y0M: 0 },
  // Virginia
  { state: 'Virginia', zone: 'North', nad83EpsgM: 'EPSG:32146', nad83EpsgFt: 'EPSG:2283', nad27Epsg: 'EPSG:32046', nad27X0Ft: 2000000, nad83_2011EpsgM: 6591, nad83_2011EpsgFt: 6592, proj: '+proj=lcc +lat_1=39.2 +lat_2=38.0333333333333 +lat_0=37.6666666666667 +lon_0=-78.5', x0M: 3500000, y0M: 2000000 },
  { state: 'Virginia', zone: 'South', nad83EpsgM: 'EPSG:32147', nad83EpsgFt: 'EPSG:2284', nad27Epsg: 'EPSG:32047', nad27X0Ft: 2000000, nad83_2011EpsgM: 6594, nad83_2011EpsgFt: 6595, proj: '+proj=lcc +lat_1=37.9666666666667 +lat_2=36.7666666666667 +lat_0=36.3333333333333 +lon_0=-78.5', x0M: 3500000, y0M: 1000000 },
  // Washington
  { state: 'Washington', zone: 'North', nad83EpsgM: 'EPSG:32148', nad83EpsgFt: 'EPSG:2285', nad27Epsg: 'EPSG:32048', nad27X0Ft: 2000000, nad83_2011EpsgM: 6596, nad83_2011EpsgFt: 6597, proj: '+proj=lcc +lat_1=48.7333333333333 +lat_2=47.5 +lat_0=47 +lon_0=-120.833333333333', x0M: 500000, y0M: 0 },
  { state: 'Washington', zone: 'South', nad83EpsgM: 'EPSG:32149', nad83EpsgFt: 'EPSG:2286', nad27Epsg: 'EPSG:32049', nad27X0Ft: 2000000, nad83_2011EpsgM: 6598, nad83_2011EpsgFt: 6599, proj: '+proj=lcc +lat_1=47.3333333333333 +lat_2=45.8333333333333 +lat_0=45.3333333333333 +lon_0=-120.5', x0M: 500000, y0M: 0 },
  // West Virginia
  { state: 'West Virginia', zone: 'North', nad83EpsgM: 'EPSG:32150', nad83EpsgFt: 'EPSG:26853', nad27Epsg: 'EPSG:32050', nad27X0Ft: 2000000, nad83_2011EpsgM: 6600, nad83_2011EpsgFt: 6601, proj: '+proj=lcc +lat_1=40.25 +lat_2=39 +lat_0=38.5 +lon_0=-79.5', x0M: 600000, y0M: 0 },
  { state: 'West Virginia', zone: 'South', nad83EpsgM: 'EPSG:32151', nad83EpsgFt: 'EPSG:26854', nad27Epsg: 'EPSG:32051', nad27X0Ft: 2000000, nad83_2011EpsgM: 6602, nad83_2011EpsgFt: 6603, proj: '+proj=lcc +lat_1=38.8833333333333 +lat_2=37.4833333333333 +lat_0=37 +lon_0=-81', x0M: 600000, y0M: 0 },
  // Wisconsin
  { state: 'Wisconsin', zone: 'North', nad83EpsgM: 'EPSG:32152', nad83EpsgFt: 'EPSG:2287', nad27Epsg: 'EPSG:32052', nad27X0Ft: 2000000, nad83_2011EpsgM: 6606, nad83_2011EpsgFt: 6607, proj: '+proj=lcc +lat_1=46.7666666666667 +lat_2=45.5666666666667 +lat_0=45.1666666666667 +lon_0=-90', x0M: 600000, y0M: 0 },
  { state: 'Wisconsin', zone: 'Central', nad83EpsgM: 'EPSG:32153', nad83EpsgFt: 'EPSG:2288', nad27Epsg: 'EPSG:32053', nad27X0Ft: 2000000, nad83_2011EpsgM: 6604, nad83_2011EpsgFt: 6605, proj: '+proj=lcc +lat_1=45.5 +lat_2=44.25 +lat_0=43.8333333333333 +lon_0=-90', x0M: 600000, y0M: 0 },
  { state: 'Wisconsin', zone: 'South', nad83EpsgM: 'EPSG:32154', nad83EpsgFt: 'EPSG:2289', nad27Epsg: 'EPSG:32054', nad27X0Ft: 2000000, nad83_2011EpsgM: 6608, nad83_2011EpsgFt: 6609, proj: '+proj=lcc +lat_1=44.0666666666667 +lat_2=42.7333333333333 +lat_0=42 +lon_0=-90', x0M: 600000, y0M: 0 },
  // Wyoming
  { state: 'Wyoming', zone: 'East', nad83EpsgM: 'EPSG:32155', nad83EpsgFt: 'EPSG:3736', nad27Epsg: 'EPSG:32055', nad27X0Ft: 500000, nad83_2011EpsgM: 6611, nad83_2011EpsgFt: 6612, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-105.166666666667 +k=0.9999375', x0M: 200000, y0M: 0 },
  { state: 'Wyoming', zone: 'East Central', nad83EpsgM: 'EPSG:32156', nad83EpsgFt: 'EPSG:3737', nad27Epsg: 'EPSG:32056', nad27X0Ft: 500000, nad83_2011EpsgM: 6613, nad83_2011EpsgFt: 6614, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-107.333333333333 +k=0.9999375', x0M: 400000, y0M: 100000 },
  { state: 'Wyoming', zone: 'West Central', nad83EpsgM: 'EPSG:32157', nad83EpsgFt: 'EPSG:3738', nad27Epsg: 'EPSG:32057', nad27X0Ft: 500000, nad83_2011EpsgM: 6615, nad83_2011EpsgFt: 6616, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-108.75 +k=0.9999375', x0M: 600000, y0M: 0 },
  { state: 'Wyoming', zone: 'West', nad83EpsgM: 'EPSG:32158', nad83EpsgFt: 'EPSG:3739', nad27Epsg: 'EPSG:32058', nad27X0Ft: 500000, nad83_2011EpsgM: 6617, nad83_2011EpsgFt: 6618, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-110.083333333333 +k=0.9999375', x0M: 800000, y0M: 100000 },
  // Puerto Rico & USVI
  { state: 'Puerto Rico & USVI', zone: 'Statewide', nad83EpsgM: 'EPSG:32161', nad83EpsgFt: 'ESRI:102761', nad27Epsg: 'EPSG:32059', nad27X0Ft: 500000, nad83_2011EpsgM: 6566, nad83_2011EpsgFt: 6566, proj: '+proj=lcc +lat_1=18.4333333333333 +lat_2=18.0333333333333 +lat_0=17.8333333333333 +lon_0=-66.4333333333333', x0M: 200000, y0M: 200000 },
];

function slugify(val: string): string {
  return val.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
}

function buildCRSCatalog(): CRSDefinition[] {
  const list: CRSDefinition[] = [];

  // 1. Standard NAD83 (ftUS / ft and Meters) — listed first as standard US survey selection
  for (const z of RAW_SPCS_ZONES) {
    const slug = `${slugify(z.state)}_${slugify(z.zone)}`;
    const ftUnit = z.nad83FtUnit ?? 'us-ft';
    const ftTag = ftUnit === 'ft' ? 'ft' : 'ftUS';

    list.push({
      id: `nad83_${slug}_ft`,
      epsg: z.nad83EpsgFt,
      name: `NAD83 / ${z.state} ${z.zone} (${ftTag})`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_ft',
      units: ftUnit,
      datum: 'NAD83',
      proj4: `${z.proj} +x_0=${z.x0M} +y_0=${z.y0M} +datum=NAD83 +units=${ftUnit} +no_defs`,
    });

    list.push({
      id: `nad83_${slug}_m`,
      epsg: z.nad83EpsgM,
      name: `NAD83 / ${z.state} ${z.zone} (m)`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_m',
      units: 'm',
      datum: 'NAD83',
      proj4: `${z.proj} +x_0=${z.x0M} +y_0=${z.y0M} +datum=NAD83 +units=m +no_defs`,
    });
  }

  // 2. Standard NAD27 (US Survey Feet, Clarke 1866)
  for (const z of RAW_SPCS_ZONES) {
    if (!z.nad27Epsg) continue;
    const slug = `${slugify(z.state)}_${slugify(z.zone)}`;
    const defaultX0Ft = z.proj.includes('+proj=lcc') ? 2000000 : 500000;
    const x0M27 = Number(((z.nad27X0Ft ?? defaultX0Ft) * US_FT_TO_METERS).toFixed(4));
    const y0M27 = Number(((z.nad27Y0Ft ?? 0) * US_FT_TO_METERS).toFixed(4));

    list.push({
      id: `nad27_${slug}_ft`,
      epsg: z.nad27Epsg,
      name: `NAD27 / ${z.state} ${z.zone} (ftUS)`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_ft',
      units: 'us-ft',
      datum: 'NAD27',
      proj4: `${z.proj} +x_0=${x0M27} +y_0=${y0M27} +ellps=clrk66 +datum=NAD27 +units=us-ft +no_defs`,
    });
  }

  // 3. NAD83(2011) (ftUS and Meters)
  for (const z of RAW_SPCS_ZONES) {
    const slug = `${slugify(z.state)}_${slugify(z.zone)}`;

    list.push({
      id: `nad83_2011_${slug}_ft`,
      epsg: `EPSG:${z.nad83_2011EpsgFt}`,
      name: `NAD83(2011) / ${z.state} ${z.zone} (ftUS)`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_ft',
      units: 'us-ft',
      datum: 'NAD83(2011)',
      proj4: `${z.proj} +x_0=${z.x0M} +y_0=${z.y0M} +ellps=GRS80 +units=us-ft +no_defs`,
    });

    list.push({
      id: `nad83_2011_${slug}_m`,
      epsg: `EPSG:${z.nad83_2011EpsgM}`,
      name: `NAD83(2011) / ${z.state} ${z.zone} (m)`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_m',
      units: 'm',
      datum: 'NAD83(2011)',
      proj4: `${z.proj} +x_0=${z.x0M} +y_0=${z.y0M} +ellps=GRS80 +units=m +no_defs`,
    });
  }

  // 4. Standard NAD83 / UTM Zones (US & North America 1N–20N)
  for (let zone = 1; zone <= 20; zone++) {
    list.push({
      id: `nad83_utm_${zone}n`,
      epsg: `EPSG:${26900 + zone}`,
      name: `NAD83 / UTM Zone ${zone}N`,
      zone: `${zone}N`,
      category: 'utm',
      units: 'm',
      datum: 'NAD83',
      proj4: `+proj=utm +zone=${zone} +datum=NAD83 +units=m +no_defs`,
    });
  }

  // 5. Standard NAD27 / UTM Zones (US & North America 1N–20N)
  for (let zone = 1; zone <= 20; zone++) {
    list.push({
      id: `nad27_utm_${zone}n`,
      epsg: `EPSG:${26700 + zone}`,
      name: `NAD27 / UTM Zone ${zone}N`,
      zone: `${zone}N`,
      category: 'utm',
      units: 'm',
      datum: 'NAD27',
      proj4: `+proj=utm +zone=${zone} +ellps=clrk66 +datum=NAD27 +units=m +no_defs`,
    });
  }

  // 6. WGS 84 / UTM Zones (1N–60N)
  for (let zone = 1; zone <= 60; zone++) {
    list.push({
      id: `utm_${zone}n`,
      epsg: `EPSG:${32600 + zone}`,
      name: `WGS 84 / UTM Zone ${zone}N`,
      zone: `${zone}N`,
      category: 'utm',
      units: 'm',
      datum: 'WGS84',
      proj4: `+proj=utm +zone=${zone} +datum=WGS84 +units=m +no_defs`,
    });
  }

  // 7. Geographic & Web Mercator
  list.push(
    {
      id: 'nad83_geo',
      epsg: 'EPSG:4269',
      name: 'NAD83 Geographic (Lat/Lon)',
      category: 'geographic',
      units: 'deg',
      datum: 'NAD83',
      proj4: '+proj=longlat +datum=NAD83 +no_defs',
    },
    {
      id: 'nad27_geo',
      epsg: 'EPSG:4267',
      name: 'NAD27 Geographic (Lat/Lon)',
      category: 'geographic',
      units: 'deg',
      datum: 'NAD27',
      proj4: '+proj=longlat +ellps=clrk66 +datum=NAD27 +no_defs',
    },
    {
      id: 'wgs84_geo',
      epsg: 'EPSG:4326',
      name: 'WGS 84 Geographic (Lat/Lon)',
      category: 'geographic',
      units: 'deg',
      datum: 'WGS84',
      proj4: '+proj=longlat +datum=WGS84 +no_defs',
    },
    {
      id: 'web_mercator',
      epsg: 'EPSG:3857',
      name: 'WGS 84 / Pseudo-Mercator',
      category: 'utm',
      units: 'm',
      datum: 'WGS84',
      proj4: '+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +no_defs',
    }
  );

  return list;
}

export const CRS_CATALOG: CRSDefinition[] = buildCRSCatalog();

export const DEFAULT_CRS: CRSDefinition =
  CRS_CATALOG.find((c) => c.epsg === 'EPSG:2284') || CRS_CATALOG[0];

const WGS84_PROJ = '+proj=longlat +datum=WGS84 +no_defs';

export const METERS_TO_US_FT = 3937 / 1200; // exact US Survey Foot factor (3.2808333333...)
export const METERS_TO_INT_FT = 1 / 0.3048; // exact International Foot factor (3.2808398950...)

/**
 * Convert local survey scene coordinates (localX = East meters, localZ = South meters, localY = Elevation meters)
 * to WGS84 (lat, lon, elevM).
 */
export function localToWGS84(
  localX: number,
  localY: number,
  localZ: number,
  originLat: number,
  originLon: number,
  baseElevationM: number
): { lat: number; lon: number; elevationM: number } {
  const metersPerDegLat = 111132.92 - 559.82 * Math.cos((2 * originLat * Math.PI) / 180);
  const metersPerDegLon = 111412.84 * Math.cos((originLat * Math.PI) / 180);
  const lat = originLat + -localZ / metersPerDegLat;
  const lon = originLon + localX / metersPerDegLon;
  const elevationM = baseElevationM + localY;
  return { lat, lon, elevationM };
}

/**
 * Convert WGS84 (lat, lon, elevationM) to local scene meters.
 */
export function wgs84ToLocal(
  lat: number,
  lon: number,
  elevationM: number,
  originLat: number,
  originLon: number,
  baseElevationM: number
): { localX: number; localY: number; localZ: number } {
  const metersPerDegLat = 111132.92 - 559.82 * Math.cos((2 * originLat * Math.PI) / 180);
  const metersPerDegLon = 111412.84 * Math.cos((originLat * Math.PI) / 180);
  const localX = (lon - originLon) * metersPerDegLon;
  const localZ = -(lat - originLat) * metersPerDegLat;
  const localY = elevationM - baseElevationM;
  return { localX, localY, localZ };
}

/**
 * Project WGS84 (lon, lat, elevM) into the active CRS (State Plane, UTM, or Custom PROJ4 + Local Site Calibration).
 */
export function projectWGS84ToCRS(
  lat: number,
  lon: number,
  elevationM: number,
  crs: CRSDefinition,
  siteCal?: LocalSiteCalibration
): { easting: number; northing: number; elevation: number; unitLabel: string } {
  let easting = lon;
  let northing = lat;
  let elevation = elevationM;
  let unitLabel =
    crs.units === 'us-ft' ? 'ftUS' : crs.units === 'ft' ? 'ft' : crs.units === 'deg' ? '°' : 'm';

  if (siteCal?.enabled) {
    const local = wgs84ToLocal(lat, lon, elevationM, siteCal.originLat, siteCal.originLon, 0);
    const rad = (siteCal.rotationDeg * Math.PI) / 180;
    const rx = local.localX * Math.cos(rad) - -local.localZ * Math.sin(rad);
    const ry = local.localX * Math.sin(rad) + -local.localZ * Math.cos(rad);
    easting = siteCal.falseEasting + rx * siteCal.scaleFactor;
    northing = siteCal.falseNorthing + ry * siteCal.scaleFactor;
    elevation = elevationM + siteCal.geoidOffsetM;
    unitLabel = crs.units === 'us-ft' ? 'ftUS' : crs.units === 'ft' ? 'ft' : 'm';
    if (crs.units === 'us-ft') {
      elevation *= METERS_TO_US_FT;
    } else if (crs.units === 'ft') {
      elevation *= METERS_TO_INT_FT;
    }
    return { easting, northing, elevation, unitLabel };
  }

  try {
    const [x, y] = proj4(WGS84_PROJ, crs.proj4, [lon, lat]);
    easting = x;
    northing = y;
  } catch {
    easting = lon;
    northing = lat;
  }

  if (crs.units === 'us-ft') {
    elevation = elevationM * METERS_TO_US_FT;
  } else if (crs.units === 'ft') {
    elevation = elevationM * METERS_TO_INT_FT;
  }

  return { easting, northing, elevation, unitLabel };
}

/**
 * Human-readable linear/angular unit suffix for a CRS definition.
 */
export function getCRSUnitLabel(crs: CRSDefinition): string {
  return crs.units === 'us-ft' ? 'ftUS' : crs.units === 'ft' ? 'ft' : crs.units === 'deg' ? '°' : 'm';
}

/**
 * Convert an elevation value from the specified linear unit into meters.
 */
export function elevationToMeters(elevation: number, unit: 'm' | 'us-ft' | 'ft' | 'deg'): number {
  if (unit === 'us-ft') return elevation / METERS_TO_US_FT;
  if (unit === 'ft') return elevation / METERS_TO_INT_FT;
  return elevation;
}

/**
 * Inverse-project coordinates from the active CRS (State Plane, UTM, Custom PROJ4, Geographic, or Local Site Calibration)
 * back to WGS84 (lat, lon, elevationM).
 */
export function unprojectCRSToWGS84(
  easting: number,
  northing: number,
  elevationInUnit: number,
  crs: CRSDefinition,
  siteCal?: LocalSiteCalibration,
  elevationUnitOverride?: 'm' | 'us-ft' | 'ft'
): { lat: number; lon: number; elevationM: number; valid: boolean } {
  const elevUnit = elevationUnitOverride ?? (crs.units === 'deg' ? 'm' : crs.units);
  let elevationM = elevationToMeters(elevationInUnit, elevUnit);

  if (siteCal?.enabled) {
    const scale = Math.abs(siteCal.scaleFactor) > 1e-9 ? siteCal.scaleFactor : 1;
    const rx = (easting - siteCal.falseEasting) / scale;
    const ry = (northing - siteCal.falseNorthing) / scale;
    const rad = (-siteCal.rotationDeg * Math.PI) / 180;
    const localX = rx * Math.cos(rad) - ry * Math.sin(rad);
    const localNorth = rx * Math.sin(rad) + ry * Math.cos(rad);
    elevationM = elevationM - siteCal.geoidOffsetM;
    const wgs = localToWGS84(
      localX,
      elevationM,
      -localNorth,
      siteCal.originLat,
      siteCal.originLon,
      0
    );
    return {
      lat: wgs.lat,
      lon: wgs.lon,
      elevationM: wgs.elevationM,
      valid: Number.isFinite(wgs.lat) && Number.isFinite(wgs.lon),
    };
  }

  if (crs.units === 'deg') {
    return {
      lat: northing,
      lon: easting,
      elevationM,
      valid: Number.isFinite(northing) && Number.isFinite(easting),
    };
  }

  try {
    const [lon, lat] = proj4(crs.proj4, WGS84_PROJ, [easting, northing]);
    if (Number.isFinite(lat) && Number.isFinite(lon)) {
      return { lat, lon, elevationM, valid: true };
    }
  } catch {
    // fall through
  }

  return { lat: northing, lon: easting, elevationM, valid: false };
}

/**
 * Validate a custom PROJ4 string using proj4js.
 */
export function validateProj4String(projString: string): { valid: boolean; error?: string; sample?: [number, number] } {
  try {
    const trimmed = projString.trim();
    if (!trimmed) return { valid: false, error: 'PROJ4 definition cannot be empty.' };
    const res = proj4(WGS84_PROJ, trimmed, [-105.2705, 40.015]);
    if (!Number.isFinite(res[0]) || !Number.isFinite(res[1])) {
      return { valid: false, error: 'Projection returned non-finite coordinates.' };
    }
    return { valid: true, sample: [res[0], res[1]] };
  } catch (err) {
    return { valid: false, error: err instanceof Error ? err.message : 'Invalid PROJ4 syntax.' };
  }
}
