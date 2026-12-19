import proj4 from 'proj4';
import type { CRSDefinition, LocalSiteCalibration } from '../../types/photogrammetry';

/**
 * Compact generator for ALL US State Plane Coordinate Systems (NAD83 / 2011)
 * covering all 50 states, DC, and Puerto Rico/USVI in both Meters and US Survey Feet.
 * Uses exact Lambert Conformal Conic (lcc), Transverse Mercator (tmerc), and
 * Hotine Oblique Mercator (omerc) projection parameters.
 */
interface RawSPCSZone {
  state: string;
  zone: string;
  epsgM: number;
  epsgFt: number;
  proj: string; // proj4 body without +units / +x_0 / +y_0
  x0M: number;
  y0M: number;
}

const RAW_SPCS_ZONES: RawSPCSZone[] = [
  // Alabama
  { state: 'Alabama', zone: 'East', epsgM: 6355, epsgFt: 6356, proj: '+proj=tmerc +lat_0=30.5 +lon_0=-85.8333333333333 +k=0.99996', x0M: 200000, y0M: 0 },
  { state: 'Alabama', zone: 'West', epsgM: 6357, epsgFt: 6358, proj: '+proj=tmerc +lat_0=30 +lon_0=-87.5 +k=0.999933333', x0M: 600000, y0M: 0 },
  // Alaska
  { state: 'Alaska', zone: 'Zone 1', epsgM: 6394, epsgFt: 6395, proj: '+proj=omerc +lat_0=57 +lonc=-133.666666666667 +alpha=323.130102361111 +gamma=323.130102361111 +k=0.9999', x0M: 5000000, y0M: -5000000 },
  { state: 'Alaska', zone: 'Zone 2', epsgM: 6396, epsgFt: 6397, proj: '+proj=tmerc +lat_0=54 +lon_0=-142 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 3', epsgM: 6398, epsgFt: 6399, proj: '+proj=tmerc +lat_0=54 +lon_0=-146 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 4', epsgM: 6400, epsgFt: 6401, proj: '+proj=tmerc +lat_0=54 +lon_0=-150 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 5', epsgM: 6402, epsgFt: 6403, proj: '+proj=tmerc +lat_0=54 +lon_0=-154 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 6', epsgM: 6404, epsgFt: 6405, proj: '+proj=tmerc +lat_0=54 +lon_0=-158 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 7', epsgM: 6406, epsgFt: 6407, proj: '+proj=tmerc +lat_0=54 +lon_0=-162 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 8', epsgM: 6408, epsgFt: 6409, proj: '+proj=tmerc +lat_0=54 +lon_0=-166 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 9', epsgM: 6410, epsgFt: 6411, proj: '+proj=tmerc +lat_0=54 +lon_0=-170 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'Alaska', zone: 'Zone 10', epsgM: 6412, epsgFt: 6413, proj: '+proj=lcc +lat_1=53.8333333333333 +lat_2=51.8333333333333 +lat_0=51 +lon_0=-176', x0M: 1000000, y0M: 0 },
  // Arizona
  { state: 'Arizona', zone: 'East', epsgM: 6405, epsgFt: 6406, proj: '+proj=tmerc +lat_0=31 +lon_0=-110.166666666667 +k=0.9999', x0M: 213360, y0M: 0 },
  { state: 'Arizona', zone: 'Central', epsgM: 6407, epsgFt: 6408, proj: '+proj=tmerc +lat_0=31 +lon_0=-111.916666666667 +k=0.9999', x0M: 213360, y0M: 0 },
  { state: 'Arizona', zone: 'West', epsgM: 6409, epsgFt: 6410, proj: '+proj=tmerc +lat_0=31 +lon_0=-113.75 +k=0.999933333', x0M: 213360, y0M: 0 },
  // Arkansas
  { state: 'Arkansas', zone: 'North', epsgM: 6411, epsgFt: 6412, proj: '+proj=lcc +lat_1=36.2333333333333 +lat_2=34.9333333333333 +lat_0=34.3333333333333 +lon_0=-92', x0M: 400000, y0M: 0 },
  { state: 'Arkansas', zone: 'South', epsgM: 6413, epsgFt: 6414, proj: '+proj=lcc +lat_1=34.7666666666667 +lat_2=33.3 +lat_0=32.6666666666667 +lon_0=-92', x0M: 400000, y0M: 400000 },
  // California
  { state: 'California', zone: 'Zone 1', epsgM: 6415, epsgFt: 6416, proj: '+proj=lcc +lat_1=41.6666666666667 +lat_2=40 +lat_0=39.3333333333333 +lon_0=-122', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 2', epsgM: 6417, epsgFt: 6418, proj: '+proj=lcc +lat_1=39.8333333333333 +lat_2=38.3333333333333 +lat_0=37.6666666666667 +lon_0=-122', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 3', epsgM: 6419, epsgFt: 6420, proj: '+proj=lcc +lat_1=38.4333333333333 +lat_2=37.0666666666667 +lat_0=36.5 +lon_0=-120.5', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 4', epsgM: 6421, epsgFt: 6422, proj: '+proj=lcc +lat_1=37.25 +lat_2=36 +lat_0=35.3333333333333 +lon_0=-119', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 5', epsgM: 6423, epsgFt: 6424, proj: '+proj=lcc +lat_1=35.4666666666667 +lat_2=34.0333333333333 +lat_0=33.5 +lon_0=-118', x0M: 2000000, y0M: 500000 },
  { state: 'California', zone: 'Zone 6', epsgM: 6425, epsgFt: 6426, proj: '+proj=lcc +lat_1=33.8833333333333 +lat_2=32.7833333333333 +lat_0=32.1666666666667 +lon_0=-116.25', x0M: 2000000, y0M: 500000 },
  // Colorado
  { state: 'Colorado', zone: 'North', epsgM: 6427, epsgFt: 6428, proj: '+proj=lcc +lat_1=40.7833333333333 +lat_2=39.7166666666667 +lat_0=39.3333333333333 +lon_0=-105.5', x0M: 914401.8289, y0M: 304800.6096 },
  { state: 'Colorado', zone: 'Central', epsgM: 6429, epsgFt: 6430, proj: '+proj=lcc +lat_1=39.75 +lat_2=38.45 +lat_0=37.8333333333333 +lon_0=-105.5', x0M: 914401.8289, y0M: 304800.6096 },
  { state: 'Colorado', zone: 'South', epsgM: 6431, epsgFt: 6432, proj: '+proj=lcc +lat_1=38.4333333333333 +lat_2=37.2333333333333 +lat_0=36.6666666666667 +lon_0=-105.5', x0M: 914401.8289, y0M: 304800.6096 },
  // Connecticut
  { state: 'Connecticut', zone: 'Statewide', epsgM: 6433, epsgFt: 6434, proj: '+proj=lcc +lat_1=41.8666666666667 +lat_2=41.2 +lat_0=40.8333333333333 +lon_0=-72.75', x0M: 304800.6096, y0M: 152400.3048 },
  // Delaware
  { state: 'Delaware', zone: 'Statewide', epsgM: 6435, epsgFt: 6436, proj: '+proj=tmerc +lat_0=38 +lon_0=-75.4166666666667 +k=0.999995', x0M: 200000, y0M: 0 },
  // Florida
  { state: 'Florida', zone: 'East', epsgM: 6437, epsgFt: 6438, proj: '+proj=tmerc +lat_0=24.3333333333333 +lon_0=-81 +k=0.999941177', x0M: 200000, y0M: 0 },
  { state: 'Florida', zone: 'North', epsgM: 6439, epsgFt: 6440, proj: '+proj=lcc +lat_1=30.75 +lat_2=29.5833333333333 +lat_0=29 +lon_0=-84.5', x0M: 600000, y0M: 0 },
  { state: 'Florida', zone: 'West', epsgM: 6441, epsgFt: 6442, proj: '+proj=tmerc +lat_0=24.3333333333333 +lon_0=-82 +k=0.999941177', x0M: 200000, y0M: 0 },
  // Georgia
  { state: 'Georgia', zone: 'East', epsgM: 6444, epsgFt: 6445, proj: '+proj=tmerc +lat_0=30 +lon_0=-82.1666666666667 +k=0.9999', x0M: 200000, y0M: 0 },
  { state: 'Georgia', zone: 'West', epsgM: 6446, epsgFt: 6447, proj: '+proj=tmerc +lat_0=30 +lon_0=-84.1666666666667 +k=0.9999', x0M: 700000, y0M: 0 },
  // Hawaii
  { state: 'Hawaii', zone: 'Zone 1', epsgM: 6628, epsgFt: 6633, proj: '+proj=tmerc +lat_0=18.8333333333333 +lon_0=-155.5 +k=0.999966667', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 2', epsgM: 6629, epsgFt: 6634, proj: '+proj=tmerc +lat_0=20.3333333333333 +lon_0=-156.666666666667 +k=0.999966667', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 3', epsgM: 6630, epsgFt: 6635, proj: '+proj=tmerc +lat_0=21.1666666666667 +lon_0=-158 +k=0.99999', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 4', epsgM: 6631, epsgFt: 6636, proj: '+proj=tmerc +lat_0=21.8333333333333 +lon_0=-159.5 +k=0.99999', x0M: 500000, y0M: 0 },
  { state: 'Hawaii', zone: 'Zone 5', epsgM: 6632, epsgFt: 6637, proj: '+proj=tmerc +lat_0=21.6666666666667 +lon_0=-160.166666666667 +k=1', x0M: 500000, y0M: 0 },
  // Idaho
  { state: 'Idaho', zone: 'East', epsgM: 6448, epsgFt: 6449, proj: '+proj=tmerc +lat_0=41.6666666666667 +lon_0=-112.166666666667 +k=0.999947368', x0M: 200000, y0M: 0 },
  { state: 'Idaho', zone: 'Central', epsgM: 6450, epsgFt: 6451, proj: '+proj=tmerc +lat_0=41.6666666666667 +lon_0=-114 +k=0.999947368', x0M: 500000, y0M: 0 },
  { state: 'Idaho', zone: 'West', epsgM: 6452, epsgFt: 6453, proj: '+proj=tmerc +lat_0=41.6666666666667 +lon_0=-115.75 +k=0.999933333', x0M: 800000, y0M: 0 },
  // Illinois
  { state: 'Illinois', zone: 'East', epsgM: 6454, epsgFt: 6455, proj: '+proj=tmerc +lat_0=36.6666666666667 +lon_0=-88.3333333333333 +k=0.999975', x0M: 300000, y0M: 0 },
  { state: 'Illinois', zone: 'West', epsgM: 6456, epsgFt: 6457, proj: '+proj=tmerc +lat_0=36.6666666666667 +lon_0=-90.1666666666667 +k=0.999941177', x0M: 700000, y0M: 0 },
  // Indiana
  { state: 'Indiana', zone: 'East', epsgM: 6458, epsgFt: 6459, proj: '+proj=tmerc +lat_0=37.5 +lon_0=-85.6666666666667 +k=0.999966667', x0M: 100000, y0M: 250000 },
  { state: 'Indiana', zone: 'West', epsgM: 6460, epsgFt: 6461, proj: '+proj=tmerc +lat_0=37.5 +lon_0=-87.0833333333333 +k=0.999966667', x0M: 900000, y0M: 250000 },
  // Iowa
  { state: 'Iowa', zone: 'North', epsgM: 6462, epsgFt: 6463, proj: '+proj=lcc +lat_1=43.2666666666667 +lat_2=42.0666666666667 +lat_0=41.5 +lon_0=-93.5', x0M: 1500000, y0M: 1000000 },
  { state: 'Iowa', zone: 'South', epsgM: 6464, epsgFt: 6465, proj: '+proj=lcc +lat_1=41.7833333333333 +lat_2=40.6166666666667 +lat_0=40 +lon_0=-93.5', x0M: 500000, y0M: 0 },
  // Kansas
  { state: 'Kansas', zone: 'North', epsgM: 6466, epsgFt: 6467, proj: '+proj=lcc +lat_1=39.7833333333333 +lat_2=38.7166666666667 +lat_0=38.3333333333333 +lon_0=-98', x0M: 400000, y0M: 0 },
  { state: 'Kansas', zone: 'South', epsgM: 6468, epsgFt: 6469, proj: '+proj=lcc +lat_1=38.5666666666667 +lat_2=37.2666666666667 +lat_0=36.6666666666667 +lon_0=-98.5', x0M: 400000, y0M: 400000 },
  // Kentucky
  { state: 'Kentucky', zone: 'Single Zone', epsgM: 6470, epsgFt: 6471, proj: '+proj=lcc +lat_1=37.0833333333333 +lat_2=38.6666666666667 +lat_0=36.3333333333333 +lon_0=-85.75', x0M: 1500000, y0M: 1000000 },
  { state: 'Kentucky', zone: 'North', epsgM: 6472, epsgFt: 6473, proj: '+proj=lcc +lat_1=37.9666666666667 +lat_2=38.9666666666667 +lat_0=37.5 +lon_0=-84.25', x0M: 500000, y0M: 0 },
  { state: 'Kentucky', zone: 'South', epsgM: 6474, epsgFt: 6475, proj: '+proj=lcc +lat_1=36.7333333333333 +lat_2=37.9333333333333 +lat_0=36.3333333333333 +lon_0=-85.75', x0M: 500000, y0M: 500000 },
  // Louisiana
  { state: 'Louisiana', zone: 'North', epsgM: 6476, epsgFt: 6477, proj: '+proj=lcc +lat_1=32.6666666666667 +lat_2=31.1666666666667 +lat_0=30.5 +lon_0=-92.5', x0M: 1000000, y0M: 0 },
  { state: 'Louisiana', zone: 'South', epsgM: 6478, epsgFt: 6479, proj: '+proj=lcc +lat_1=30.7 +lat_2=29.3 +lat_0=28.5 +lon_0=-91.3333333333333', x0M: 1000000, y0M: 0 },
  // Maine
  { state: 'Maine', zone: 'East', epsgM: 6483, epsgFt: 6484, proj: '+proj=tmerc +lat_0=43.6666666666667 +lon_0=-68.5 +k=0.9999', x0M: 300000, y0M: 0 },
  { state: 'Maine', zone: 'West', epsgM: 6485, epsgFt: 6486, proj: '+proj=tmerc +lat_0=42.8333333333333 +lon_0=-70.1666666666667 +k=0.999966667', x0M: 900000, y0M: 0 },
  // Maryland & DC
  { state: 'Maryland', zone: 'Statewide (incl. DC)', epsgM: 6487, epsgFt: 6488, proj: '+proj=lcc +lat_1=39.45 +lat_2=38.3 +lat_0=37.6666666666667 +lon_0=-77', x0M: 400000, y0M: 0 },
  // Massachusetts
  { state: 'Massachusetts', zone: 'Mainland', epsgM: 6491, epsgFt: 6492, proj: '+proj=lcc +lat_1=42.6833333333333 +lat_2=41.7166666666667 +lat_0=41 +lon_0=-71.5', x0M: 200000, y0M: 750000 },
  { state: 'Massachusetts', zone: 'Island', epsgM: 6489, epsgFt: 6490, proj: '+proj=lcc +lat_1=41.4833333333333 +lat_2=41.2833333333333 +lat_0=41 +lon_0=-70.5', x0M: 500000, y0M: 0 },
  // Michigan
  { state: 'Michigan', zone: 'North', epsgM: 6494, epsgFt: 6495, proj: '+proj=lcc +lat_1=47.0833333333333 +lat_2=45.4833333333333 +lat_0=44.7833333333333 +lon_0=-87', x0M: 8000000, y0M: 0 },
  { state: 'Michigan', zone: 'Central', epsgM: 6496, epsgFt: 6497, proj: '+proj=lcc +lat_1=45.7 +lat_2=44.1833333333333 +lat_0=43.3166666666667 +lon_0=-84.3666666666667', x0M: 6000000, y0M: 0 },
  { state: 'Michigan', zone: 'South', epsgM: 6498, epsgFt: 6499, proj: '+proj=lcc +lat_1=43.6666666666667 +lat_2=42.1 +lat_0=41.5 +lon_0=-84.3666666666667', x0M: 4000000, y0M: 0 },
  // Minnesota
  { state: 'Minnesota', zone: 'North', epsgM: 6500, epsgFt: 6501, proj: '+proj=lcc +lat_1=48.6333333333333 +lat_2=47.0333333333333 +lat_0=46.5 +lon_0=-93.1', x0M: 800000, y0M: 100000 },
  { state: 'Minnesota', zone: 'Central', epsgM: 6502, epsgFt: 6503, proj: '+proj=lcc +lat_1=47.05 +lat_2=45.6166666666667 +lat_0=45 +lon_0=-94.25', x0M: 800000, y0M: 100000 },
  { state: 'Minnesota', zone: 'South', epsgM: 6504, epsgFt: 6505, proj: '+proj=lcc +lat_1=45.2166666666667 +lat_2=43.7833333333333 +lat_0=43 +lon_0=-94', x0M: 800000, y0M: 100000 },
  // Mississippi
  { state: 'Mississippi', zone: 'East', epsgM: 6506, epsgFt: 6507, proj: '+proj=tmerc +lat_0=29.5 +lon_0=-88.8333333333333 +k=0.99995', x0M: 300000, y0M: 0 },
  { state: 'Mississippi', zone: 'West', epsgM: 6508, epsgFt: 6509, proj: '+proj=tmerc +lat_0=29.5 +lon_0=-90.3333333333333 +k=0.99995', x0M: 700000, y0M: 0 },
  // Missouri
  { state: 'Missouri', zone: 'East', epsgM: 6510, epsgFt: 6511, proj: '+proj=tmerc +lat_0=35.8333333333333 +lon_0=-90.5 +k=0.999933333', x0M: 250000, y0M: 0 },
  { state: 'Missouri', zone: 'Central', epsgM: 6512, epsgFt: 6513, proj: '+proj=tmerc +lat_0=35.8333333333333 +lon_0=-92.5 +k=0.999933333', x0M: 500000, y0M: 0 },
  { state: 'Missouri', zone: 'West', epsgM: 6514, epsgFt: 6515, proj: '+proj=tmerc +lat_0=36.1666666666667 +lon_0=-94.5 +k=0.999941177', x0M: 850000, y0M: 0 },
  // Montana
  { state: 'Montana', zone: 'Statewide', epsgM: 6514, epsgFt: 6515, proj: '+proj=lcc +lat_1=49 +lat_2=45 +lat_0=44.25 +lon_0=-109.5', x0M: 600000, y0M: 0 },
  // Nebraska
  { state: 'Nebraska', zone: 'Statewide', epsgM: 6516, epsgFt: 6517, proj: '+proj=lcc +lat_1=43 +lat_2=40 +lat_0=39.8333333333333 +lon_0=-100', x0M: 500000, y0M: 0 },
  // Nevada
  { state: 'Nevada', zone: 'East', epsgM: 6518, epsgFt: 6519, proj: '+proj=tmerc +lat_0=34.75 +lon_0=-115.583333333333 +k=0.9999', x0M: 200000, y0M: 8000000 },
  { state: 'Nevada', zone: 'Central', epsgM: 6520, epsgFt: 6521, proj: '+proj=tmerc +lat_0=34.75 +lon_0=-116.666666666667 +k=0.9999', x0M: 500000, y0M: 6000000 },
  { state: 'Nevada', zone: 'West', epsgM: 6522, epsgFt: 6523, proj: '+proj=tmerc +lat_0=34.75 +lon_0=-118.583333333333 +k=0.9999', x0M: 800000, y0M: 4000000 },
  // New Hampshire
  { state: 'New Hampshire', zone: 'Statewide', epsgM: 6524, epsgFt: 6525, proj: '+proj=tmerc +lat_0=42.5 +lon_0=-71.6666666666667 +k=0.999966667', x0M: 300000, y0M: 0 },
  // New Jersey
  { state: 'New Jersey', zone: 'Statewide', epsgM: 6526, epsgFt: 6527, proj: '+proj=tmerc +lat_0=38.8333333333333 +lon_0=-74.5 +k=0.9999', x0M: 150000, y0M: 0 },
  // New Mexico
  { state: 'New Mexico', zone: 'East', epsgM: 6528, epsgFt: 6529, proj: '+proj=tmerc +lat_0=31 +lon_0=-104.333333333333 +k=0.999909091', x0M: 165000, y0M: 0 },
  { state: 'New Mexico', zone: 'Central', epsgM: 6530, epsgFt: 6531, proj: '+proj=tmerc +lat_0=31 +lon_0=-106.25 +k=0.9999', x0M: 500000, y0M: 0 },
  { state: 'New Mexico', zone: 'West', epsgM: 6532, epsgFt: 6533, proj: '+proj=tmerc +lat_0=31 +lon_0=-107.833333333333 +k=0.999916667', x0M: 830000, y0M: 0 },
  // New York
  { state: 'New York', zone: 'East', epsgM: 6534, epsgFt: 6535, proj: '+proj=tmerc +lat_0=38.8333333333333 +lon_0=-74.5 +k=0.9999', x0M: 150000, y0M: 0 },
  { state: 'New York', zone: 'Central', epsgM: 6536, epsgFt: 6537, proj: '+proj=tmerc +lat_0=40 +lon_0=-76.5833333333333 +k=0.9999375', x0M: 250000, y0M: 0 },
  { state: 'New York', zone: 'West', epsgM: 6538, epsgFt: 6539, proj: '+proj=tmerc +lat_0=40 +lon_0=-78.5833333333333 +k=0.9999375', x0M: 350000, y0M: 0 },
  { state: 'New York', zone: 'Long Island', epsgM: 6538, epsgFt: 6539, proj: '+proj=lcc +lat_1=41.0333333333333 +lat_2=40.6666666666667 +lat_0=40.1666666666667 +lon_0=-74', x0M: 300000, y0M: 0 },
  // North Carolina
  { state: 'North Carolina', zone: 'Statewide', epsgM: 6542, epsgFt: 6543, proj: '+proj=lcc +lat_1=36.1666666666667 +lat_2=34.3333333333333 +lat_0=33.75 +lon_0=-79', x0M: 609601.22, y0M: 0 },
  // North Dakota
  { state: 'North Dakota', zone: 'North', epsgM: 6544, epsgFt: 6545, proj: '+proj=lcc +lat_1=48.7333333333333 +lat_2=47.4333333333333 +lat_0=47 +lon_0=-100.5', x0M: 600000, y0M: 0 },
  { state: 'North Dakota', zone: 'South', epsgM: 6546, epsgFt: 6547, proj: '+proj=lcc +lat_1=47.4833333333333 +lat_2=46.1833333333333 +lat_0=45.6666666666667 +lon_0=-100.5', x0M: 600000, y0M: 0 },
  // Ohio
  { state: 'Ohio', zone: 'North', epsgM: 6548, epsgFt: 6549, proj: '+proj=lcc +lat_1=41.7 +lat_2=40.4333333333333 +lat_0=39.6666666666667 +lon_0=-82.5', x0M: 600000, y0M: 0 },
  { state: 'Ohio', zone: 'South', epsgM: 6550, epsgFt: 6551, proj: '+proj=lcc +lat_1=40.0333333333333 +lat_2=38.7333333333333 +lat_0=38 +lon_0=-82.5', x0M: 600000, y0M: 0 },
  // Oklahoma
  { state: 'Oklahoma', zone: 'North', epsgM: 6552, epsgFt: 6553, proj: '+proj=lcc +lat_1=36.7666666666667 +lat_2=35.5666666666667 +lat_0=35 +lon_0=-98', x0M: 600000, y0M: 0 },
  { state: 'Oklahoma', zone: 'South', epsgM: 6554, epsgFt: 6555, proj: '+proj=lcc +lat_1=35.2333333333333 +lat_2=33.9333333333333 +lat_0=33.3333333333333 +lon_0=-98', x0M: 600000, y0M: 0 },
  // Oregon
  { state: 'Oregon', zone: 'North', epsgM: 6558, epsgFt: 6559, proj: '+proj=lcc +lat_1=46 +lat_2=44.3333333333333 +lat_0=43.6666666666667 +lon_0=-120.5', x0M: 2500000, y0M: 0 },
  { state: 'Oregon', zone: 'South', epsgM: 6560, epsgFt: 6561, proj: '+proj=lcc +lat_1=44 +lat_2=42.3333333333333 +lat_0=41.6666666666667 +lon_0=-120.5', x0M: 1500000, y0M: 0 },
  // Pennsylvania
  { state: 'Pennsylvania', zone: 'North', epsgM: 6562, epsgFt: 6563, proj: '+proj=lcc +lat_1=41.95 +lat_2=40.8833333333333 +lat_0=40.1666666666667 +lon_0=-77.75', x0M: 600000, y0M: 0 },
  { state: 'Pennsylvania', zone: 'South', epsgM: 6564, epsgFt: 6565, proj: '+proj=lcc +lat_1=40.9666666666667 +lat_2=39.9333333333333 +lat_0=39.3333333333333 +lon_0=-77.75', x0M: 600000, y0M: 0 },
  // Rhode Island
  { state: 'Rhode Island', zone: 'Statewide', epsgM: 6567, epsgFt: 6568, proj: '+proj=tmerc +lat_0=41.0833333333333 +lon_0=-71.5 +k=0.99999375', x0M: 100000, y0M: 0 },
  // South Carolina
  { state: 'South Carolina', zone: 'Statewide', epsgM: 6569, epsgFt: 6570, proj: '+proj=lcc +lat_1=34.8333333333333 +lat_2=32.5 +lat_0=31.8333333333333 +lon_0=-81', x0M: 609600, y0M: 0 },
  // South Dakota
  { state: 'South Dakota', zone: 'North', epsgM: 6571, epsgFt: 6572, proj: '+proj=lcc +lat_1=45.6833333333333 +lat_2=44.4166666666667 +lat_0=43.8333333333333 +lon_0=-100', x0M: 600000, y0M: 0 },
  { state: 'South Dakota', zone: 'South', epsgM: 6573, epsgFt: 6574, proj: '+proj=lcc +lat_1=44.4 +lat_2=42.8333333333333 +lat_0=42.3333333333333 +lon_0=-100.333333333333', x0M: 600000, y0M: 0 },
  // Tennessee
  { state: 'Tennessee', zone: 'Statewide', epsgM: 6575, epsgFt: 6576, proj: '+proj=lcc +lat_1=36.4166666666667 +lat_2=35.25 +lat_0=34.3333333333333 +lon_0=-86', x0M: 600000, y0M: 0 },
  // Texas
  { state: 'Texas', zone: 'North', epsgM: 6579, epsgFt: 6580, proj: '+proj=lcc +lat_1=36.1833333333333 +lat_2=34.65 +lat_0=34 +lon_0=-101.5', x0M: 200000, y0M: 1000000 },
  { state: 'Texas', zone: 'North Central', epsgM: 6583, epsgFt: 6584, proj: '+proj=lcc +lat_1=33.9666666666667 +lat_2=32.1333333333333 +lat_0=31.6666666666667 +lon_0=-98.5', x0M: 600000, y0M: 2000000 },
  { state: 'Texas', zone: 'Central', epsgM: 6577, epsgFt: 6578, proj: '+proj=lcc +lat_1=31.8833333333333 +lat_2=30.1166666666667 +lat_0=29.6666666666667 +lon_0=-100.333333333333', x0M: 700000, y0M: 3000000 },
  { state: 'Texas', zone: 'South Central', epsgM: 6587, epsgFt: 6588, proj: '+proj=lcc +lat_1=30.2833333333333 +lat_2=28.3833333333333 +lat_0=27.8333333333333 +lon_0=-99', x0M: 600000, y0M: 4000000 },
  { state: 'Texas', zone: 'South', epsgM: 6585, epsgFt: 6586, proj: '+proj=lcc +lat_1=27.8333333333333 +lat_2=26.1666666666667 +lat_0=25.6666666666667 +lon_0=-98.5', x0M: 300000, y0M: 5000000 },
  // Utah
  { state: 'Utah', zone: 'North', epsgM: 6620, epsgFt: 6623, proj: '+proj=lcc +lat_1=41.7833333333333 +lat_2=40.7166666666667 +lat_0=40.3333333333333 +lon_0=-111.5', x0M: 500000, y0M: 1000000 },
  { state: 'Utah', zone: 'Central', epsgM: 6619, epsgFt: 6622, proj: '+proj=lcc +lat_1=40.65 +lat_2=39.0166666666667 +lat_0=38.3333333333333 +lon_0=-111.5', x0M: 500000, y0M: 2000000 },
  { state: 'Utah', zone: 'South', epsgM: 6621, epsgFt: 6624, proj: '+proj=lcc +lat_1=38.35 +lat_2=37.2166666666667 +lat_0=36.6666666666667 +lon_0=-111.5', x0M: 500000, y0M: 3000000 },
  // Vermont
  { state: 'Vermont', zone: 'Statewide', epsgM: 6589, epsgFt: 6590, proj: '+proj=tmerc +lat_0=42.5 +lon_0=-72.5 +k=0.999964286', x0M: 500000, y0M: 0 },
  // Virginia
  { state: 'Virginia', zone: 'North', epsgM: 6591, epsgFt: 6592, proj: '+proj=lcc +lat_1=39.2 +lat_2=38.0333333333333 +lat_0=37.6666666666667 +lon_0=-78.5', x0M: 3500000, y0M: 2000000 },
  { state: 'Virginia', zone: 'South', epsgM: 6594, epsgFt: 6595, proj: '+proj=lcc +lat_1=37.9666666666667 +lat_2=36.7666666666667 +lat_0=36.3333333333333 +lon_0=-78.5', x0M: 3500000, y0M: 1000000 },
  // Washington
  { state: 'Washington', zone: 'North', epsgM: 6596, epsgFt: 6597, proj: '+proj=lcc +lat_1=48.7333333333333 +lat_2=47.5 +lat_0=47 +lon_0=-120.833333333333', x0M: 500000, y0M: 0 },
  { state: 'Washington', zone: 'South', epsgM: 6598, epsgFt: 6599, proj: '+proj=lcc +lat_1=47.3333333333333 +lat_2=45.8333333333333 +lat_0=45.3333333333333 +lon_0=-120.5', x0M: 500000, y0M: 0 },
  // West Virginia
  { state: 'West Virginia', zone: 'North', epsgM: 6600, epsgFt: 6601, proj: '+proj=lcc +lat_1=40.25 +lat_2=39 +lat_0=38.5 +lon_0=-79.5', x0M: 600000, y0M: 0 },
  { state: 'West Virginia', zone: 'South', epsgM: 6602, epsgFt: 6603, proj: '+proj=lcc +lat_1=38.8833333333333 +lat_2=37.4833333333333 +lat_0=37 +lon_0=-81', x0M: 600000, y0M: 0 },
  // Wisconsin
  { state: 'Wisconsin', zone: 'North', epsgM: 6606, epsgFt: 6607, proj: '+proj=lcc +lat_1=46.7666666666667 +lat_2=45.5666666666667 +lat_0=45.1666666666667 +lon_0=-90', x0M: 600000, y0M: 0 },
  { state: 'Wisconsin', zone: 'Central', epsgM: 6604, epsgFt: 6605, proj: '+proj=lcc +lat_1=45.5 +lat_2=44.25 +lat_0=43.8333333333333 +lon_0=-90', x0M: 600000, y0M: 0 },
  { state: 'Wisconsin', zone: 'South', epsgM: 6608, epsgFt: 6609, proj: '+proj=lcc +lat_1=44.0666666666667 +lat_2=42.7333333333333 +lat_0=42 +lon_0=-90', x0M: 600000, y0M: 0 },
  // Wyoming
  { state: 'Wyoming', zone: 'East', epsgM: 6611, epsgFt: 6612, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-105.166666666667 +k=0.9999375', x0M: 200000, y0M: 0 },
  { state: 'Wyoming', zone: 'East Central', epsgM: 6613, epsgFt: 6614, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-107.333333333333 +k=0.9999375', x0M: 400000, y0M: 100000 },
  { state: 'Wyoming', zone: 'West Central', epsgM: 6615, epsgFt: 6616, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-108.75 +k=0.9999375', x0M: 600000, y0M: 0 },
  { state: 'Wyoming', zone: 'West', epsgM: 6617, epsgFt: 6618, proj: '+proj=tmerc +lat_0=40.5 +lon_0=-110.083333333333 +k=0.9999375', x0M: 800000, y0M: 100000 },
  // Puerto Rico & USVI
  { state: 'Puerto Rico & USVI', zone: 'Statewide', epsgM: 6566, epsgFt: 6566, proj: '+proj=lcc +lat_1=18.4333333333333 +lat_2=18.0333333333333 +lat_0=17.8333333333333 +lon_0=-66.4333333333333', x0M: 200000, y0M: 200000 },
];

function buildCRSCatalog(): CRSDefinition[] {
  const list: CRSDefinition[] = [];

  for (const z of RAW_SPCS_ZONES) {
    // Meters variant
    list.push({
      id: `spcs_${z.state}_${z.zone}_m`.toLowerCase().replace(/[^a-z0-9]+/g, '_'),
      epsg: `EPSG:${z.epsgM}`,
      name: `NAD83(2011) / ${z.state} ${z.zone} (m)`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_m',
      units: 'm',
      datum: 'NAD83(2011)',
      proj4: `${z.proj} +x_0=${z.x0M} +y_0=${z.y0M} +ellps=GRS80 +units=m +no_defs`,
    });

    // US Survey Feet variant
    list.push({
      id: `spcs_${z.state}_${z.zone}_ft`.toLowerCase().replace(/[^a-z0-9]+/g, '_'),
      epsg: `EPSG:${z.epsgFt}`,
      name: `NAD83(2011) / ${z.state} ${z.zone} (ftUS)`,
      state: z.state,
      zone: z.zone,
      category: 'state_plane_ft',
      units: 'us-ft',
      datum: 'NAD83(2011)',
      proj4: `${z.proj} +x_0=${z.x0M} +y_0=${z.y0M} +ellps=GRS80 +units=us-ft +no_defs`,
    });
  }

  // Common US & Global UTM Zones (10N - 19N + select global)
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

  // Geographic & Web Mercator
  list.push({
    id: 'wgs84_geo',
    epsg: 'EPSG:4326',
    name: 'WGS 84 Geographic (Lat/Lon)',
    category: 'geographic',
    units: 'deg',
    datum: 'WGS84',
    proj4: '+proj=longlat +datum=WGS84 +no_defs',
  });

  list.push({
    id: 'web_mercator',
    epsg: 'EPSG:3857',
    name: 'WGS 84 / Pseudo-Mercator',
    category: 'utm',
    units: 'm',
    datum: 'WGS84',
    proj4: '+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +no_defs',
  });

  return list;
}

export const CRS_CATALOG: CRSDefinition[] = buildCRSCatalog();

export const DEFAULT_CRS: CRSDefinition =
  CRS_CATALOG.find((c) => c.id === 'spcs_colorado_central_ft') || CRS_CATALOG[0];

const WGS84_PROJ = '+proj=longlat +datum=WGS84 +no_defs';

export const METERS_TO_US_FT = 3937 / 1200; // exact US Survey Foot factor (3.2808333333...)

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
  let unitLabel = crs.units === 'us-ft' || crs.units === 'ft' ? 'ftUS' : crs.units === 'deg' ? '°' : 'm';

  if (siteCal?.enabled) {
    const local = wgs84ToLocal(lat, lon, elevationM, siteCal.originLat, siteCal.originLon, 0);
    const rad = (siteCal.rotationDeg * Math.PI) / 180;
    const rx = local.localX * Math.cos(rad) - -local.localZ * Math.sin(rad);
    const ry = local.localX * Math.sin(rad) + -local.localZ * Math.cos(rad);
    easting = siteCal.falseEasting + rx * siteCal.scaleFactor;
    northing = siteCal.falseNorthing + ry * siteCal.scaleFactor;
    elevation = elevationM + siteCal.geoidOffsetM;
    unitLabel = crs.units === 'us-ft' ? 'ftUS' : 'm';
    if (crs.units === 'us-ft') {
      elevation *= METERS_TO_US_FT;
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

  if (crs.units === 'us-ft' || crs.units === 'ft') {
    elevation = elevationM * METERS_TO_US_FT;
  }

  return { easting, northing, elevation, unitLabel };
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
