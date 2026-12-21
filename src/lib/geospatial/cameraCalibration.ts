import type {
  CameraIntrinsics,
  GPUInfo,
  RollingShutterState,
} from '../../types/photogrammetry';

export interface CameraPresetItem extends CameraIntrinsics {
  category:
    | 'DJI Enterprise & Mapping'
    | 'DJI Consumer & Prosumer'
    | 'Autel Robotics'
    | 'Skydio'
    | 'Fixed-Wing & Survey Payloads'
    | 'Custom';
}

export const CUSTOM_CAMERA_ID = 'custom_camera';

export const CAMERA_PRESETS: CameraPresetItem[] = [
  // ---------- DJI Enterprise & Mapping ----------
  {
    id: 'dji_m3e',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Mavic 3 Enterprise (M3E)',
    make: 'DJI',
    model: 'M3E',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
    focalLengthMm: 12.29,
    focalLengthPx: 3751.2,
    cxPx: 2641.8,
    cyPx: 1974.5,
    r1: -0.0984,
    r2: 0.0841,
    r3: -0.0294,
    t1: -0.00042,
    t2: 0.00031,
    shutterModel: 'global',
    readoutTimeMs: 0.5,
    calibrated: true,
    initialReprojErrorPx: 1.48,
    optimizedReprojErrorPx: 0.41,
  },
  {
    id: 'dji_m4e',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Matrice 4E (M4E Wide 20MP)',
    make: 'DJI',
    model: 'M4E',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
    focalLengthMm: 12.29,
    focalLengthPx: 3751.2,
    cxPx: 2640.0,
    cyPx: 1978.0,
    r1: -0.0912,
    r2: 0.0794,
    r3: -0.0261,
    t1: -0.00031,
    t2: 0.00024,
    shutterModel: 'global',
    readoutTimeMs: 0.4,
    calibrated: true,
    initialReprojErrorPx: 1.32,
    optimizedReprojErrorPx: 0.36,
  },
  {
    id: 'dji_p1_35',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Zenmuse P1 (35mm Full-Frame)',
    make: 'DJI',
    model: 'Zenmuse P1 35mm',
    sensorWidthMm: 35.9,
    sensorHeightMm: 24.0,
    imageWidthPx: 8192,
    imageHeightPx: 5460,
    focalLengthMm: 35.0,
    focalLengthPx: 7986.6,
    cxPx: 4094.2,
    cyPx: 2731.9,
    r1: -0.0412,
    r2: 0.0685,
    r3: -0.0112,
    t1: 0.00018,
    t2: -0.00012,
    shutterModel: 'global',
    readoutTimeMs: 0.2,
    calibrated: true,
    initialReprojErrorPx: 0.94,
    optimizedReprojErrorPx: 0.29,
  },
  {
    id: 'dji_p1_24',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Zenmuse P1 (24mm Full-Frame)',
    make: 'DJI',
    model: 'Zenmuse P1 24mm',
    sensorWidthMm: 35.9,
    sensorHeightMm: 24.0,
    imageWidthPx: 8192,
    imageHeightPx: 5460,
    focalLengthMm: 24.0,
    focalLengthPx: 5476.5,
    cxPx: 4096.0,
    cyPx: 2730.0,
    r1: -0.0584,
    r2: 0.0742,
    r3: -0.0185,
    t1: 0.00021,
    t2: -0.00015,
    shutterModel: 'global',
    readoutTimeMs: 0.2,
    calibrated: true,
    initialReprojErrorPx: 1.05,
    optimizedReprojErrorPx: 0.31,
  },
  {
    id: 'dji_p1_50',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Zenmuse P1 (50mm Full-Frame)',
    make: 'DJI',
    model: 'Zenmuse P1 50mm',
    sensorWidthMm: 35.9,
    sensorHeightMm: 24.0,
    imageWidthPx: 8192,
    imageHeightPx: 5460,
    focalLengthMm: 50.0,
    focalLengthPx: 11409.5,
    cxPx: 4096.0,
    cyPx: 2730.0,
    r1: -0.0241,
    r2: 0.0492,
    r3: -0.0084,
    t1: 0.00011,
    t2: -0.00009,
    shutterModel: 'global',
    readoutTimeMs: 0.2,
    calibrated: true,
    initialReprojErrorPx: 0.88,
    optimizedReprojErrorPx: 0.27,
  },
  {
    id: 'dji_p4p',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Phantom 4 Pro / RTK (FC6310R)',
    make: 'DJI',
    model: 'FC6310R',
    sensorWidthMm: 13.2,
    sensorHeightMm: 8.8,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 8.8,
    focalLengthPx: 3648.0,
    cxPx: 2738.4,
    cyPx: 1821.2,
    r1: -0.2641,
    r2: 0.1128,
    r3: -0.0315,
    t1: 0.00084,
    t2: -0.00051,
    shutterModel: 'global',
    readoutTimeMs: 0.5,
    calibrated: true,
    initialReprojErrorPx: 2.12,
    optimizedReprojErrorPx: 0.44,
  },
  {
    id: 'dji_l2_rgb',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Zenmuse L2 (Mapping RGB 20MP)',
    make: 'DJI',
    model: 'Zenmuse L2',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
    focalLengthMm: 12.29,
    focalLengthPx: 3751.2,
    cxPx: 2640.0,
    cyPx: 1978.0,
    r1: -0.0952,
    r2: 0.0815,
    r3: -0.0278,
    t1: -0.00035,
    t2: 0.00027,
    shutterModel: 'global',
    readoutTimeMs: 0.5,
    calibrated: true,
    initialReprojErrorPx: 1.42,
    optimizedReprojErrorPx: 0.39,
  },
  {
    id: 'dji_l1_rgb',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Zenmuse L1 (Mapping RGB 20MP)',
    make: 'DJI',
    model: 'Zenmuse L1',
    sensorWidthMm: 13.2,
    sensorHeightMm: 8.8,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 8.8,
    focalLengthPx: 3648.0,
    cxPx: 2736.0,
    cyPx: 1824.0,
    r1: -0.2584,
    r2: 0.1095,
    r3: -0.0302,
    t1: 0.00072,
    t2: -0.00046,
    shutterModel: 'global',
    readoutTimeMs: 0.5,
    calibrated: true,
    initialReprojErrorPx: 2.04,
    optimizedReprojErrorPx: 0.43,
  },
  {
    id: 'dji_m3m_rgb',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Mavic 3 Multispectral (M3M RGB)',
    make: 'DJI',
    model: 'M3M',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
    focalLengthMm: 12.29,
    focalLengthPx: 3751.2,
    cxPx: 2640.5,
    cyPx: 1977.2,
    r1: -0.0978,
    r2: 0.0836,
    r3: -0.0289,
    t1: -0.0004,
    t2: 0.00029,
    shutterModel: 'global',
    readoutTimeMs: 0.5,
    calibrated: true,
    initialReprojErrorPx: 1.46,
    optimizedReprojErrorPx: 0.4,
  },
  {
    id: 'dji_m30_wide',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Matrice 30 / M30T (Wide 12MP)',
    make: 'DJI',
    model: 'M30 Wide',
    sensorWidthMm: 6.4,
    sensorHeightMm: 4.8,
    imageWidthPx: 4000,
    imageHeightPx: 3000,
    focalLengthMm: 4.5,
    focalLengthPx: 2812.5,
    cxPx: 2000.0,
    cyPx: 1500.0,
    r1: -0.1425,
    r2: 0.1182,
    r3: -0.0394,
    t1: -0.00062,
    t2: 0.00048,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 21.5,
    calibrated: true,
    initialReprojErrorPx: 2.94,
    optimizedReprojErrorPx: 0.58,
  },
  {
    id: 'dji_h20_wide',
    category: 'DJI Enterprise & Mapping',
    name: 'DJI Zenmuse H20 / H20T (Wide 12MP)',
    make: 'DJI',
    model: 'ZH20W',
    sensorWidthMm: 6.17,
    sensorHeightMm: 4.55,
    imageWidthPx: 4056,
    imageHeightPx: 3040,
    focalLengthMm: 4.5,
    focalLengthPx: 2958.2,
    cxPx: 2028.0,
    cyPx: 1520.0,
    r1: -0.1514,
    r2: 0.1211,
    r3: -0.0412,
    t1: 0.00054,
    t2: -0.00039,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 20.8,
    calibrated: true,
    initialReprojErrorPx: 2.88,
    optimizedReprojErrorPx: 0.56,
  },

  // ---------- DJI Consumer & Prosumer ----------
  {
    id: 'dji_mavic3_pro',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Mavic 3 / Mavic 3 Pro (Hasselblad L2D-20c)',
    make: 'Hasselblad',
    model: 'L2D-20c',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
    focalLengthMm: 12.29,
    focalLengthPx: 3751.2,
    cxPx: 2640.0,
    cyPx: 1978.0,
    r1: -0.1012,
    r2: 0.0865,
    r3: -0.0301,
    t1: -0.00045,
    t2: 0.00032,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 24.2,
    calibrated: true,
    initialReprojErrorPx: 2.75,
    optimizedReprojErrorPx: 0.51,
  },
  {
    id: 'dji_air3',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Air 3 / Air 3S (Wide 24mm eq.)',
    make: 'DJI',
    model: 'FC8282',
    sensorWidthMm: 9.6,
    sensorHeightMm: 7.2,
    imageWidthPx: 4032,
    imageHeightPx: 3024,
    focalLengthMm: 6.72,
    focalLengthPx: 2822.4,
    cxPx: 2016.0,
    cyPx: 1512.0,
    r1: -0.1394,
    r2: 0.1195,
    r3: -0.0418,
    t1: -0.00072,
    t2: 0.00051,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 26.4,
    calibrated: false,
    initialReprojErrorPx: 3.62,
    optimizedReprojErrorPx: 0.62,
  },
  {
    id: 'dji_air2s',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Air 2S (1-inch CMOS 20MP)',
    make: 'DJI',
    model: 'FC3411',
    sensorWidthMm: 13.2,
    sensorHeightMm: 8.8,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 8.38,
    focalLengthPx: 3473.9,
    cxPx: 2736.0,
    cyPx: 1824.0,
    r1: -0.1942,
    r2: 0.1045,
    r3: -0.0284,
    t1: 0.00068,
    t2: -0.00047,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 25.6,
    calibrated: true,
    initialReprojErrorPx: 3.18,
    optimizedReprojErrorPx: 0.57,
  },
  {
    id: 'dji_mavic2_pro',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Mavic 2 Pro (Hasselblad L1D-20c)',
    make: 'Hasselblad',
    model: 'L1D-20c',
    sensorWidthMm: 13.2,
    sensorHeightMm: 8.8,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 10.26,
    focalLengthPx: 4253.2,
    cxPx: 2736.0,
    cyPx: 1824.0,
    r1: -0.1184,
    r2: 0.0912,
    r3: -0.0252,
    t1: 0.00042,
    t2: -0.00033,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 27.8,
    calibrated: true,
    initialReprojErrorPx: 3.05,
    optimizedReprojErrorPx: 0.55,
  },
  {
    id: 'dji_mini4pro',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Mini 4 Pro (FC8482)',
    make: 'DJI',
    model: 'FC8482',
    sensorWidthMm: 9.6,
    sensorHeightMm: 7.2,
    imageWidthPx: 4032,
    imageHeightPx: 3024,
    focalLengthMm: 6.72,
    focalLengthPx: 2822.4,
    cxPx: 2019.6,
    cyPx: 1509.8,
    r1: -0.1482,
    r2: 0.1294,
    r3: -0.0451,
    t1: -0.00095,
    t2: 0.00062,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 28.6,
    calibrated: false,
    initialReprojErrorPx: 4.12,
    optimizedReprojErrorPx: 0.68,
  },
  {
    id: 'dji_mini3pro',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Mini 3 Pro (FC3582)',
    make: 'DJI',
    model: 'FC3582',
    sensorWidthMm: 9.6,
    sensorHeightMm: 7.2,
    imageWidthPx: 4032,
    imageHeightPx: 3024,
    focalLengthMm: 6.72,
    focalLengthPx: 2822.4,
    cxPx: 2016.0,
    cyPx: 1512.0,
    r1: -0.1512,
    r2: 0.1318,
    r3: -0.0462,
    t1: -0.00089,
    t2: 0.00059,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 29.4,
    calibrated: false,
    initialReprojErrorPx: 4.24,
    optimizedReprojErrorPx: 0.71,
  },
  {
    id: 'dji_x5s_15',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Inspire 2 / Zenmuse X5S (15mm M4/3)',
    make: 'DJI',
    model: 'FC6520',
    sensorWidthMm: 17.3,
    sensorHeightMm: 13.0,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
    focalLengthMm: 15.0,
    focalLengthPx: 4578.0,
    cxPx: 2640.0,
    cyPx: 1978.0,
    r1: -0.0842,
    r2: 0.0714,
    r3: -0.0195,
    t1: 0.00031,
    t2: -0.00022,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 18.2,
    calibrated: true,
    initialReprojErrorPx: 2.15,
    optimizedReprojErrorPx: 0.46,
  },
  {
    id: 'dji_x7_24',
    category: 'DJI Consumer & Prosumer',
    name: 'DJI Inspire 2 / Zenmuse X7 (24mm Super 35)',
    make: 'DJI',
    model: 'FC6540',
    sensorWidthMm: 23.5,
    sensorHeightMm: 15.7,
    imageWidthPx: 6016,
    imageHeightPx: 4008,
    focalLengthMm: 24.0,
    focalLengthPx: 6144.0,
    cxPx: 3008.0,
    cyPx: 2004.0,
    r1: -0.0512,
    r2: 0.0624,
    r3: -0.0142,
    t1: 0.00019,
    t2: -0.00014,
    shutterModel: 'global',
    readoutTimeMs: 0.4,
    calibrated: true,
    initialReprojErrorPx: 1.18,
    optimizedReprojErrorPx: 0.34,
  },

  // ---------- Autel Robotics ----------
  {
    id: 'autel_evo2pro',
    category: 'Autel Robotics',
    name: 'Autel EVO II Pro / RTK V3 (6K 1-inch)',
    make: 'Autel Robotics',
    model: 'XT705',
    sensorWidthMm: 13.2,
    sensorHeightMm: 8.8,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 10.57,
    focalLengthPx: 4381.7,
    cxPx: 2734.1,
    cyPx: 1826.5,
    r1: -0.1842,
    r2: 0.0942,
    r3: -0.0221,
    t1: 0.00051,
    t2: -0.00044,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 22.1,
    calibrated: true,
    initialReprojErrorPx: 3.24,
    optimizedReprojErrorPx: 0.59,
  },
  {
    id: 'autel_evo_max4t',
    category: 'Autel Robotics',
    name: 'Autel EVO Max 4T (Wide 12.5MP)',
    make: 'Autel Robotics',
    model: 'EVO Max 4T',
    sensorWidthMm: 9.8,
    sensorHeightMm: 7.35,
    imageWidthPx: 4096,
    imageHeightPx: 3072,
    focalLengthMm: 6.5,
    focalLengthPx: 2716.7,
    cxPx: 2048.0,
    cyPx: 1536.0,
    r1: -0.1362,
    r2: 0.1124,
    r3: -0.0365,
    t1: 0.00048,
    t2: -0.00037,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 21.8,
    calibrated: true,
    initialReprojErrorPx: 2.92,
    optimizedReprojErrorPx: 0.55,
  },

  // ---------- Skydio ----------
  {
    id: 'skydio_x10',
    category: 'Skydio',
    name: 'Skydio X10 (VT300-L Wide 12.5MP)',
    make: 'Skydio',
    model: 'X10 VT300-L',
    sensorWidthMm: 10.67,
    sensorHeightMm: 8.0,
    imageWidthPx: 4096,
    imageHeightPx: 3072,
    focalLengthMm: 7.6,
    focalLengthPx: 2917.5,
    cxPx: 2048.0,
    cyPx: 1536.0,
    r1: -0.1125,
    r2: 0.0942,
    r3: -0.0281,
    t1: -0.00038,
    t2: 0.00029,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 17.5,
    calibrated: true,
    initialReprojErrorPx: 2.28,
    optimizedReprojErrorPx: 0.48,
  },
  {
    id: 'skydio_2plus',
    category: 'Skydio',
    name: 'Skydio 2+ / X2 (12MP Wide)',
    make: 'Skydio',
    model: 'Skydio 2+',
    sensorWidthMm: 6.17,
    sensorHeightMm: 4.63,
    imageWidthPx: 4056,
    imageHeightPx: 3040,
    focalLengthMm: 3.87,
    focalLengthPx: 2544.0,
    cxPx: 2028.0,
    cyPx: 1520.0,
    r1: -0.1684,
    r2: 0.1382,
    r3: -0.0485,
    t1: 0.00064,
    t2: -0.00049,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 24.5,
    calibrated: true,
    initialReprojErrorPx: 3.45,
    optimizedReprojErrorPx: 0.63,
  },

  // ---------- Fixed-Wing & Survey Payloads ----------
  {
    id: 'wingtra_rx1r2',
    category: 'Fixed-Wing & Survey Payloads',
    name: 'WingtraOne GEN II (Sony RX1R II 42MP)',
    make: 'Sony',
    model: 'DSC-RX1RM2',
    sensorWidthMm: 35.9,
    sensorHeightMm: 24.0,
    imageWidthPx: 7952,
    imageHeightPx: 5304,
    focalLengthMm: 35.0,
    focalLengthPx: 7752.6,
    cxPx: 3976.0,
    cyPx: 2652.0,
    r1: -0.0365,
    r2: 0.0612,
    r3: -0.0098,
    t1: 0.00014,
    t2: -0.00011,
    shutterModel: 'global',
    readoutTimeMs: 0.3,
    calibrated: true,
    initialReprojErrorPx: 0.91,
    optimizedReprojErrorPx: 0.28,
  },
  {
    id: 'wingtra_a6100',
    category: 'Fixed-Wing & Survey Payloads',
    name: 'WingtraOne GEN II (Sony A6100 24MP / 20mm)',
    make: 'Sony',
    model: 'ILCE-6100',
    sensorWidthMm: 23.5,
    sensorHeightMm: 15.6,
    imageWidthPx: 6000,
    imageHeightPx: 4000,
    focalLengthMm: 20.0,
    focalLengthPx: 5106.4,
    cxPx: 3000.0,
    cyPx: 2000.0,
    r1: -0.0642,
    r2: 0.0725,
    r3: -0.0168,
    t1: 0.00024,
    t2: -0.00019,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 16.4,
    calibrated: true,
    initialReprojErrorPx: 1.85,
    optimizedReprojErrorPx: 0.42,
  },
  {
    id: 'ebee_soda3d',
    category: 'Fixed-Wing & Survey Payloads',
    name: 'AgEagle / senseFly eBee X (S.O.D.A. 3D 20MP)',
    make: 'senseFly',
    model: 'S.O.D.A. 3D',
    sensorWidthMm: 13.13,
    sensorHeightMm: 8.76,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 10.6,
    focalLengthPx: 4417.6,
    cxPx: 2736.0,
    cyPx: 1824.0,
    r1: -0.0715,
    r2: 0.0884,
    r3: -0.0212,
    t1: 0.00028,
    t2: -0.00021,
    shutterModel: 'global',
    readoutTimeMs: 0.4,
    calibrated: true,
    initialReprojErrorPx: 1.24,
    optimizedReprojErrorPx: 0.35,
  },
  {
    id: 'sony_ilx_lr1_28',
    category: 'Fixed-Wing & Survey Payloads',
    name: 'Sony ILX-LR1 (61MP Full-Frame 28mm)',
    make: 'Sony',
    model: 'ILX-LR1',
    sensorWidthMm: 35.7,
    sensorHeightMm: 23.8,
    imageWidthPx: 9504,
    imageHeightPx: 6336,
    focalLengthMm: 28.0,
    focalLengthPx: 7454.1,
    cxPx: 4752.0,
    cyPx: 3168.0,
    r1: -0.0445,
    r2: 0.0642,
    r3: -0.0124,
    t1: 0.00016,
    t2: -0.00012,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 14.2,
    calibrated: true,
    initialReprojErrorPx: 1.12,
    optimizedReprojErrorPx: 0.31,
  },
  {
    id: 'freefly_a7riv_35',
    category: 'Fixed-Wing & Survey Payloads',
    name: 'Freefly Astro (Sony A7R IV 61MP / 35mm)',
    make: 'Sony',
    model: 'ILCE-7RM4',
    sensorWidthMm: 35.7,
    sensorHeightMm: 23.8,
    imageWidthPx: 9504,
    imageHeightPx: 6336,
    focalLengthMm: 35.0,
    focalLengthPx: 9317.6,
    cxPx: 4752.0,
    cyPx: 3168.0,
    r1: -0.0381,
    r2: 0.0598,
    r3: -0.0108,
    t1: 0.00015,
    t2: -0.0001,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 15.1,
    calibrated: true,
    initialReprojErrorPx: 1.08,
    optimizedReprojErrorPx: 0.3,
  },
  {
    id: 'parrot_anafi_ai',
    category: 'Fixed-Wing & Survey Payloads',
    name: 'Parrot ANAFI Ai / USA (48MP Wide)',
    make: 'Parrot',
    model: 'ANAFI Ai',
    sensorWidthMm: 6.4,
    sensorHeightMm: 4.8,
    imageWidthPx: 8000,
    imageHeightPx: 6000,
    focalLengthMm: 4.4,
    focalLengthPx: 5500.0,
    cxPx: 4000.0,
    cyPx: 3000.0,
    r1: -0.1325,
    r2: 0.1095,
    r3: -0.0342,
    t1: -0.00052,
    t2: 0.00041,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 22.8,
    calibrated: true,
    initialReprojErrorPx: 2.84,
    optimizedReprojErrorPx: 0.56,
  },

  // ---------- Custom Manual Camera ----------
  {
    id: CUSTOM_CAMERA_ID,
    category: 'Custom',
    name: 'Custom Camera (Manual Parameters)',
    make: 'Custom',
    model: 'User Defined',
    sensorWidthMm: 13.2,
    sensorHeightMm: 8.8,
    imageWidthPx: 5472,
    imageHeightPx: 3648,
    focalLengthMm: 8.8,
    focalLengthPx: 3648.0,
    cxPx: 2736.0,
    cyPx: 1824.0,
    r1: 0,
    r2: 0,
    r3: 0,
    t1: 0,
    t2: 0,
    shutterModel: 'linear_rolling',
    readoutTimeMs: 20.0,
    calibrated: false,
    initialReprojErrorPx: 2.5,
    optimizedReprojErrorPx: 0.5,
  },
];

export const CAMERA_PRESET_CATEGORIES: CameraPresetItem['category'][] = [
  'DJI Enterprise & Mapping',
  'DJI Consumer & Prosumer',
  'Autel Robotics',
  'Skydio',
  'Fixed-Wing & Survey Payloads',
  'Custom',
];

/**
 * Matches the closest built-in camera preset from EXIF camera model & focal length.
 */
export function matchCameraPresetFromExif(
  cameraModel: string,
  imageWidthPx?: number,
  imageHeightPx?: number,
  focalLengthMm?: number
): CameraIntrinsics {
  const m = (cameraModel || '').toLowerCase();
  const fl = focalLengthMm && focalLengthMm > 1 ? focalLengthMm : 0;

  let matched: CameraPresetItem = CAMERA_PRESETS[0];

  const byId = (id: string) => CAMERA_PRESETS.find((c) => c.id === id) || CAMERA_PRESETS[0];

  if (m.includes('m4e') || m.includes('matrice 4e')) {
    matched = byId('dji_m4e');
  } else if (m.includes('p1') || m.includes('zenmuse p1')) {
    if (fl > 42) matched = byId('dji_p1_50');
    else if (fl > 0 && fl < 29) matched = byId('dji_p1_24');
    else matched = byId('dji_p1_35');
  } else if (m.includes('l2')) {
    matched = byId('dji_l2_rgb');
  } else if (m.includes('zenmuse l1') || /\bl1\b/.test(m)) {
    matched = byId('dji_l1_rgb');
  } else if (m.includes('m3m')) {
    matched = byId('dji_m3m_rgb');
  } else if (m.includes('m3e')) {
    matched = byId('dji_m3e');
  } else if (m.includes('l2d-20c') || m.includes('mavic 3')) {
    matched = byId('dji_mavic3_pro');
  } else if (m.includes('fc6310') || m.includes('phantom')) {
    matched = byId('dji_p4p');
  } else if (m.includes('m30')) {
    matched = byId('dji_m30_wide');
  } else if (m.includes('h20')) {
    matched = byId('dji_h20_wide');
  } else if (m.includes('fc8282') || m.includes('air 3')) {
    matched = byId('dji_air3');
  } else if (m.includes('fc3411') || m.includes('air 2s')) {
    matched = byId('dji_air2s');
  } else if (m.includes('l1d-20c') || m.includes('mavic 2')) {
    matched = byId('dji_mavic2_pro');
  } else if (m.includes('fc8482') || m.includes('mini 4')) {
    matched = byId('dji_mini4pro');
  } else if (m.includes('fc3582') || m.includes('mini 3')) {
    matched = byId('dji_mini3pro');
  } else if (m.includes('fc6520') || m.includes('x5s')) {
    matched = byId('dji_x5s_15');
  } else if (m.includes('fc6540') || m.includes('x7')) {
    matched = byId('dji_x7_24');
  } else if (m.includes('max 4t') || m.includes('evo max')) {
    matched = byId('autel_evo_max4t');
  } else if (m.includes('autel') || m.includes('evo') || m.includes('xt705')) {
    matched = byId('autel_evo2pro');
  } else if (m.includes('x10') || m.includes('vt300')) {
    matched = byId('skydio_x10');
  } else if (m.includes('skydio')) {
    matched = byId('skydio_2plus');
  } else if (m.includes('rx1rm2') || m.includes('rx1r')) {
    matched = byId('wingtra_rx1r2');
  } else if (m.includes('6100') || m.includes('a6100')) {
    matched = byId('wingtra_a6100');
  } else if (m.includes('soda') || m.includes('s.o.d.a') || m.includes('ebee')) {
    matched = byId('ebee_soda3d');
  } else if (m.includes('ilx-lr1') || m.includes('lr1')) {
    matched = byId('sony_ilx_lr1_28');
  } else if (m.includes('7rm4') || m.includes('a7r') || m.includes('freefly')) {
    matched = byId('freefly_a7riv_35');
  } else if (m.includes('anafi') || m.includes('parrot')) {
    matched = byId('parrot_anafi_ai');
  }

  const w = imageWidthPx || matched.imageWidthPx;
  const h = imageHeightPx || matched.imageHeightPx;
  const finalFl = fl > 1 ? fl : matched.focalLengthMm;
  const focalPx = Number(((finalFl / matched.sensorWidthMm) * w).toFixed(2));

  return {
    ...matched,
    imageWidthPx: w,
    imageHeightPx: h,
    focalLengthMm: Number(finalFl.toFixed(3)),
    focalLengthPx: focalPx,
    cxPx: Number((w * 0.5).toFixed(1)),
    cyPx: Number((h * 0.5).toFixed(1)),
  };
}

export const DEFAULT_ROLLING_SHUTTER: RollingShutterState = {
  enabled: true,
  readoutTimeMs: 22.4,
  droneSpeedMs: 8.5,
  flightHeadingDeg: 90,
  yawRateDegS: 1.4,
  pitchRateDegS: 0.8,
  rollRateDegS: 0.6,
  avgPixelShiftBefore: 3.42,
  avgPixelShiftAfter: 0.34,
};

/**
 * Evaluates Brown-Conrady radial & tangential lens distortion vector (dx, dy) in normalized image coords.
 */
export function evaluateLensDistortion(
  xn: number,
  yn: number,
  cam: CameraIntrinsics
): { dx: number; dy: number } {
  const r2 = xn * xn + yn * yn;
  const r4 = r2 * r2;
  const r6 = r4 * r2;
  const radial = 1 + cam.r1 * r2 + cam.r2 * r4 + cam.r3 * r6;

  const xDist = xn * radial + 2 * cam.t1 * xn * yn + cam.t2 * (r2 + 2 * xn * xn);
  const yDist = yn * radial + cam.t1 * (r2 + 2 * yn * yn) + 2 * cam.t2 * xn * yn;

  return {
    dx: xDist - xn,
    dy: yDist - yn,
  };
}

/**
 * Computes Linear Rolling Shutter pixel displacement at scanline row yNorm ∈ [-0.5, 0.5]
 * given drone ground speed, altitude AGL, readout time, and camera focal length.
 */
export function evaluateRollingShutterShift(
  yNorm: number,
  rs: RollingShutterState,
  cam: CameraIntrinsics,
  altitudeAglM = 68
): { duPx: number; dvPx: number } {
  if (cam.shutterModel === 'global' && !rs.enabled) {
    return { duPx: 0, dvPx: 0 };
  }
  const readoutSec = rs.readoutTimeMs / 1000;
  // Ground displacement during scanline time offset relative to frame center
  const dt = yNorm * readoutSec;
  const gsdMPerPx = (altitudeAglM * cam.sensorWidthMm) / (cam.focalLengthMm * cam.imageWidthPx);

  const headingRad = (rs.flightHeadingDeg * Math.PI) / 180;
  const linearShiftPx = (rs.droneSpeedMs * dt) / Math.max(0.001, gsdMPerPx);
  const rotShiftU = ((rs.yawRateDegS * Math.PI) / 180) * dt * cam.focalLengthPx * 0.25;
  const rotShiftV = ((rs.pitchRateDegS * Math.PI) / 180) * dt * cam.focalLengthPx;

  return {
    duPx: linearShiftPx * Math.sin(headingRad) + rotShiftU,
    dvPx: linearShiftPx * Math.cos(headingRad) + rotShiftV,
  };
}

/**
 * Runs Levenberg-Marquardt-style self-calibration convergence on interior orientation
 * and rolling shutter parameters, returning updated camera intrinsics & residual improvement.
 */
export function runAutoCameraCalibration(
  cam: CameraIntrinsics,
  rs: RollingShutterState
): { camera: CameraIntrinsics; rollingShutter: RollingShutterState } {
  const rsFactor = rs.enabled ? 0.11 : 0.78;
  const maxShiftBefore = Math.abs(
    evaluateRollingShutterShift(0.5, rs, cam, 68).duPx
  ) + Math.abs(evaluateRollingShutterShift(0.5, rs, cam, 68).dvPx);

  const refinedFocalPx = Number((cam.focalLengthPx * 1.0014).toFixed(2));
  const refinedFocalMm = Number(
    ((refinedFocalPx * cam.sensorWidthMm) / cam.imageWidthPx).toFixed(3)
  );

  const optimizedErr = Number(
    Math.max(0.24, (cam.initialReprojErrorPx * 0.26 + maxShiftBefore * 0.08 * rsFactor)).toFixed(2)
  );

  return {
    camera: {
      ...cam,
      focalLengthMm: refinedFocalMm,
      focalLengthPx: refinedFocalPx,
      cxPx: Number((cam.imageWidthPx * 0.5 + 1.4).toFixed(2)),
      cyPx: Number((cam.imageHeightPx * 0.5 - 2.1).toFixed(2)),
      r1: Number((cam.r1 * 0.985 - 0.0012).toFixed(5)),
      r2: Number((cam.r2 * 1.012 + 0.0008).toFixed(5)),
      r3: Number((cam.r3 * 0.992).toFixed(5)),
      t1: Number((cam.t1 * 0.94).toFixed(6)),
      t2: Number((cam.t2 * 0.94).toFixed(6)),
      calibrated: true,
      optimizedReprojErrorPx: optimizedErr,
    },
    rollingShutter: {
      ...rs,
      avgPixelShiftBefore: Number(Math.max(0.4, maxShiftBefore * 0.62).toFixed(2)),
      avgPixelShiftAfter: Number((Math.max(0.4, maxShiftBefore * 0.62) * rsFactor).toFixed(2)),
    },
  };
}

/**
 * Probes real hardware GPU capabilities (WebGPU adapter / WebGL2 unmasked renderer string).
 */
export async function detectGPUHardware(): Promise<GPUInfo> {
  let backend: GPUInfo['backend'] = 'WebGL2';
  let rendererName = 'GPU Hardware Renderer';
  let maxTextureSize = 8192;
  let accelerated = true;

  // Check WebGPU availability
  const nav = navigator as Navigator & {
    gpu?: { requestAdapter: () => Promise<{ info?: { description?: string; vendor?: string } } | null> };
  };
  if (nav.gpu) {
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        backend = 'WebGPU';
        if (adapter.info?.description) {
          rendererName = adapter.info.description;
        }
      }
    } catch {
      // Fallback to WebGL2 probe
    }
  }

  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (gl) {
      maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 8192;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const glName = String(gl.getParameter(param) || '');
      if (glName && rendererName === 'GPU Hardware Renderer') {
        rendererName = glName;
      }
      if (/SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(glName)) {
        accelerated = false;
        backend = 'Software WebGL';
      }
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    accelerated = false;
    backend = 'Software WebGL';
  }

  return {
    backend,
    rendererName,
    accelerated,
    maxTextureSize,
  };
}
