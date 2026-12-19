export interface ParsedExifData {
  make?: string;
  model?: string;
  focalLengthMm?: number;
  lat?: number;
  lon?: number;
  altitudeM?: number;
  dateTime?: string;
}

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  for (let i = 0; i < length; i++) {
    const c = view.getUint8(offset + i);
    if (c === 0) break;
    out += String.fromCharCode(c);
  }
  return out.trim();
}

function readRational(view: DataView, offset: number, littleEndian: boolean): number {
  const num = view.getUint32(offset, littleEndian);
  const den = view.getUint32(offset + 4, littleEndian);
  return den === 0 ? 0 : num / den;
}

function dmsToDecimal(deg: number, min: number, sec: number, ref: string): number {
  let val = deg + min / 60 + sec / 3600;
  if (ref === 'S' || ref === 'W') val = -val;
  return val;
}

/**
 * Pure TypeScript JPEG EXIF binary parser (reads GPS Lat/Lon/Alt, FocalLength, Make, Model).
 * Works cleanly in both browser and Electron with zero native dependencies.
 */
export function parseJpegExif(buffer: ArrayBuffer): ParsedExifData {
  const result: ParsedExifData = {};
  try {
    const view = new DataView(buffer);
    if (view.byteLength < 12 || view.getUint16(0, false) !== 0xffd8) {
      return result;
    }

    let offset = 2;
    while (offset + 4 < view.byteLength) {
      const marker = view.getUint16(offset, false);
      offset += 2;
      if (marker === 0xffe1) {
        // APP1 EXIF segment
        const header = readAscii(view, offset + 2, 6);
        if (header !== 'Exif') return result;

        const tiffStart = offset + 8;
        const endianMark = view.getUint16(tiffStart, false);
        const littleEndian = endianMark === 0x4949;
        const firstIfdOffset = view.getUint32(tiffStart + 4, littleEndian);
        const ifd0Start = tiffStart + firstIfdOffset;

        let exifIfdPtr = 0;
        let gpsIfdPtr = 0;

        const entries0 = view.getUint16(ifd0Start, littleEndian);
        for (let i = 0; i < entries0; i++) {
          const entry = ifd0Start + 2 + i * 12;
          if (entry + 12 > view.byteLength) break;
          const tag = view.getUint16(entry, littleEndian);
          const count = view.getUint32(entry + 4, littleEndian);
          const valueOffset = view.getUint32(entry + 8, littleEndian);

          if (tag === 0x010f) {
            // Make
            const addr = count > 4 ? tiffStart + valueOffset : entry + 8;
            result.make = readAscii(view, addr, count);
          } else if (tag === 0x0110) {
            // Model
            const addr = count > 4 ? tiffStart + valueOffset : entry + 8;
            result.model = readAscii(view, addr, count);
          } else if (tag === 0x0132) {
            // DateTime
            const addr = count > 4 ? tiffStart + valueOffset : entry + 8;
            result.dateTime = readAscii(view, addr, count);
          } else if (tag === 0x8769) {
            exifIfdPtr = tiffStart + valueOffset;
          } else if (tag === 0x8825) {
            gpsIfdPtr = tiffStart + valueOffset;
          }
        }

        // Parse EXIF SubIFD for FocalLength
        if (exifIfdPtr > 0 && exifIfdPtr + 2 < view.byteLength) {
          const exifEntries = view.getUint16(exifIfdPtr, littleEndian);
          for (let i = 0; i < exifEntries; i++) {
            const entry = exifIfdPtr + 2 + i * 12;
            if (entry + 12 > view.byteLength) break;
            const tag = view.getUint16(entry, littleEndian);
            const valueOffset = view.getUint32(entry + 8, littleEndian);
            if (tag === 0x920a) {
              // FocalLength (rational)
              const fl = readRational(view, tiffStart + valueOffset, littleEndian);
              if (fl > 0 && fl < 500) result.focalLengthMm = Number(fl.toFixed(2));
            }
          }
        }

        // Parse GPS SubIFD
        if (gpsIfdPtr > 0 && gpsIfdPtr + 2 < view.byteLength) {
          const gpsEntries = view.getUint16(gpsIfdPtr, littleEndian);
          let latRef = 'N';
          let lonRef = 'E';
          let altRef = 0;
          let latDms: [number, number, number] | null = null;
          let lonDms: [number, number, number] | null = null;
          let altVal: number | null = null;

          for (let i = 0; i < gpsEntries; i++) {
            const entry = gpsIfdPtr + 2 + i * 12;
            if (entry + 12 > view.byteLength) break;
            const tag = view.getUint16(entry, littleEndian);
            const valueOffset = view.getUint32(entry + 8, littleEndian);

            if (tag === 0x0001) {
              latRef = readAscii(view, entry + 8, 2);
            } else if (tag === 0x0002) {
              const addr = tiffStart + valueOffset;
              if (addr + 24 <= view.byteLength) {
                latDms = [
                  readRational(view, addr, littleEndian),
                  readRational(view, addr + 8, littleEndian),
                  readRational(view, addr + 16, littleEndian),
                ];
              }
            } else if (tag === 0x0003) {
              lonRef = readAscii(view, entry + 8, 2);
            } else if (tag === 0x0004) {
              const addr = tiffStart + valueOffset;
              if (addr + 24 <= view.byteLength) {
                lonDms = [
                  readRational(view, addr, littleEndian),
                  readRational(view, addr + 8, littleEndian),
                  readRational(view, addr + 16, littleEndian),
                ];
              }
            } else if (tag === 0x0005) {
              altRef = view.getUint8(entry + 8);
            } else if (tag === 0x0006) {
              const addr = tiffStart + valueOffset;
              if (addr + 8 <= view.byteLength) {
                altVal = readRational(view, addr, littleEndian);
              }
            }
          }

          if (latDms) result.lat = dmsToDecimal(latDms[0], latDms[1], latDms[2], latRef);
          if (lonDms) result.lon = dmsToDecimal(lonDms[0], lonDms[1], lonDms[2], lonRef);
          if (altVal !== null) result.altitudeM = altRef === 1 ? -altVal : altVal;
        }
        return result;
      } else if ((marker & 0xff00) !== 0xff00) {
        break;
      } else {
        const size = view.getUint16(offset, false);
        offset += size;
      }
    }
  } catch {
    // Graceful fallback if non-standard JPEG
  }
  return result;
}
