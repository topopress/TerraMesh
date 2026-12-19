export interface ParsedExifData {
  make?: string;
  model?: string;
  focalLengthMm?: number;
  focalLength35mm?: number;
  lat?: number;
  lon?: number;
  altitudeM?: number;
  relativeAltitudeM?: number;
  gimbalYawDeg?: number;
  flightYawDeg?: number;
  gimbalPitchDeg?: number;
  gimbalRollDeg?: number;
  dateTime?: string;
}

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  const maxLen = Math.min(length, view.byteLength - offset);
  for (let i = 0; i < maxLen; i++) {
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

function parseXmpNumericTag(xmp: string, tagNames: string[]): number | undefined {
  for (const name of tagNames) {
    // Attribute form: drone-dji:RelativeAltitude="+68.40"
    const attrRe = new RegExp(`(?:[\\w-]+:)?${name}\\s*=\\s*["']([+-]?\\d+(?:\\.\\d+)?)["']`, 'i');
    const attrMatch = xmp.match(attrRe);
    if (attrMatch) {
      const val = parseFloat(attrMatch[1]);
      if (Number.isFinite(val)) return val;
    }
    // Element form: <drone-dji:RelativeAltitude>+68.40</drone-dji:RelativeAltitude>
    const elemRe = new RegExp(`<(?:[\\w-]+:)?${name}[^>]*>\\s*([+-]?\\d+(?:\\.\\d+)?)\\s*<`, 'i');
    const elemMatch = xmp.match(elemRe);
    if (elemMatch) {
      const val = parseFloat(elemMatch[1]);
      if (Number.isFinite(val)) return val;
    }
  }
  return undefined;
}

/**
 * Pure TypeScript JPEG EXIF + Drone XMP binary parser.
 * Extracts GPS Lat/Lon/Alt, FocalLength, FocalLengthIn35mmFilm, Make, Model, DateTime,
 * and DJI/Autel/standard XMP flight attitude & AGL tags (RelativeAltitude, GimbalYawDegree, etc.).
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
    let parsedExif = false;
    let parsedXmp = false;

    while (offset + 4 < view.byteLength) {
      const marker = view.getUint16(offset, false);
      offset += 2;

      // Start of Scan (image payload begins) or EOI
      if (marker === 0xffda || marker === 0xffd9) {
        break;
      }
      if ((marker & 0xff00) !== 0xff00) {
        break;
      }

      const segmentSize = view.getUint16(offset, false);
      if (segmentSize < 2 || offset + segmentSize > view.byteLength) {
        break;
      }

      if (marker === 0xffe1) {
        const header6 = readAscii(view, offset + 2, 6);
        if (!parsedExif && header6 === 'Exif') {
          parsedExif = true;
          const tiffStart = offset + 8;
          if (tiffStart + 8 <= view.byteLength) {
            const endianMark = view.getUint16(tiffStart, false);
            const littleEndian = endianMark === 0x4949;
            const firstIfdOffset = view.getUint32(tiffStart + 4, littleEndian);
            const ifd0Start = tiffStart + firstIfdOffset;

            let exifIfdPtr = 0;
            let gpsIfdPtr = 0;

            if (ifd0Start + 2 <= view.byteLength) {
              const entries0 = view.getUint16(ifd0Start, littleEndian);
              for (let i = 0; i < entries0; i++) {
                const entry = ifd0Start + 2 + i * 12;
                if (entry + 12 > view.byteLength) break;
                const tag = view.getUint16(entry, littleEndian);
                const count = view.getUint32(entry + 4, littleEndian);
                const valueOffset = view.getUint32(entry + 8, littleEndian);

                if (tag === 0x010f) {
                  const addr = count > 4 ? tiffStart + valueOffset : entry + 8;
                  result.make = readAscii(view, addr, count);
                } else if (tag === 0x0110) {
                  const addr = count > 4 ? tiffStart + valueOffset : entry + 8;
                  result.model = readAscii(view, addr, count);
                } else if (tag === 0x0132) {
                  const addr = count > 4 ? tiffStart + valueOffset : entry + 8;
                  result.dateTime = readAscii(view, addr, count);
                } else if (tag === 0x8769) {
                  exifIfdPtr = tiffStart + valueOffset;
                } else if (tag === 0x8825) {
                  gpsIfdPtr = tiffStart + valueOffset;
                }
              }
            }

            // Parse EXIF SubIFD for FocalLength & FocalLengthIn35mmFilm
            if (exifIfdPtr > 0 && exifIfdPtr + 2 < view.byteLength) {
              const exifEntries = view.getUint16(exifIfdPtr, littleEndian);
              for (let i = 0; i < exifEntries; i++) {
                const entry = exifIfdPtr + 2 + i * 12;
                if (entry + 12 > view.byteLength) break;
                const tag = view.getUint16(entry, littleEndian);
                const valueOffset = view.getUint32(entry + 8, littleEndian);
                if (tag === 0x920a) {
                  const addr = tiffStart + valueOffset;
                  if (addr + 8 <= view.byteLength) {
                    const fl = readRational(view, addr, littleEndian);
                    if (fl > 0 && fl < 500) result.focalLengthMm = Number(fl.toFixed(2));
                  }
                } else if (tag === 0xa405) {
                  // FocalLengthIn35mmFilm (SHORT inline)
                  const fl35 = view.getUint16(entry + 8, littleEndian);
                  if (fl35 >= 8 && fl35 <= 600) {
                    result.focalLength35mm = fl35;
                  }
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
          }
        } else if (!parsedXmp) {
          // Check for XMP APP1 packet ("http://ns.adobe.com/xap/1.0/\0")
          const xmpHeader = readAscii(view, offset + 2, 29);
          if (xmpHeader.startsWith('http://ns.adobe.com/xap/1.0/')) {
            parsedXmp = true;
            const payloadStart = offset + 2 + 29;
            const payloadLen = Math.max(0, segmentSize - 2 - 29);
            const xmpBytes = new Uint8Array(buffer, payloadStart, payloadLen);
            const xmpStr = new TextDecoder('utf-8', { fatal: false }).decode(xmpBytes);

            const relAlt = parseXmpNumericTag(xmpStr, ['RelativeAltitude', 'AboveGroundAltitude']);
            if (relAlt !== undefined && relAlt > 1 && relAlt < 2000) {
              result.relativeAltitudeM = relAlt;
            }
            const absAlt = parseXmpNumericTag(xmpStr, ['AbsoluteAltitude']);
            if (absAlt !== undefined && result.altitudeM === undefined) {
              result.altitudeM = absAlt;
            }
            const gimbalYaw = parseXmpNumericTag(xmpStr, ['GimbalYawDegree', 'CameraYaw']);
            if (gimbalYaw !== undefined) result.gimbalYawDeg = gimbalYaw;
            const flightYaw = parseXmpNumericTag(xmpStr, ['FlightYawDegree', 'Yaw']);
            if (flightYaw !== undefined) result.flightYawDeg = flightYaw;
            const gimbalPitch = parseXmpNumericTag(xmpStr, ['GimbalPitchDegree', 'CameraPitch']);
            if (gimbalPitch !== undefined) result.gimbalPitchDeg = gimbalPitch;
            const gimbalRoll = parseXmpNumericTag(xmpStr, ['GimbalRollDegree', 'CameraRoll']);
            if (gimbalRoll !== undefined) result.gimbalRollDeg = gimbalRoll;
          }
        }

        if (parsedExif && parsedXmp) {
          break;
        }
      }

      offset += segmentSize;
    }
  } catch {
    // Graceful fallback if non-standard JPEG
  }
  return result;
}
