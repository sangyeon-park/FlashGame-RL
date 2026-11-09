'use strict';
// Ruffle web (wasm32) math: Rust std links the `libm` crate (musl/FreeBSD msun).
// sin/cos come from the CLOP port; atan/atan2 are ported here operation for operation.
const { sin, cos, acos } = require('../../clop/web_math.cjs');

const f = new Float64Array(1), u = new Uint32Array(f.buffer);
const hi = x => { f[0] = x; return u[1]; }, lo = x => { f[0] = x; return u[0]; };

const ATANHI = [4.63647609000806093515e-01, 7.85398163397448278999e-01, 9.82793723247329054082e-01, 1.57079632679489655800e+00];
const ATANLO = [2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17, 6.12323399573676603587e-17];
const AT = [3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01, -1.11111104054623557880e-01,
  9.09088713343650656196e-02, -7.69187620504482999495e-02, 6.66107313738753120669e-02, -5.83357013379057348645e-02,
  4.97687799461593236017e-02, -3.65315727442169155270e-02, 1.62858201153657823623e-02];

function atan(x) {
  let ix = hi(x);
  const sign = ix >>> 31;
  ix &= 0x7fffffff;
  if (ix >= 0x44100000) {
    if (Number.isNaN(x)) return x;
    const z = ATANHI[3] + 7.52316384526264005099991383822e-37;
    return sign ? -z : z;
  }
  let id;
  if (ix < 0x3fdc0000) {
    if (ix < 0x3e400000) return x;
    id = -1;
  } else {
    x = Math.abs(x);
    if (ix < 0x3ff30000) {
      if (ix < 0x3fe60000) { id = 0; x = (2.0 * x - 1.0) / (2.0 + x); }
      else { id = 1; x = (x - 1.0) / (x + 1.0); }
    } else if (ix < 0x40038000) { id = 2; x = (x - 1.5) / (1.0 + 1.5 * x); }
    else { id = 3; x = -1.0 / x; }
  }
  const z = x * x, w = z * z;
  const s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
  const s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
  if (id < 0) return x - x * (s1 + s2);
  const r = ATANHI[id] - ((x * (s1 + s2) - ATANLO[id]) - x);
  return sign ? -r : r;
}

const PI = 3.1415926535897931160E+00, PI_LO = 1.2246467991473531772E-16;
function atan2(y, x) {
  if (Number.isNaN(x) || Number.isNaN(y)) return x + y;
  let ix = hi(x); const lx = lo(x);
  let iy = hi(y); const ly = lo(y);
  if ((((ix - 0x3ff00000) >>> 0) | lx) === 0) return atan(y);
  const m = ((iy >>> 31) & 1) | ((ix >>> 30) & 2);
  ix &= 0x7fffffff; iy &= 0x7fffffff;
  if ((iy | ly) === 0) return m <= 1 ? y : (m === 2 ? PI : -PI);
  if ((ix | lx) === 0) return m & 1 ? -PI / 2 : PI / 2;
  if (ix === 0x7ff00000) {
    if (iy === 0x7ff00000) return [PI / 4, -PI / 4, 3 * PI / 4, -3 * PI / 4][m];
    return [0.0, -0.0, PI, -PI][m];
  }
  if (((ix + (64 << 20)) >>> 0) < iy || iy === 0x7ff00000) return m & 1 ? -PI / 2 : PI / 2;
  const z = (m & 2) && ((iy + (64 << 20)) >>> 0) < ix ? 0.0 : atan(Math.abs(y / x));
  switch (m) {
    case 0: return z;
    case 1: return -z;
    case 2: return PI - (z - PI_LO);
    default: return (z - PI_LO) - PI;
  }
}

// cbrt only feeds stroke-curve hit tests (shape.cjs solveCubic); count uses so a parity gap is visible.
const usage = { cbrt: 0 };
function cbrt(x) { usage.cbrt++; return Math.cbrt(x); }

module.exports = { sin, cos, acos, cbrt, atan, atan2, usage };
