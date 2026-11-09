// Dad 'n Me headless AVM1 engine (C++ port of games/dadnme/*.cjs). Shared by the host build (GCC) and
// the CUDA kernel (NVRTC): no STL, no allocation outside the per-environment arena, -ffp-contract=off.
#pragma once
#ifdef __CUDACC__
#define HD __device__ __noinline__
#define HDI __device__ __forceinline__
#else
#include <stdint.h>
#include <string.h>
#include <math.h>
#define HD static
#define HDI static inline
#endif
#include "names.h"

typedef int i32;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
typedef unsigned char u8;

// ---------------------------------------------------------------------------------------- bits
HDI u64 dbits(double d) {
#ifdef __CUDACC__
  return (u64)__double_as_longlong(d);
#else
  u64 u; memcpy(&u, &d, 8); return u;
#endif
}
HDI double bitsd(u64 u) {
#ifdef __CUDACC__
  return __longlong_as_double((long long)u);
#else
  double d; memcpy(&d, &u, 8); return d;
#endif
}
HDI float bitsf(i32 u) {
#ifdef __CUDACC__
  return __int_as_float(u);
#else
  float f; memcpy(&f, &u, 4); return f;
#endif
}
HDI bool isNaN(double d) { return d != d; }
HDI bool isFinite(double d) { return !isNaN(d) && d != 1.0 / 0.0 && d != -1.0 / 0.0; }
HDI double fr(double x) { return (double)(float)x; }
HDI double dfloor(double x) { return floor(x); }
HDI double dtrunc(double x) { return trunc(x); }
HD i32 toInt32(double x) {
  if (!isFinite(x)) return 0;
  double t = trunc(x);
  if (t >= -2147483648.0 && t <= 2147483647.0) return (i32)t;
  t = fmod(t, 4294967296.0);
  if (t < 0) t += 4294967296.0;
  return (i32)(u32)(u64)t;
}
HDI u32 toUint32(double x) { return (u32)toInt32(x); }
HDI i32 asI32(double x) {  // Rust `f64 as i32`
  if (isNaN(x)) return 0;
  if (x >= 2147483647.0) return 2147483647;
  if (x <= -2147483648.0) return (i32)0x80000000;
  return (i32)trunc(x);
}
HD i32 roundTiesEven(double f) {
  double fl = floor(f), diff = f - fl;
  if (diff < 0.5) return (i32)fl;
  if (diff > 0.5) return (i32)(fl + 1);
  return fmod(fl, 2.0) == 0 ? (i32)fl : (i32)(fl + 1);
}
HD i32 roundToI32(float f) {
  double d = (double)f;
  if (!isFinite(d)) return 0;
  if (d >= 2147483648.0 || d < -2147483648.0) return (i32)0x80000000;
  return roundTiesEven(d);
}
HDI i32 twipsFromPixels(double p) { return asI32(p * 20); }
HDI double rustRound(double x) { return x < 0 ? -floor(-x + 0.5) : floor(x + 0.5); }

// ---------------------------------------------------------------------------------------- libm (Rust libm / musl)
namespace lm {
HDI u32 hi(double x) { return (u32)(dbits(x) >> 32); }
HDI u32 lo(double x) { return (u32)dbits(x); }
HDI double fromWords(u32 h, u32 l) { return bitsd(((u64)h << 32) | l); }
#define S1 -1.66666666666666324348e-01
#define S2 8.33333333332248946124e-03
#define S3 -1.98412698298579493134e-04
#define S4 2.75573137070700676789e-06
#define S5 -2.50507602534068634195e-08
#define S6 1.58969099521155010221e-10
#define C1 4.16666666666666019037e-02
#define C2 -1.38888888888741095749e-03
#define C3 2.48015872894767294178e-05
#define C4 -2.75573143513906633035e-07
#define C5 2.08757232129817482790e-09
#define C6 -1.13596475577881948265e-11
HD double kSin(double x, double y, int iy) {
  double z = x * x, w = z * z, r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6), v = z * x;
  return iy == 0 ? x + v * (S1 + z * r) : x - ((z * (0.5 * y - v * r) - y) - v * S1);
}
HD double kCos(double x, double y) {
  double z = x * x, w = z * z, r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6)), hz = 0.5 * z, ww = 1.0 - hz;
  return ww + (((1.0 - ww) - hz) + (z * r - x * y));
}
#define TOINT (1.5 / 2.2204460492503131e-16)
#define INV_PIO2 6.36619772367581382433e-01
#define PIO2_1 1.57079632673412561417e+00
#define PIO2_1T 6.07710050650619224932e-11
#define PIO2_2 6.07710050630396597660e-11
#define PIO2_2T 2.02226624879595063154e-21
#define PIO2_3 2.02226624871116645580e-21
#define PIO2_3T 8.47842766036889956997e-32
HD int medium(double x, u32 ix, double *y0, double *y1) {
  double fn = (x * INV_PIO2 + TOINT) - TOINT;
  int n = (int)fn;
  u32 ex = ix >> 20;
  double r = x - fn * PIO2_1, w = fn * PIO2_1T;
  *y0 = r - w;
  u32 ey = (hi(*y0) >> 20) & 0x7ff;
  if ((int)ex - (int)ey > 16) {
    double t = r; w = fn * PIO2_2; r = t - w; w = fn * PIO2_2T - ((t - r) - w); *y0 = r - w;
    ey = (hi(*y0) >> 20) & 0x7ff;
    if ((int)ex - (int)ey > 49) { t = r; w = fn * PIO2_3; r = t - w; w = fn * PIO2_3T - ((t - r) - w); *y0 = r - w; }
  }
  *y1 = (r - *y0) - w;
  return n;
}
HD int multiple(double x, int k, double *y0, double *y1) {
  if (hi(x) >> 31) { double z = x + k * PIO2_1; *y0 = z + k * PIO2_1T; *y1 = (z - *y0) + k * PIO2_1T; return -k; }
  double z = x - k * PIO2_1; *y0 = z - k * PIO2_1T; *y1 = (z - *y0) - k * PIO2_1T; return k;
}
HD int remPio2(double x, double *y0, double *y1, bool *ok) {
  u32 ix = hi(x) & 0x7fffffff;
  if (ix <= 0x400f6a7a) { if ((ix & 0xfffff) == 0x921fb) return medium(x, ix, y0, y1); return multiple(x, ix <= 0x4002d97c ? 1 : 2, y0, y1); }
  if (ix <= 0x401c463b) {
    if (ix <= 0x4015fdbc) return ix == 0x4012d97c ? medium(x, ix, y0, y1) : multiple(x, 3, y0, y1);
    return ix == 0x401921fb ? medium(x, ix, y0, y1) : multiple(x, 4, y0, y1);
  }
  if (ix < 0x413921fb) return medium(x, ix, y0, y1);
  *ok = false; *y0 = 0; *y1 = 0; return 0;
}
HD double sin_(double x, bool *ok) {
  u32 ix = hi(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return ix < 0x3e500000 ? x : kSin(x, 0, 0);
  if (ix >= 0x7ff00000) return x - x;
  double y0, y1; int n = remPio2(x, &y0, &y1, ok);
  switch (n & 3) { case 0: return kSin(y0, y1, 1); case 1: return kCos(y0, y1); case 2: return -kSin(y0, y1, 1); default: return -kCos(y0, y1); }
}
HD double cos_(double x, bool *ok) {
  u32 ix = hi(x) & 0x7fffffff;
  if (ix <= 0x3fe921fb) return ix < 0x3e46a09e ? 1.0 : kCos(x, 0);
  if (ix >= 0x7ff00000) return x - x;
  double y0, y1; int n = remPio2(x, &y0, &y1, ok);
  switch (n & 3) { case 0: return kCos(y0, y1); case 1: return -kSin(y0, y1, 1); case 2: return -kCos(y0, y1); default: return kSin(y0, y1, 1); }
}
HD double atan_(double x) {
  const double ATANHI[4] = {4.63647609000806093515e-01, 7.85398163397448278999e-01, 9.82793723247329054082e-01, 1.57079632679489655800e+00};
  const double ATANLO[4] = {2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17, 6.12323399573676603587e-17};
  const double AT[11] = {3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01,
    -1.11111104054623557880e-01, 9.09088713343650656196e-02, -7.69187620504482999495e-02, 6.66107313738753120669e-02,
    -5.83357013379057348645e-02, 4.97687799461593236017e-02, -3.65315727442169155270e-02, 1.62858201153657823623e-02};
  u32 ix = hi(x);
  u32 sign = ix >> 31;
  ix &= 0x7fffffff;
  if (ix >= 0x44100000) {
    if (isNaN(x)) return x;
    double z = ATANHI[3] + 7.52316384526264005099991383822e-37;
    return sign ? -z : z;
  }
  int id;
  if (ix < 0x3fdc0000) {
    if (ix < 0x3e400000) return x;
    id = -1;
  } else {
    x = fabs(x);
    if (ix < 0x3ff30000) {
      if (ix < 0x3fe60000) { id = 0; x = (2.0 * x - 1.0) / (2.0 + x); }
      else { id = 1; x = (x - 1.0) / (x + 1.0); }
    } else if (ix < 0x40038000) { id = 2; x = (x - 1.5) / (1.0 + 1.5 * x); }
    else { id = 3; x = -1.0 / x; }
  }
  double z = x * x, w = z * z;
  double s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
  double s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
  if (id < 0) return x - x * (s1 + s2);
  double r = ATANHI[id] - ((x * (s1 + s2) - ATANLO[id]) - x);
  return sign ? -r : r;
}
HD double atan2_(double y, double x) {
  const double PI = 3.1415926535897931160E+00, PI_LO = 1.2246467991473531772E-16;
  if (isNaN(x) || isNaN(y)) return x + y;
  u32 ix = hi(x), lx = lo(x), iy = hi(y), ly = lo(y);
  if (((ix - 0x3ff00000) | lx) == 0) return atan_(y);
  u32 m = ((iy >> 31) & 1) | ((ix >> 30) & 2);
  ix &= 0x7fffffff; iy &= 0x7fffffff;
  if ((iy | ly) == 0) return m <= 1 ? y : (m == 2 ? PI : -PI);
  if ((ix | lx) == 0) return (m & 1) ? -PI / 2 : PI / 2;
  if (ix == 0x7ff00000) {
    if (iy == 0x7ff00000) { const double t[4] = {PI / 4, -PI / 4, 3 * PI / 4, -3 * PI / 4}; return t[m]; }
    const double t[4] = {0.0, -0.0, PI, -PI}; return t[m];
  }
  if (ix + (64u << 20) < iy || iy == 0x7ff00000) return (m & 1) ? -PI / 2 : PI / 2;
  double z = ((m & 2) && iy + (64u << 20) < ix) ? 0.0 : atan_(fabs(y / x));
  switch (m) { case 0: return z; case 1: return -z; case 2: return PI - (z - PI_LO); default: return (z - PI_LO) - PI; }
}
}  // namespace lm
