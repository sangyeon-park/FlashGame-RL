'use strict';
// AVM1 value conversions (version-aware fork for the Korean flash games), ported from Ruffle core/src/avm1/value.rs (cac5c99).
// Values: undefined, null, boolean, number, string, AvmObject, ClipRef.

const SWF_VERSION = 8;

function decimalShift(value, exp) {
  let base = 10.0;
  if (exp > 0) {
    while (exp > 0) { if (exp & 1) value *= base; exp >>= 1; base *= base; }
  } else {
    exp = -exp;
    while (exp > 0) { if (exp & 1) value /= base; exp >>= 1; base *= base; }
  }
  return value;
}

const F64 = new Float64Array(1), U32 = new Uint32Array(F64.buffer);
function exponentBase2(n) { F64[0] = n; return ((U32[1] >>> 20) & 0x7ff) - 1023; }

function numberToString(n) {
  if (Number.isNaN(n)) return 'NaN';
  if (n === Infinity) return 'Infinity';
  if (n === -Infinity) return '-Infinity';
  if (n === 0) return '0';
  if (n >= -2147483648 && n <= 2147483647 && Math.trunc(n) === n) return String(n | 0);
  const buf = [];
  const negative = n < 0;
  if (negative) { n = -n; buf.push(45); }
  let expBase2 = exponentBase2(n);
  if (expBase2 === -1023) expBase2 = exponentBase2(n * 1.801439850948198e16) - 54;
  const rv = expBase2 * 0.301029995663981;
  let exp = rv < 0 ? -Math.round(-rv) : Math.round(rv);
  let mantissa = decimalShift(n, -exp);
  if (Math.trunc(mantissa) === 0) { exp -= 1; mantissa = decimalShift(n, -exp); }
  if (Math.trunc(mantissa) >= 10) { exp += 1; mantissa = decimalShift(n, -exp); }
  const digit = () => {
    const d = Math.trunc(mantissa);
    mantissa -= d;
    mantissa *= 10.0;
    return 48 + d;
  };
  const MAX = 15;
  if (exp >= 15) {
    buf.push(digit(), 46);
    for (let i = 0; i < MAX - 1; i++) buf.push(digit());
  } else if (exp >= 0) {
    buf.push(48);
    for (let i = 0; i <= exp; i++) buf.push(digit());
    buf.push(46);
    for (let i = 0; i < MAX - exp - 1; i++) buf.push(digit());
    exp = 0;
  } else if (exp >= -5) {
    buf.push(48, 48, 46);
    for (let i = 0; i < -exp - 1; i++) buf.push(48);
    for (let i = 0; i < MAX; i++) buf.push(digit());
    exp = 0;
  } else {
    buf.push(48);
    const d = digit();
    if (d !== 48) buf.push(d);
    buf.push(46);
    for (let i = 0; i < MAX - 1; i++) buf.push(digit());
  }
  if (digit() >= 53) {
    for (let i = buf.length - 1; i >= 0; i--) {
      if (buf[i] === 57) buf[i] = 48;
      else if (buf[i] >= 48) { buf[i] += 1; break; }
    }
  }
  while (buf[buf.length - 1] === 48) buf.pop();
  if (buf[buf.length - 1] === 46) buf.pop();
  let out = buf;
  if (exp !== 0) {
    let pos = out.findIndex(c => c !== 48);
    if (pos < 0) pos = out.length;
    if (pos !== 0) out = out.slice(pos);
    if (!out.length) { out = [49]; exp += 1; }
    else {
      let r = 0;
      for (let i = out.length - 1; i >= 0; i--) if (out[i] !== 48) { r = i; break; }
      if (r === 0) { exp += out.length - 1; out = out.slice(0, 1); }
    }
    for (const c of 'e' + (exp >= 0 ? '+' : '') + exp) out.push(c.charCodeAt(0));
  }
  const i = negative ? 1 : 0;
  let start = 0;
  if (out[i] === 48 && out[i + 1] !== 46) {
    if (i > 0) out[i] = out[i - 1];
    start = 1;
  }
  return String.fromCharCode(...out.slice(start));
}

function isDigit(c) { return c >= 48 && c <= 57; }

function parseFloatImpl(s, strict) {
  let i = 0;
  while (i < s.length && /\s/.test(s[i])) i++;
  let negative = false;
  if (s[i] === '-') { negative = true; i++; } else if (s[i] === '+') i++;
  const afterSign = i;
  while (i < s.length && isDigit(s.charCodeAt(i))) i++;
  let exp = (i - afterSign) - 1;
  if (s[i] === '.') { i++; while (i < s.length && isDigit(s.charCodeAt(i))) i++; }
  if (i === afterSign) return NaN;
  if (s[i] === 'e' || s[i] === 'E') {
    i++;
    let eneg = false;
    if (s[i] === '-') { eneg = true; i++; } else if (s[i] === '+') i++;
    let e = 0;
    while (i < s.length && isDigit(s.charCodeAt(i))) { e = (Math.imul(e, 10) + (s.charCodeAt(i) - 48)) | 0; i++; }
    if (eneg) e = (-e) | 0;
    exp = (exp + e) | 0;
  }
  if (strict && i < s.length) return NaN;
  let result = 0.0;
  for (let j = afterSign; j < s.length; j++) {
    const c = s.charCodeAt(j);
    if (isDigit(c)) { result += decimalShift(c - 48, exp); exp = (exp - 1) | 0; }
    else if (c === 46) { /* skip the point */ }
    else break;
  }
  return negative ? -result : result;
}

function stringToNumber(s, version = 8) {
  // value.rs string_to_f64: SWF6+ guesses hex/octal radix; SWF4 is non-strict (NaN -> 0).
  if (version < 6) {
    const r = parseFloatImpl(s, version >= 5);
    return version < 5 && Number.isNaN(r) ? 0 : r;
  }
  const body = s.startsWith('+') || s.startsWith('-') ? s.slice(1) : s;
  let radix = 10;
  if (body.startsWith('0')) {
    if (body[1] === 'x' || body[1] === 'X') radix = 16;
    else if ([...body.slice(1)].every(c => c >= '0' && c <= '7')) radix = 8;
  }
  if (radix !== 10) {
    let t = radix === 16 ? s.slice(2) : s;
    // Ruffle: Wrapping<i32>::from_wstr_radix
    let neg = false, k = 0;
    if (t[0] === '-') { neg = true; k = 1; } else if (t[0] === '+') k = 1;
    if (k >= t.length) return NaN;
    let v = 0;
    for (; k < t.length; k++) {
      const d = parseInt(t[k], radix);
      if (Number.isNaN(d)) return NaN;
      v = (Math.imul(v, radix) + d) | 0;
    }
    return neg ? (-v) | 0 : v;
  }
  return parseFloatImpl(s, true);
}

function toInt32(n) { return n | 0; }
function toUint32(n) { return n >>> 0; }
// Rust `f64 as i32` (saturating, NaN -> 0)
function asI32(n) {
  if (Number.isNaN(n)) return 0;
  if (n >= 2147483647) return 2147483647;
  if (n <= -2147483648) return -2147483648;
  return Math.trunc(n);
}

module.exports = { SWF_VERSION, numberToString, stringToNumber, parseFloatImpl, decimalShift, toInt32, toUint32, asI32 };
