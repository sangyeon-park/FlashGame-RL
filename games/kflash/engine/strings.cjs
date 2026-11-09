'use strict';
// SWF string decoding and case folding, as in Ruffle cac5c99.
// - swf/src/string.rs encoding_for_version: SWF6+ strings are UTF-8, older ones Windows-1252
//   (decoded without BOM handling, invalid sequences become U+FFFD).
// - wstr utils swf_to_lowercase/uppercase map one UTF-16 code unit to one code unit (ASCII directly,
//   other units by their simple one-unit case mapping); here the one-unit result of JS case
//   conversion is used and multi-unit results keep the unit.

const DECODERS = {
  utf8: new TextDecoder('utf-8', { ignoreBOM: true }),
  cp1252: new TextDecoder('windows-1252'),
};
let decoder = DECODERS.utf8;
function setStringVersion(version) { decoder = version >= 6 ? DECODERS.utf8 : DECODERS.cp1252; }

// Decode buf[start, end).
function decodeSwfString(buf, start, end) {
  let ascii = true;
  for (let i = start; i < end; i++) if (buf[i] >= 0x80) { ascii = false; break; }
  return ascii ? buf.toString('latin1', start, end) : decoder.decode(buf.subarray(start, end));
}

function mapUnits(s, upper) {
  let out = '';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c < 0x80) {
      out += String.fromCharCode(upper ? (c >= 97 && c <= 122 ? c - 32 : c) : (c >= 65 && c <= 90 ? c + 32 : c));
      continue;
    }
    if (c >= 0xd800 && c <= 0xdfff) { out += s[i]; continue; }
    const m = upper ? s[i].toUpperCase() : s[i].toLowerCase();
    out += m.length === 1 ? m : s[i];
  }
  return out;
}
function isAsciiCaseFree(s, upper) {
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0x80 || (upper ? (c >= 97 && c <= 122) : (c >= 65 && c <= 90))) return false;
  }
  return true;
}
function swfToLower(s) { return isAsciiCaseFree(s, false) ? s : mapUnits(s, false); }
function swfToUpper(s) { return isAsciiCaseFree(s, true) ? s : mapUnits(s, true); }

// Movie data regions (the bytes after each parsed SWF's 8-byte header), by backing ArrayBuffer, so an
// action block (a view into them) can be located inside its movie (avm.cjs program()).
const MOVIE_REGIONS = new WeakMap();
function registerMovieData(view) {
  let list = MOVIE_REGIONS.get(view.buffer);
  if (!list) { list = []; MOVIE_REGIONS.set(view.buffer, list); }
  list.push({ view, start: view.byteOffset, end: view.byteOffset + view.length });
}
function movieDataOf(code) {
  const list = MOVIE_REGIONS.get(code.buffer);
  if (!list) return null;
  for (const r of list) if (code.byteOffset >= r.start && code.byteOffset + code.length <= r.end) return r;
  return null;
}

module.exports = { setStringVersion, decodeSwfString, swfToLower, swfToUpper, registerMovieData, movieDataOf };
