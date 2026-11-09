'use strict';
// AVM1 action record decoding (byte offsets kept for branch targets).
function parseActions(buf) {
  const out = [];
  let pos = 0;
  while (pos < buf.length) {
    const start = pos;
    const code = buf[pos++];
    if (code === 0) { out.push({ code, pos: start, next: pos }); break; }
    let len = 0;
    if (code >= 0x80) { len = buf.readUInt16LE(pos); pos += 2; }
    out.push({ code, pos: start, data: buf.subarray(pos, pos + len), next: pos + len });
    pos += len;
  }
  return out;
}
module.exports = { parseActions };
