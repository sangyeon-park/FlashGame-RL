// Debug helper: list action blocks that contain ActionRandomNumber (0x30) in a sequential parse.
const W = require('./engine/swf_write.cjs');
const fs = require('fs');
function scan(file) {
  const swf = W.readSwf(fs.readFileSync(file));
  const out = [];
  const seq = (buf, hit) => {
    let p = 0;
    while (p < buf.length) {
      const at = p;
      const op = buf[p++];
      let len = 0;
      if (op >= 0x80) { len = buf.readUInt16LE(p); p += 2; }
      if (op === 0x30) hit(at);
      if (op === 0x9b || op === 0x8e) {
        const d = buf.subarray(p, p + len);
        const size = d.readUInt16LE(d.length - 2);
        p += len;
        seq(buf.subarray(p, p + size), hit);
        p += size;
        continue;
      }
      p += len;
      if (op === 0) break;
    }
  };
  const walk = (tags, where) => {
    for (const t of tags) {
      if (t.code === 39) walk(t.children, where + '/' + t.spriteId);
      let blocks = [];
      if (t.code === 12) blocks = [t.body];
      if (t.code === 59) blocks = [t.body.subarray(2)];
      if (t.code === 26 || t.code === 70) W.mapActionBlocks([t], swf.version, b => { blocks.push(b); return b; });
      for (const b of blocks) { const hits = []; seq(b, a => hits.push(a)); if (hits.length) out.push(`${where} code${t.code} len${b.length} at ${hits.join(',')}`); }
    }
  };
  walk(swf.tags, '');
  return out;
}
for (const f of process.argv.slice(2)) console.log(f, scan(f));
