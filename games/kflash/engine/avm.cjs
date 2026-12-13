'use strict';
// AVM1 interpreter (version-aware: SWF6 and SWF7+ semantics) ported from Ruffle cac5c99 avm1/activation.rs, value.rs, scope.rs,
// function.rs, object.rs and object/stage_object.rs.
const F = require('./flash.cjs');
const V = require('./avm1_values.cjs');
const { decodeSwfString, movieDataOf } = require('./strings.cjs');
const { AvmObject, ClipRef } = F;

const PRELOAD_THIS = 0x1, SUPPRESS_THIS = 0x2, PRELOAD_ARGUMENTS = 0x4, SUPPRESS_ARGUMENTS = 0x8,
  PRELOAD_SUPER = 0x10, SUPPRESS_SUPER = 0x20, PRELOAD_ROOT = 0x40, PRELOAD_PARENT = 0x80, PRELOAD_GLOBAL = 0x100;

const DISPLAY_PROPS = ['_x', '_y', '_xscale', '_yscale', '_currentframe', '_totalframes', '_alpha', '_visible',
  '_width', '_height', '_rotation', '_target', '_framesloaded', '_name', '_droptarget', '_url', '_highquality',
  '_focusrect', '_soundbuftime', '_quality', '_xmouse', '_ymouse'];
const DISPLAY_INDEX = new Map(DISPLAY_PROPS.map((n, i) => [n, i]));

class Unsupported extends Error {}

// KFLASH_TRACE_MISSING=1: report (once per name, on stderr) calls of functions and methods that do not
// exist. The game may call such names on purpose (the result is undefined), but a builtin the engine
// lacks shows up here too (e.g. String.split before it was ported).
const TRACE_MISSING = !!process.env.KFLASH_TRACE_MISSING;
const TRACE_MISSING_VARS = process.env.KFLASH_TRACE_MISSING === '2';   // also undefined variable reads (noisy)
const MISSING_SEEN = new Set();
function traceMissing(kind, name, obj, vm) {
  let owner = '';
  if (obj && vm) {
    const n = obj.native;
    owner = n ? (n.kind === 'boxed' ? typeof n.value : n.kind) : (obj.proto === vm.protos.object ? 'object' : 'object(custom)');
  }
  const key = kind + ' ' + owner + ' ' + name;
  if (MISSING_SEEN.has(key)) return;
  MISSING_SEEN.add(key);
  process.stderr.write(`[kflash] missing ${kind} ${owner ? owner + '.' : ''}${name}
`);
}
class ReturnSignal { constructor(value) { this.value = value; } }
// property.rs Attribute version bits and the per-version masks of allow_swf_version.
const VERSION_BITS = 0x1fff << 3;
const VERSION_MASKS = [0x7ff8, 0x7ff8, 0x7ff8, 0x7ff8, 0x7ff8, 0x7480, 0x7500, 0x7000, 0x6000, 0x4000];
function isFunctionObject(o) { return o instanceof AvmObject && !!o.native && o.native.kind === 'function'; }

// ------------------------------------------------------------------ bytecode decoding
function readStr(buf, pos) {
  let end = pos;
  while (buf[end] !== 0) end++;
  return [decodeSwfString(buf, pos, end), end + 1];
}
// Actions are decoded lazily per byte offset, like Ruffle's reader: obfuscated code jumps into
// the middle of other actions and contains unknown opcodes (skipped, activation.rs action_unknown).
function decodeAt(buf, pos) {
  {
    const start = pos;
    const op = buf[pos++];
    let len = 0;
    if (op >= 0x80) { len = buf.readUInt16LE(pos); pos += 2; }
    const d = pos;
    const ins = { op, pos: start, next: d + len };
    switch (op) {
      case 0x96: { // Push
        const values = [];
        let p = d;
        while (p < d + len) {
          const t = buf[p++];
          switch (t) {
            case 0: { const [s, q] = readStr(buf, p); values.push([0, s]); p = q; break; }
            case 1: values.push([1, buf.readFloatLE(p)]); p += 4; break;
            case 2: values.push([2]); break;
            case 3: values.push([3]); break;
            case 4: values.push([4, buf[p++]]); break;
            case 5: values.push([5, buf[p++] !== 0]); break;
            case 6: { const b = Buffer.alloc(8); buf.copy(b, 4, p, p + 4); buf.copy(b, 0, p + 4, p + 8); values.push([6, b.readDoubleLE(0)]); p += 8; break; }
            case 7: values.push([7, buf.readInt32LE(p)]); p += 4; break;
            case 8: values.push([8, buf[p++]]); break;
            case 9: values.push([8, buf.readUInt16LE(p)]); p += 2; break;
            default: throw new Unsupported('push type ' + t);
          }
        }
        ins.types = values.map(x => x[0]);
        ins.vals = values.map(x => x[1]);
        break;
      }
      case 0x88: { // ConstantPool
        const n = buf.readUInt16LE(d);
        let p = d + 2;
        const strings = [];
        for (let i = 0; i < n; i++) { const [s, q] = readStr(buf, p); strings.push(s); p = q; }
        ins.strings = strings;
        break;
      }
      case 0x99: case 0x9d: ins.offset = buf.readInt16LE(d); break;
      case 0x87: ins.reg = buf[d]; break;
      case 0x81: ins.frame = buf.readUInt16LE(d); break;
      case 0x8a: ins.frame = buf.readUInt16LE(d); ins.skip = buf[d + 2]; break;
      case 0x8d: ins.skip = buf[d]; break;
      case 0x8c: case 0x8b: ins.str = readStr(buf, d)[0]; break;
      case 0x83: { const [u, q] = readStr(buf, d); ins.url = u; ins.target = readStr(buf, q)[0]; break; }
      case 0x9a: ins.flags = buf[d]; break;
      case 0x9f: { const f = buf[d]; ins.play = !!(f & 1); ins.sceneBias = (f & 2) ? buf.readUInt16LE(d + 1) : 0; break; }
      case 0x9b: {
        let [name, p] = readStr(buf, d);
        const n = buf.readUInt16LE(p); p += 2;
        const params = [];
        for (let i = 0; i < n; i++) { const [s, q] = readStr(buf, p); params.push({ register: 0, name: s }); p = q; }
        const size = buf.readUInt16LE(p); p += 2;
        ins.fn = { name, params, registerCount: 0, flags: 0, body: buf.subarray(p, p + size), v2: false };
        ins.next = p + size;
        break;
      }
      case 0x8e: {
        let [name, p] = readStr(buf, d);
        const n = buf.readUInt16LE(p); p += 2;
        const registerCount = buf[p++];
        const flags = buf.readUInt16LE(p); p += 2;
        const params = [];
        for (let i = 0; i < n; i++) { const reg = buf[p++]; const [s, q] = readStr(buf, p); params.push({ register: reg, name: s }); p = q; }
        const size = buf.readUInt16LE(p); p += 2;
        ins.fn = { name, params, registerCount, flags, body: buf.subarray(p, p + size), v2: true };
        ins.next = p + size;
        break;
      }
      default:
        if (op >= 0x80 && !KNOWN_LONG.has(op)) ins.op = -1;
        else if (op < 0x80 && !KNOWN_SHORT.has(op)) ins.op = -1;
    }
    if (ins.op === 0x99 || ins.op === 0x9d) {
      ins.target = ins.next + ins.offset;
      // extensions.rs seek: (pos + offset) as usize wraps a negative target, then min(len) - the end of
      // the movie data, so the block returns.
      if (ins.target < 0 || ins.target > buf.length) ins.target = buf.length;
    }
    return ins;
  }
}
// script_object.rs parse_array_index: leading ASCII whitespace, optional sign, wrapping i32 digits.
function parseArrayIndex(name) {
  const m = /^[\t\n\v\f\r ]*([+-]?)(\d+)$/.exec(name);
  if (!m) return null;
  let v = 0;
  for (const c of m[2]) v = (Math.imul(v, 10) + (c.charCodeAt(0) - 48)) | 0;
  return m[1] === '-' ? (-v) | 0 : v;
}

// Ruffle swf/src/avm1/opcode.rs; anything else is Action::Unknown.
const KNOWN_SHORT = new Set([0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12,
  0x13, 0x14, 0x15, 0x17, 0x18, 0x1c, 0x1d, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x2b, 0x2c,
  0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45,
  0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x60, 0x61, 0x62, 0x63,
  0x64, 0x65, 0x66, 0x67, 0x68, 0x69]);
const KNOWN_LONG = new Set([0x81, 0x83, 0x87, 0x88, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x94, 0x96, 0x99, 0x9a, 0x9b, 0x9d, 0x9e, 0x9f]);

// activation.rs run_actions reads from &movie.data()[code.start..] and seeks relative to the whole
// movie data: execution may jump outside its block (obfuscators jump into the bytes before it) and
// ends (implicit return) only at or past the block's end. Positions here are offsets in the movie
// data; decoded instructions are shared by all blocks of a movie. Code not taken from a parsed movie
// (synthetic snippets) is its own movie.
class MovieCode {
  constructor(buf) { this.buf = buf; this.at = new Array(buf.length); }
}
class Program {
  constructor(movie, start, end) { this.movie = movie; this.buf = movie.buf; this.start = start; this.end = end; }
  get(pc) { const at = this.movie.at; return at[pc] || (at[pc] = decodeAt(this.buf, pc)); }
}
const decoded = new WeakMap();      // code Buffer -> Program
const movieCode = new WeakMap();    // movie data view -> MovieCode
function program(code) {
  let p = decoded.get(code);
  if (p) return p;
  const region = movieDataOf(code);
  if (region) {
    let m = movieCode.get(region.view);
    if (!m) { m = new MovieCode(region.view); movieCode.set(region.view, m); }
    const start = code.byteOffset - region.start;
    p = new Program(m, start, start + code.length);
  } else p = new Program(new MovieCode(code), 0, code.length);
  decoded.set(code, p);
  return p;
}

// ------------------------------------------------------------------ scopes
class Scope {
  constructor(parent, cls, values) { this.parent = parent; this.cls = cls; this.values = values; }
}
function newTargetScope(parent, clipObj) {
  const s = new Scope(parent.parent, parent.cls, parent.values);
  if (s.cls === 'target') s.values = clipObj;
  else if (s.parent) s.parent = newTargetScope(s.parent, clipObj);
  return s;
}

// ------------------------------------------------------------------ the VM
// Ruffle halts AVM1 when one update's scripts run past max_execution_duration (15 s, wall clock);
// Flash shows its abort dialog. Headless runs count actions instead so the cut-off is deterministic.
const ACTION_LIMIT = 5000000;
class ExecutionTimeout extends Error {}
class VM {
  constructor(player) {
    this.player = player;
    this.version = player.swf.version;
    this.versionMask = VERSION_MASKS[this.version] || 0;
    this.actions = 0;
    this.stack = [];
    this.registers = [undefined, undefined, undefined, undefined];
    this.constantPool = [];
    this.globals = null;
    this.globalScope = null;
  }
  clear() { this.stack.length = 0; this.registers = [undefined, undefined, undefined, undefined]; }
  pop() { return this.stack.length ? this.stack.pop() : undefined; }
  push(v) { this.stack.push(v); }
  stackPush(v) {
    if (v instanceof AvmObject && v.native && v.native.kind === 'clip') v = new ClipRef(v.native.dobj.path(), v);
    this.stack.push(v);
  }

  // ---------------------------------------------------------- clip references
  resolveRef(ref) {
    const c = ref.cached;
    if (c && !c.native.dobj.removed) return c;
    ref.cached = null;
    if (!ref.segments) {
      const parts = ref.path.split('.');
      ref.level = parts[0].startsWith('_level') ? parseInt(parts[0].slice(6), 10) || 0 : 0;
      ref.segments = parts.slice(1);
    }
    let start = this.player.getLevel(ref.level);
    for (const part of ref.segments) {
      if (start && start.isClip && start.isClip()) start = start.childByName(part);
      // Non-containers keep the current object, as in Ruffle.
    }
    if (!start) return null;
    return this.objectOf(start);
  }
  resolvedRefString(ref) {
    const c = ref.cached;
    if (c && !c.native.dobj.removed) return c.native.dobj.path();
    const o = this.resolveRef(ref);
    return o ? ref.path : '';
  }
  objectOf(dobj) {
    // object1_or_bare: display objects without an AVM1 object get a fresh bare object.
    return dobj.obj || new AvmObject(null);
  }
  asObject(v) {
    if (v instanceof AvmObject) return v;
    if (v instanceof ClipRef) return this.resolveRef(v);
    return null;
  }
  coerceToObject(v) {
    const o = this.asObject(v);
    if (o) return o;
    if (v === undefined || v === null || v instanceof ClipRef) return new AvmObject(null);
    // value_object.rs boxed: the class constructor populates the box (String defines its length).
    const proto = typeof v === 'number' ? this.protos.number : typeof v === 'string' ? this.protos.string : this.protos.boolean;
    const box = new AvmObject(proto, { kind: 'boxed', value: v });
    if (typeof v === 'string') box.defineValue('length', v.length, F.DONT_ENUM | F.DONT_DELETE);
    return box;
  }

  // ---------------------------------------------------------- conversions
  toPrimitiveNum(v) {
    if (v instanceof AvmObject && !(v.native && v.native.dobj)) return this.callMethod(v, 'valueOf', [], true);
    return v;
  }
  primitiveAsNumber(v) {
    if (v === undefined || v === null) return this.version < 7 ? 0 : NaN; // value.rs coerce_to_f64
    if (v === false) return 0;
    if (v === true) return 1;
    if (typeof v === 'number') return v;
    if (typeof v === 'string') return V.stringToNumber(v, this.version);
    if (v instanceof AvmObject && this.version < 5) return 0;   // value.rs primitive_as_number
    return NaN;
  }
  toNumber(v) {
    if (typeof v === 'number') return v;
    if (v instanceof AvmObject) return this.primitiveAsNumber(this.toPrimitiveNum(v));
    if (v instanceof ClipRef) return this.primitiveAsNumber(this.toPrimitiveNum(this.asObject(v) || new AvmObject(null)));
    return this.primitiveAsNumber(v);
  }
  toPrimitive(v) {
    if (v instanceof AvmObject) {
      const r = this.callMethod(v, 'valueOf', [], true);
      return isPrimitive(r) ? r : v;
    }
    if (v instanceof ClipRef) {
      const o = this.coerceToObject(v);
      const r = this.callMethod(o, 'valueOf', [], true);
      return r === undefined ? this.toStr(v) : v;
    }
    return v;
  }
  toStr(v) {
    if (typeof v === 'string') return v;
    if (typeof v === 'number') return V.numberToString(v);
    if (v === undefined) return this.version < 7 ? '' : 'undefined';
    if (v === null) return 'null';
    if (v === true) return this.version < 5 ? '1' : 'true';
    if (v === false) return this.version < 5 ? '0' : 'false';
    if (v instanceof ClipRef) return this.resolvedRefString(v);
    if (v instanceof AvmObject) {
      if (v.native && v.native.kind === 'boxed' && typeof v.native.value === 'string') return v.native.value;
      if (v.native && v.native.dobj) return v.native.dobj.path();
      const r = this.callMethod(v, 'toString', [], true);
      if (typeof r === 'string') return r;
      return v.native && v.native.kind === 'function' ? '[type Function]' : '[type Object]';
    }
    throw new Unsupported('toStr ' + v);
  }
  toBool(v) {
    if (typeof v === 'boolean') return v;
    if (typeof v === 'number') return !Number.isNaN(v) && v !== 0;
    if (typeof v === 'string') {
      if (this.version >= 7) return v.length > 0;
      const n = V.stringToNumber(v, this.version);
      return !Number.isNaN(n) && n !== 0;
    }
    if (v instanceof AvmObject || v instanceof ClipRef) return true;
    return false;
  }
  toI32(v) { return V.toInt32(this.toNumber(v)); }
  abstractEq(self, other) {
    const a = other, b = self;
    const nullish = x => x === undefined || x === null;
    if (nullish(a) && nullish(b)) return true;
    if (typeof a === 'boolean' && typeof b === 'boolean') return a === b;
    if (typeof a === 'string' && typeof b === 'string') return a === b;
    if (a instanceof AvmObject && b instanceof AvmObject) return a === b;
    if (typeof a === 'number' && typeof b === 'number') return a === b || (Number.isNaN(a) && Number.isNaN(b));
    if (typeof a === 'boolean') return this.abstractEq(b, a ? 1 : 0);
    if (typeof b === 'boolean') return this.abstractEq(a, b ? 1 : 0);
    if (typeof a === 'number' && typeof b === 'string') return a === this.primitiveAsNumber(b);
    if (typeof a === 'string' && typeof b === 'number') return b === this.primitiveAsNumber(a);
    if (a instanceof ClipRef && b instanceof ClipRef) return this.resolvedRefString(a) === this.resolvedRefString(b);
    if (a instanceof AvmObject || b instanceof AvmObject) {
      const obj = a instanceof AvmObject ? a : b, val = a instanceof AvmObject ? b : a;
      const p = this.toPrimitiveNum(obj);
      return isPrimitive(p) && this.abstractEq(val, p);
    }
    return false;
  }
  abstractLt(self, other) {
    const ps = this.toPrimitiveNum(self);
    if (ps instanceof AvmObject && !(ps.native && ps.native.dobj)) return false;
    const po = this.toPrimitiveNum(other);
    if (po instanceof AvmObject && !(po.native && po.native.dobj)) return false;
    if (typeof ps === 'string' && typeof po === 'string') return ps < po;
    const a = this.primitiveAsNumber(ps), b = this.primitiveAsNumber(po);
    if (Number.isNaN(a) || Number.isNaN(b)) return undefined;
    return a < b;
  }

  // ---------------------------------------------------------- properties
  // property.rs allow_swf_version: ASSetPropFlags can hide a property from some SWF versions.
  visible(p) { return (p.attrs & VERSION_BITS) === 0 || (p.attrs & this.versionMask) === 0; }
  getLocalStored(obj, name) {   // script_object.rs get_local_stored (a virtual property's stored data)
    if (obj.native && obj.native.kind === 'super') return null;
    // Ruffle keeps the prototype in a DONT_ENUM|DONT_DELETE `__proto__` property; here it is obj.proto.
    if (obj.protoDefined && F.lcAlways(name) === '__proto__' && (F.lc(name) === '__proto__')) return [true, obj.proto];
    const p = obj.props.get(F.lc(name));
    if (p && this.visible(p)) return [true, p.value];
    const d = obj.native && obj.native.dobj;
    if (d) {
      const r = this.stageGetProperty(d, name);
      if (r !== NOT_FOUND) return [true, r];
    }
    return null;
  }
  // The object a lookup starts from and its `this` (object.rs get_opt: `super` searches from the
  // prototype one level above its method's, with the original `this`).
  protoOf(obj) { return obj.native && obj.native.kind === 'super' ? this.superProto(obj.native) : obj.proto; }
  superBase(z) {
    let p = z.this;
    for (let i = 0; i < z.depth; i++) { p = p && this.protoOf(p); if (!(p instanceof AvmObject)) return null; }
    return p;
  }
  superProto(z) { const b = this.superBase(z); return b ? this.protoOf(b) : undefined; }
  // object.rs search_prototype: [value, depth] of the first getter or stored property up the chain,
  // else the result of a __resolve handler (depth 0), else null.
  searchPrototype(proto, name, thisObj, callResolve) {
    const key = F.lc(name);
    let p = proto, depth = 0;
    while (p instanceof AvmObject) {
      if (depth === 255) throw new Unsupported('prototype recursion limit');
      if (p.native && p.native.kind === 'super') {
        const z = p.native;
        return this.searchPrototype(this.superProto(z), name, z.this, callResolve);
      }
      const prop = p.props.get(key);
      if (prop && prop.getter && this.visible(prop) && isFunctionObject(prop.getter)) {
        return [this.execCallable(prop.getter, thisObj, [], 1), depth];
      }
      const r = this.getLocalStored(p, name);
      if (r) return [r[1], depth];
      p = this.protoOf(p);
      depth++;
    }
    if (callResolve) {
      const resolve = this.findResolveMethod(proto);
      if (resolve) return [this.call(resolve, thisObj, [name]), 0];
    }
    return null;
  }
  findResolveMethod(proto) {
    let p = proto;
    for (let depth = 0; p instanceof AvmObject; depth++) {
      if (depth === 255) throw new Unsupported('prototype recursion limit');
      const r = this.getLocalStored(p, '__resolve');
      if (r && r[1] instanceof AvmObject) return r[1];
      p = this.protoOf(p);
    }
    return null;
  }
  getProp(obj, name) {   // object.rs get (with __resolve)
    let thisObj = obj, start = obj;
    if (obj.native && obj.native.kind === 'super') { thisObj = obj.native.this; start = this.superProto(obj.native); }
    const r = this.searchPrototype(start, name, thisObj, true);
    return r ? r[0] : undefined;
  }
  // Engine-side reads (observations, harness helpers): stored data only, never runs getters or
  // __resolve, so looking at the game cannot change it.
  peekProp(obj, name) {
    let p = obj;
    for (let depth = 0; p && depth < 255; depth++) {
      const r = this.getLocalStored(p, name);
      if (r) return r[1];
      p = this.protoOf(p);
    }
    return undefined;
  }
  hasOwnProperty(obj, name) {
    if (obj.native && obj.native.kind === 'super') return this.hasOwnProperty(obj.native.this, name);
    if (obj.protoDefined && F.lc(name) === '__proto__') return true;
    return obj.props.has(F.lc(name));
  }
  hasOwnVirtual(obj, name) {
    if (obj.native && obj.native.kind === 'super') return this.hasOwnVirtual(obj.native.this, name);
    const p = obj.props.get(F.lc(name));
    return !!(p && p.getter && this.visible(p));
  }
  hasProperty(obj, name) {
    if (obj.native && obj.native.kind === 'super') return this.hasProperty(obj.native.this, name);
    const d = obj.native && obj.native.dobj;
    if (!d || !d.removed) {
      if (this.hasOwnProperty(obj, name)) return true;
      if (obj.proto && this.hasProperty(obj.proto, name)) return true;
    }
    return !!d && this.hasDisplayObjectProperty(d, name);
  }
  setProp(obj, name, value) {   // object.rs set_internal + script_object.rs set_local (no watchers)
    if (name === '') return;
    let thisObj = obj, proto = obj;
    if (obj.native && obj.native.kind === 'super') { thisObj = obj.native.this; proto = this.superProto(obj.native); }
    if (!this.hasOwnProperty(obj, name)) {
      // Crawl the prototype chain for a virtual setter before adding a new property.
      for (let p = proto, depth = 0; p instanceof AvmObject; p = this.protoOf(p), depth++) {
        if (depth === 255) throw new Unsupported('prototype recursion limit');
        if (this.hasOwnVirtual(p, name)) {
          const owner = p.native && p.native.kind === 'super' ? p.native.this : p;
          const prop = owner.props.get(F.lc(name));
          if (prop.setter && isFunctionObject(prop.setter)) this.execCallable(prop.setter, thisObj, [value], 1);
          return;
        }
      }
    }
    if (obj.native && obj.native.kind === 'super') return;
    if (obj.native && obj.native.kind === 'array') this.arraySetHook(obj, name, value);
    const d = obj.native && obj.native.dobj;
    if (d && !this.hasOwnProperty(obj, name)) {
      const idx = DISPLAY_INDEX.get(F.lcAlways(name));
      if (idx !== undefined) { this.setDisplayProperty(d, idx, value); return; }
    }
    const key = F.lc(name);
    if (key === '__proto__') { obj.proto = value instanceof AvmObject ? value : (value === undefined ? null : value); obj.protoDefined = true; return; }
    const p = obj.props.get(key);
    F.touchName(name);
    if (p && p.setter && isFunctionObject(p.setter)) this.execCallable(p.setter, thisObj, [value], 1);
    if (p) { if (!(p.attrs & F.READ_ONLY)) { p.value = value; p.attrs &= ~VERSION_BITS; } }
    else obj.props.set(key, new F.Prop(name, value, 0));
  }
  // Object.addProperty (globals/object.rs add_property -> add_property_with_case).
  addVirtual(obj, name, getter, setter, attrs) {
    if (obj.native && obj.native.kind === 'super') return;
    F.touchName(name);
    const key = F.lc(name);
    const p = obj.props.get(key);
    if (p) { p.getter = getter; p.setter = setter; }
    else { const np = new F.Prop(name, undefined, attrs); np.getter = getter; np.setter = setter; obj.props.set(key, np); }
  }
  // script_object.rs set_local for NativeObject::Array: keep `length` in step with indices.
  arraySetHook(obj, name, value) {
    if (name === 'length') {
      const newLen = this.toI32(value);
      const old = obj.props.get('length');
      if (old && typeof old.value === 'number') {
        for (let i = Math.max(newLen, 0); i < V.toInt32(old.value); i++) this.deleteProp(obj, String(i));
      }
      return;
    }
    const index = parseArrayIndex(name);
    if (index === null) return;
    const lp = obj.props.get('length');
    const length = lp ? this.toI32(lp.value) : 0;
    if (index >= length) this.setArrayLength(obj, (index + 1) | 0);
  }
  setArrayLength(obj, n) {
    const old = obj.props.get('length');
    if (old && typeof old.value === 'number') {
      for (let i = Math.max(n, 0); i < V.toInt32(old.value); i++) this.deleteProp(obj, String(i));
    }
    const p = obj.props.get('length');
    if (p) p.value = n; else { F.touchName('length'); obj.props.set('length', new F.Prop('length', n, 0)); }
  }
  deleteProp(obj, name) {
    const key = F.lc(name);
    const p = obj.props.get(key);
    if (p && !(p.attrs & F.DONT_DELETE)) { obj.props.delete(key); F.touchName(name); return true; }
    return false;
  }
  // script_object.rs get_keys: prototype keys first, then own enumerable keys, then named children.
  getKeys(obj) {
    const out = [];
    if (obj.proto) for (const k of this.getKeys(obj.proto)) if (!this.hasOwnProperty(obj, k)) out.push(k);
    for (const p of obj.props.values()) if (!(p.attrs & F.DONT_ENUM)) out.push(p.name);
    const d = obj.native && obj.native.dobj;
    if (d && d.renderList) for (let i = d.renderList.length - 1; i >= 0; i--) if (d.renderList[i].name !== null) out.push(d.renderList[i].name);
    return out;
  }
  strictEquals(a, b) {
    if (a instanceof ClipRef && b instanceof ClipRef) return a.path === b.path;
    if (typeof a === 'number' && typeof b === 'number') return a === b || (Number.isNaN(a) && Number.isNaN(b));
    return a === b;
  }
  typeOf(v) {
    if (v === undefined) return 'undefined';
    if (v === null) return 'null';
    if (typeof v === 'number') return 'number';
    if (typeof v === 'boolean') return 'boolean';
    if (typeof v === 'string') return 'string';
    if (v instanceof ClipRef) return 'movieclip';
    return v.native && v.native.kind === 'function' ? 'function' : 'object';
  }
  stageGetProperty(d, name) {
    const magic = name.charCodeAt(0) === 95;
    // stage_object.rs resolve_path_property: no path properties before SWF5, _global from SWF6.
    if (magic && this.version >= 5) {
      const lower = F.lc(name);
      if (lower === '_root') return d.avm1Root().obj;
      if (lower === '_parent') return d.parent && !d.parent.isStage ? this.objectOf(d.parent) : undefined;
      if (lower === '_global' && this.version >= 6) return this.globals;
      if (lower.startsWith('_level') || lower.startsWith('_flash')) {
        const lv = this.player.getLevel(parseLevelId(name.slice(6)));
        return lv ? lv.obj : undefined;
      }
    }
    if (d.isClip()) {
      const child = d.childByName(name);
      if (child) return child.obj || (child.parent && child.parent.obj);
    }
    if (magic) {
      const idx = DISPLAY_INDEX.get(F.lcAlways(name));
      if (idx !== undefined) return this.getDisplayProperty(d, idx);
    }
    return NOT_FOUND;
  }
  hasDisplayObjectProperty(d, name) {
    const magic = name.charCodeAt(0) === 95;
    if (magic && DISPLAY_INDEX.has(F.lcAlways(name))) return true;
    if (d.isClip() && d.childByName(name)) return true;
    if (magic && this.version >= 5) {
      const lower = F.lc(name);
      if (lower === '_root' || lower === '_parent' || lower === '_global' || lower.startsWith('_level') || lower.startsWith('_flash')) {
        return this.stageGetProperty(d, name) !== NOT_FOUND;
      }
    }
    return false;
  }
  getDisplayProperty(d, idx) {
    switch (idx) {
      case 0: return d.matrix.tx / 20;
      case 1: return d.matrix.ty / 20;
      case 2: return d.scaleX();
      case 3: return d.scaleY();
      case 4: return d.isClip() ? d.currentFrame : undefined;
      case 5: return d.isClip() ? d.headerFrames : undefined;
      case 6: return (d.cx.am / 256) * 100;
      case 7: return d.visible !== false;
      case 8: return d.width();
      case 9: return d.height();
      case 10: return d.rotation();
      case 11: return slashPath(d);
      case 12: return d.isClip() ? Math.min(d.framesLoaded(), d.headerFrames) : undefined;
      case 13: return d.name === null ? '' : d.name;
      case 14: {
        const t = d.isClip() ? d.dropTarget : null;
        if (t) return slashPath(t);
        return this.version < 6 ? undefined : '';
      }
      case 16: return this.player.quality === 'LOW' ? 0 : (this.player.quality === 'HIGH' || this.player.quality === 'BEST' ? 1 : 2);
      case 19: return this.player.quality;
      case 20: return this.player.localMouse(d)[0] / 20;
      case 21: return this.player.localMouse(d)[1] / 20;
      default: throw new Unsupported('display property ' + DISPLAY_PROPS[idx]);
    }
  }
  propertyNumber(v) {
    if (v !== undefined && v !== null) {
      const n = this.toNumber(v);
      if (!Number.isNaN(n)) return n;
    }
    return null;
  }
  setDisplayProperty(d, idx, v) {
    let n;
    switch (idx) {
      case 0: if ((n = this.propertyNumber(v)) !== null) d.setX(F.twipsFromPixels(Number.isFinite(n) ? n : -Infinity)); return;
      case 1: if ((n = this.propertyNumber(v)) !== null) d.setY(F.twipsFromPixels(Number.isFinite(n) ? n : -Infinity)); return;
      case 2: if ((n = this.propertyNumber(v)) !== null) d.setScaleX(n); return;
      case 3: if ((n = this.propertyNumber(v)) !== null) d.setScaleY(n); return;
      case 6:
        // Ruffle set_alpha: Fixed8::from_f64(val / 100), a saturating `as i16` cast (NaN -> 0).
        if ((n = this.propertyNumber(v)) !== null) {
          const f = Math.trunc((Number.isFinite(n) ? n : (Number.isNaN(n) ? NaN : 0)) / 100 * 256);
          d.transformedByScript = true;
          d.cx.am = Number.isNaN(f) ? 0 : Math.max(-32768, Math.min(32767, f));
        }
        return;
      case 7: if ((n = this.propertyNumber(v)) !== null) d.visible = n !== 0; return;
      case 10:
        if ((n = this.propertyNumber(v)) !== null) {
          n %= 360;
          if (n < -180) n += 360; else if (n > 180) n -= 360;
          d.setRotation(n);
        }
        return;
      case 13: d.setName(this.toStr(this.version >= 7 && typeof v === 'number' && Number.isNaN(v) ? 0 : v)); return;
      case 19: { const q = this.toStr(v).toLowerCase(); if (['low', 'medium', 'high', 'best'].includes(q)) this.player.quality = q.toUpperCase(); return; }
      case 4: case 5: case 11: case 12: case 14: case 15: case 20: case 21: return;
      default: throw new Unsupported('set display property ' + DISPLAY_PROPS[idx]);
    }
  }

  // ---------------------------------------------------------- calls
  callMethod(obj, name, args, special) {   // object.rs call_method / super_object.rs call_method
    if (obj.native && obj.native.kind === 'super') {
      const z = obj.native;
      const r = this.searchPrototype(this.superProto(z), name, z.this, !special);
      if (!r || !(r[0] instanceof AvmObject)) return undefined;
      return this.execCallable(r[0], z.this, args, z.depth + r[1] + 1);
    }
    const d = obj.native && obj.native.dobj;
    if (d && d.removed) return undefined;
    const found = this.searchPrototype(obj, name, obj, !special);
    const fn = found && found[0];
    if (!(fn instanceof AvmObject)) { if (TRACE_MISSING && !special) traceMissing('method', name, obj, this); return undefined; }
    return this.execCallable(fn, obj, args, Math.max(found[1], 1));
  }
  // function.rs exec with an explicit prototype depth (for `super`); natives ignore it.
  execCallable(fnObj, thisVal, args, depth) {
    const n = fnObj.native;
    if (!n || n.kind !== 'function') return undefined;
    if (n.native) return n.native(this, this.coerceToObject(thisVal), args);
    return this.execFunction(n.fn, thisVal, args, fnObj, depth);
  }
  call(fnObj, thisVal, args) {   // script_object.rs call: functions at depth 0; `super()` runs the base constructor
    const n = fnObj.native;
    if (n && n.kind === 'super') return this.superCall(n, args);
    if (!n || n.kind !== 'function') return undefined;
    if (n.native) return n.native(this, this.coerceToObject(thisVal), args);
    return this.execFunction(n.fn, thisVal, args, fnObj, 0);
  }
  superCall(z, args) {   // super_object.rs call
    const base = this.superBase(z);
    if (!base) return undefined;
    const r = this.searchPrototype(base, '__constructor__', base, false);
    const ctor = r && r[0];
    if (!(ctor instanceof AvmObject) || !ctor.native || ctor.native.kind !== 'function') return undefined;
    return this.execConstructor(ctor, z.this, args, z.depth + 1);
  }
  constructOnExisting(ctor, thisObj, args) {   // function.rs construct_on_existing
    const n = ctor.native;
    if (!n || n.kind !== 'function') return;
    thisObj.defineValue('__constructor__', ctor, F.DONT_ENUM);
    if (this.version < 7) thisObj.defineValue('constructor', ctor, F.DONT_ENUM);
    this.execConstructor(ctor, thisObj, args, 1);
  }
  execConstructor(ctor, thisObj, args, depth) {   // function.rs exec_constructor
    const n = ctor.native;
    if (n.ctor) return n.ctor(this, this.coerceToObject(thisObj), args);
    if (n.native) return n.native(this, this.coerceToObject(thisObj), args);
    return this.execFunction(n.fn, thisObj, args, ctor, depth);
  }
  construct(ctor, args) {
    const n = ctor.native;
    if (!n || n.kind !== 'function') return undefined;
    const prototype = this.getProp(ctor, 'prototype');
    const obj = new AvmObject(prototype instanceof AvmObject ? prototype : null);
    obj.defineValue('__constructor__', ctor, F.DONT_ENUM);
    if (this.version < 7) obj.defineValue('constructor', ctor, F.DONT_ENUM);
    if (n.ctor) { const r = n.ctor(this, obj, args); return r === undefined ? obj : r; }
    if (n.native) { n.native(this, obj, args); return obj; }
    this.execFunction(n.fn, obj, args, ctor, 1);
    return obj;
  }
  execFunction(fn, thisVal, args, callee, depth = 0) {
    const act = this.current;
    const thisObj = thisVal instanceof AvmObject ? thisVal : null;
    const target = act ? act.targetClipOrRoot() : this.player.root;
    const thisDo = (thisObj && thisObj.native && thisObj.native.dobj) || target;
    const resolved = this.resolveRef(fn.baseClip);
    const baseClip = resolved ? resolved.native.dobj : thisDo;
    const scope = new Scope(fn.scope, 'local', new AvmObject(null));
    const localThis = fn.flags & (PRELOAD_THIS | SUPPRESS_THIS) ? (act ? act.thisValue : undefined) : thisVal;
    const regs = new Array(fn.registerCount).fill(undefined);
    const frame = new Activation(this, scope, fn.constantPool, baseClip, localThis, callee, regs);
    let r = 1;
    if (fn.flags & PRELOAD_THIS) { regs[r++] = fn.flags & SUPPRESS_THIS ? undefined : thisVal; }
    if (!(fn.flags & SUPPRESS_ARGUMENTS) || (fn.flags & PRELOAD_ARGUMENTS)) {
      const argsObj = this.makeArray(args);
      argsObj.defineValue('callee', callee, F.DONT_ENUM);
      argsObj.defineValue('caller', act && act.callee ? act.callee : null, F.DONT_ENUM);
      if (fn.flags & PRELOAD_ARGUMENTS) regs[r++] = argsObj;
      else scope.values.defineValue('arguments', argsObj);
    }
    // function.rs load_super: a `super` object when `this` is an object and super is not suppressed.
    const zuper = thisObj && !(fn.flags & SUPPRESS_SUPER) ? new AvmObject(null, { kind: 'super', this: thisObj, depth }) : undefined;
    if (fn.flags & PRELOAD_SUPER) regs[r++] = zuper;
    else if (zuper) scope.values.defineValue('super', zuper);
    if (fn.flags & PRELOAD_ROOT) regs[r++] = baseClip.avm1Root().obj;
    if (fn.flags & PRELOAD_PARENT) { if (baseClip.parent && !baseClip.parent.isStage) regs[r++] = baseClip.parent.obj; }
    if (fn.flags & PRELOAD_GLOBAL) regs[r++] = this.globals;
    fn.params.forEach((param, i) => {
      const v = i < args.length ? args[i] : undefined;
      if (param.register) { if (param.register < regs.length) regs[param.register] = v; }
      else scope.values.defineValue(param.name, v);
    });
    return frame.run(fn.body);
  }
  // runtime.rs notify_system_listeners -> as_broadcaster.rs broadcast_internal on _global[name].
  notifySystemListeners(name, method, args) {
    const b = this.getProp(this.globals, name);
    const broadcaster = b instanceof AvmObject ? b : this.coerceToObject(b);
    return this.broadcast(broadcaster, method, args);
  }
  broadcast(broadcaster, method, args) {
    const listeners = this.getProp(broadcaster, '_listeners');
    if (!(listeners instanceof AvmObject)) return false;
    const length = this.toI32(this.getProp(listeners, 'length'));
    for (let i = 0; i < length; i++) {
      const listener = this.getProp(listeners, String(i));
      const obj = listener instanceof AvmObject ? listener : (listener instanceof ClipRef ? this.asObject(listener) : null);
      if (!obj) continue;
      if (method === '') this.call(obj, listener, args);
      else this.callMethod(obj, method, args, true);
    }
    return length > 0;
  }
  // value.rs instance_of + object.rs is_instance_of (prototype chain and implemented interfaces).
  instanceOf(objVal, classVal) {
    if (isPrimitive(objVal)) return false;
    const cls = classVal instanceof AvmObject ? classVal : (classVal instanceof ClipRef ? this.asObject(classVal) : (isPrimitive(classVal) && classVal !== undefined && classVal !== null ? this.coerceToObject(classVal) : null));
    if (!cls) return false;
    const proto = this.getProp(cls, 'prototype');
    if (!(proto instanceof AvmObject)) return false;
    const obj = this.asObject(objVal);
    if (!obj) return false;
    for (let t = obj, p = this.protoOf(obj); p instanceof AvmObject; t = p, p = this.protoOf(p)) {
      const stack = [p];
      while (stack.length) {
        const i = stack.pop();
        if (i === proto) return true;
        if (i.interfaces) stack.push(...i.interfaces);
      }
    }
    return false;
  }
  makeArray(items) {
    const a = new AvmObject(this.protos.array, { kind: 'array' });
    items.forEach((v, i) => a.defineValue(String(i), v));
    a.defineValue('length', items.length, F.DONT_ENUM);
    return a;
  }
  // interactive.rs should_fire_event_handlers: SWF6+ only (key events need focus; no keyboard focus here).
  shouldFireEventHandlers(d, keyEvent = false) { return this.version >= 6 && !keyEvent; }
  runAction(clip, code) {
    const clipObj = clip.obj || this.objectOf(clip);
    const scope = new Scope(this.globalScope, 'target', clipObj);
    const act = new Activation(this, scope, this.constantPool, clip, clipObj, null, null);
    act.run(code);
  }
  // A host callback (timer) in an activation based on `clip` (Activation::from_nothing).
  runCallback(clip, fn) {
    const act = new Activation(this, this.globalScope, this.constantPool, clip, undefined, null, null);
    const prev = this.current;
    this.current = act;
    try { return fn(); } finally { this.current = prev; }
  }
  runMethod(clip, obj, name, args) {
    const act = new Activation(this, this.globalScope, this.constantPool, clip, undefined, null, null);
    const prev = this.current;
    this.current = act;
    try { this.callMethod(obj, name, args, true); } finally { this.current = prev; }
  }
}
const NOT_FOUND = Symbol('not found');
function isPrimitive(v) { return !(v instanceof AvmObject || v instanceof ClipRef); }
function parseLevelId(digits) {
  let neg = false, i = 0;
  if (digits[0] === '-') { neg = true; i = 1; }
  let id = 0;
  for (; i < digits.length && digits[i] >= '0' && digits[i] <= '9'; i++) id = (Math.imul(id, 10) + (digits.charCodeAt(i) - 48)) | 0;
  return neg ? (-id) | 0 : id;
}
function slashPath(d) {
  if (d.isLevel) return '/';
  const parts = [];
  for (let o = d; o && !o.isLevel; o = o.parent) parts.unshift(o.name || '');
  return '/' + parts.join('/');
}

// ------------------------------------------------------------------ activation
class Activation {
  constructor(vm, scope, constantPool, baseClip, thisValue, callee, localRegs) {
    this.vm = vm;
    this.scope = scope;
    this.constantPool = constantPool;
    this.baseClip = baseClip;
    this.targetClip = baseClip;
    this.thisValue = thisValue;
    this.callee = callee;
    this.localRegs = localRegs;
  }
  targetClipOrRoot() { return this.targetClip || this.baseClip.avm1Root(); }
  register(id) {
    const regs = this.localRegs;
    if (regs && id < regs.length) return regs[id];
    if (regs && regs.length) return undefined;
    return id < 4 ? this.vm.registers[id] : undefined;
  }
  setRegister(id, v) {
    const regs = this.localRegs;
    if (regs && id < regs.length) { regs[id] = v; return; }
    if (id < 4) this.vm.registers[id] = v;
  }
  continueIfBaseClipExists() { return !this.baseClip.removed; }

  run(code) {
    const vm = this.vm;
    const prev = vm.current;
    vm.current = this;
    try { return this.exec(program(code)); } finally { vm.current = prev; }
  }
  exec(prog) {
    const vm = this.vm, st = vm.stack;
    let pc = prog.start;
    const n = prog.end;
    while (pc < n) {
      if (++vm.actions > ACTION_LIMIT) throw new ExecutionTimeout('A script ran past ' + ACTION_LIMIT + ' actions in one frame');
      const ins = prog.get(pc);
      pc = ins.next;
      switch (ins.op) {
        case -1: break; // unknown opcode
        case 0x00: return undefined;
        case 0x96: {
          const types = ins.types, vals = ins.vals;
          for (let i = 0; i < types.length; i++) {
            const t = types[i], v = vals[i];
            let x;
            switch (t) {
              case 0: case 1: case 6: case 7: x = v; break;
              case 2: x = null; break;
              case 3: x = undefined; break;
              case 4: x = this.register(v); break;
              case 5: x = v; break;
              case 8: x = v < this.constantPool.length ? this.constantPool[v] : undefined; break;
            }
            vm.stackPush(x);
          }
          break;
        }
        case 0x17: vm.pop(); break;
        case 0x88: vm.constantPool = ins.strings; this.constantPool = vm.constantPool; break;  // read-only: shared, not copied
        case 0x87: { const v = vm.pop(); st.push(v); this.setRegister(ins.reg, v); break; }
        case 0x99: pc = ins.target; break;
        case 0x9d: if (vm.toBool(vm.pop())) pc = ins.target; break;
        case 0x0b: { const a = vm.toNumber(vm.pop()); const b = vm.toNumber(vm.pop()); st.push(b - a); break; }
        case 0x0c: { const a = vm.pop(), b = vm.pop(); st.push(vm.toNumber(b) * vm.toNumber(a)); break; }
        case 0x0d: { const a = vm.toNumber(vm.pop()); const b = vm.toNumber(vm.pop()); st.push(a === 0 && vm.version < 5 ? '#ERROR#' : b / a); break; }
        case 0x3f: { const a = vm.toNumber(vm.pop()); const b = vm.toNumber(vm.pop()); st.push(b % a); break; }
        case 0x50: st.push(vm.toNumber(vm.pop()) + 1); break;
        case 0x51: st.push(vm.toNumber(vm.pop()) - 1); break;
        case 0x18: st.push(vm.toI32(vm.pop())); break;
        case 0x47: {
          const a = vm.toPrimitive(vm.pop()), b = vm.toPrimitive(vm.pop());
          if (typeof a === 'string' || typeof b === 'string') {
            st.push((typeof b === 'string' ? b : vm.toStr(b)) + (typeof a === 'string' ? a : vm.toStr(a)));
          } else st.push(vm.toNumber(b) + vm.toNumber(a));
          break;
        }
        case 0x10: { const a = vm.pop(), b = vm.pop(); st.push(vm.toBool(b) && vm.toBool(a)); break; }
        case 0x11: { const a = vm.pop(), b = vm.pop(); st.push(vm.toBool(b) || vm.toBool(a)); break; }
        case 0x12: st.push(!vm.toBool(vm.pop())); break;
        case 0x48: { const a = vm.pop(), b = vm.pop(); st.push(vm.abstractLt(b, a)); break; }
        case 0x67: { const a = vm.pop(), b = vm.pop(); st.push(vm.abstractLt(a, b)); break; }
        case 0x49: { const a = vm.pop(), b = vm.pop(); st.push(vm.abstractEq(b, a)); break; }
        case 0x60: { const a = vm.toI32(vm.pop()), b = vm.toI32(vm.pop()); st.push(a & b); break; }
        case 0x61: { const a = vm.toI32(vm.pop()), b = vm.toI32(vm.pop()); st.push(a | b); break; }
        case 0x62: { const a = vm.toI32(vm.pop()), b = vm.toI32(vm.pop()); st.push(b ^ a); break; }
        case 0x63: { const a = vm.toI32(vm.pop()) & 31, b = vm.toI32(vm.pop()); st.push(b << a); break; }
        case 0x64: { const a = (vm.toI32(vm.pop()) >>> 0) & 31, b = vm.toI32(vm.pop()); st.push(b >> a); break; }
        case 0x65: { const a = (vm.toI32(vm.pop()) >>> 0) & 31, b = vm.toI32(vm.pop()) >>> 0; st.push(b >>> a); break; }
        case 0x4c: { const v = vm.pop(); st.push(v); st.push(v); break; }
        case 0x30: {
          const max = V.asI32(vm.toNumber(vm.pop()));
          st.push(max > 0 ? vm.player.rng.next() % max : 0);
          break;
        }
        case 0x1c: {
          const path = vm.toStr(vm.pop());
          let value = this.getVariable(path)[1];
          // value.rs as_swf4_variable: a display object read through GetVariable is undefined in SWF4.
          if (vm.version <= 4 && (value instanceof ClipRef || (value instanceof AvmObject && value.native && value.native.dobj))) value = undefined;
          vm.stackPush(value);
          break;
        }
        case 0x1d: { const value = vm.pop(); const path = vm.toStr(vm.pop()); this.setVariable(path, value); break; }
        case 0x3c: { const value = vm.pop(); const name = vm.toStr(vm.pop()); this.defineLocal(name, value); break; }
        case 0x4e: {
          const name = vm.toStr(vm.pop());
          const obj = vm.coerceToObject(vm.pop());
          vm.stackPush(vm.getProp(obj, name));
          break;
        }
        case 0x4f: {
          const value = vm.pop();
          const name = vm.toStr(vm.pop());
          const obj = vm.coerceToObject(vm.pop());
          vm.setProp(obj, name, value);
          break;
        }
        case 0x3d: {
          const fnName = vm.toStr(vm.pop());
          const numArgs = V.toUint32(vm.toNumber(vm.pop()));
          const args = this.popArgs(numArgs);
          const [holder, fn] = this.getVariable(fnName);
          let result;
          if (fn instanceof AvmObject) {
            const t = this.targetClipOrRoot();
            result = vm.call(fn, holder ? holder : (t.obj || undefined), args);
          } else if (TRACE_MISSING) traceMissing('function', fnName, null);
          vm.stackPush(result);
          if (!this.continueIfBaseClipExists()) return undefined;
          break;
        }
        case 0x52: {
          const methodName = vm.pop();
          const objVal = vm.pop();
          const numArgs = V.toUint32(vm.toNumber(vm.pop()));
          const args = this.popArgs(numArgs);
          if (objVal === undefined || objVal === null) { vm.stackPush(undefined); break; }
          const obj = vm.coerceToObject(objVal);
          const name = methodName === undefined ? '' : vm.toStr(methodName);
          let result;
          if (name === '') result = vm.call(obj, undefined, args);
          else result = vm.callMethod(obj, name, args, false);
          vm.stackPush(result);
          if (!this.continueIfBaseClipExists()) return undefined;
          break;
        }
        case 0x40: {
          const fnName = vm.toStr(vm.pop());
          const numArgs = V.toUint32(vm.toNumber(vm.pop()));
          const args = this.popArgs(numArgs);
          const ctor = vm.coerceToObject(this.resolve(fnName)[1]);
          if (TRACE_MISSING && !(ctor.native && ctor.native.kind === 'function')) traceMissing('class', fnName, null);
          vm.stackPush(vm.construct(ctor, args));
          if (!this.continueIfBaseClipExists()) return undefined;
          break;
        }
        case 0x43: {
          const num = vm.toNumber(vm.pop());
          let result;
          if (num < 0 || num > 2147483647) result = undefined;
          else {
            const obj = new AvmObject(vm.protos.object);
            for (let i = 0; i < Math.trunc(num); i++) {
              const value = vm.pop();
              const name = vm.toStr(vm.pop());
              vm.setProp(obj, name, value);
            }
            result = obj;
          }
          vm.stackPush(result);
          break;
        }
        case 0x3e: return vm.pop();
        case 0x9b: case 0x8e: {
          const f = ins.fn;
          const bc = vm.objectOf(this.baseClip);
          const baseRef = new ClipRef(this.baseClip.path(), bc);
          const fn = new F.AvmFunction({ name: f.name, params: f.params, registerCount: f.registerCount, flags: f.flags,
            body: f.body, scope: this.scope, constantPool: this.constantPool, baseClip: baseRef });
          const fnObj = vm.makeFunction(fn);
          if (f.name) this.defineLocal(f.name, fnObj); else st.push(fnObj);
          break;
        }
        case 0x81: { const c = this.targetClip; if (c && c.isClip()) c.gotoFrame(ins.frame + 1, true); break; }
        case 0x8c: {
          const c = this.targetClip;
          if (c && c.isClip()) { const f = c.frameLabelToNumber(ins.str); if (f !== undefined) c.gotoFrame(f, true); }
          break;
        }
        case 0x9f: {
          const c = this.targetClipOrRoot();
          if (c.isClip()) { const frame = vm.pop(); vm.gotoFrameValue(c, frame, !ins.play, ins.sceneBias); }
          break;
        }
        case 0x04: { const c = this.targetClip; if (c && c.isClip()) c.nextFrame(); break; }
        case 0x06: { const c = this.targetClip; if (c && c.isClip()) c.play(); break; }
        case 0x07: { const c = this.targetClip; if (c && c.isClip()) c.stop(); break; }
        case 0x09: break; // stopAllSounds: audio only
        case 0x26: { const v = vm.pop(); vm.player.trace(v === undefined ? 'undefined' : vm.toStr(v)); break; }
        case 0x83: { // getURL: navigation is inert; FSCommand goes to the host (fscommand.rs)
          if (TRACE_MISSING && !/^fscommand:/i.test(ins.url)) traceMissing('getURL', ins.url + ' -> ' + ins.target, null);
          if (/^fscommand:/i.test(ins.url)) vm.player.fscommand(ins.url.slice(10), ins.target);
          break;
        }
        case 0x9a: { // getURL2 / loadVariables: only FSCommand has an effect headless
          const target = vm.toStr(vm.pop());
          const url = vm.toStr(vm.pop());
          if (TRACE_MISSING && !/^fscommand:/i.test(url)) traceMissing('getURL2', `${url} -> ${target} (flags ${ins.flags})`, null);
          if (/^fscommand:/i.test(url)) vm.player.fscommand(url.slice(10), target);
          break;
        }
        case 0x27: { // StartDrag (activation.rs action_start_drag)
          const target = vm.pop();
          const startClip = this.targetClipOrRoot();
          const dobj = this.resolveTargetDisplayObject(startClip, target, true);
          const lockCenter = vm.toI32(vm.pop()) === 1;
          const constrain = vm.toI32(vm.pop()) === 1;
          let constraint = null;
          if (constrain) {
            const yMax = vm.toNumber(vm.pop()), xMax = vm.toNumber(vm.pop());
            const yMin = vm.toNumber(vm.pop()), xMin = vm.toNumber(vm.pop());
            constraint = [xMin, yMin, xMax, yMax];
          }
          if (dobj) vm.player.startDrag(dobj, lockCenter, constraint);
          break;
        }
        case 0x28: vm.player.stopDrag(); break;
        case 0x8a: { // WaitForFrame: skip N actions when the frame is not loaded
          let loaded = true;
          if (ins.frame > 16000) loaded = false;
          else {
            const c = this.targetClip;
            if (c && c.isClip()) loaded = c.framesLoaded() >= Math.min(ins.frame, c.headerFrames);
          }
          if (!loaded) for (let i = 0; i < ins.skip && pc < n; i++) pc = prog.get(pc).next;
          break;
        }
        case 0x8b: this.setTarget(ins.str); break;
        case 0x20: {
          const target = vm.pop();
          if (this.baseClip.removed) { this.targetClip = null; break; }
          // SetTarget2(undefined): SWF7+ clears the target clip, SWF6 and below reset it to the base clip.
          if (target === undefined) this.targetClip = vm.version > 6 ? null : this.baseClip;
          else { this.setTarget(vm.toStr(target)); break; }
          this.scope = newTargetScope(this.scope, vm.objectOf(this.targetClip || this.baseClip));
          break;
        }
        case 0x22: {
          const idx = vm.toNumber(vm.pop());
          const path = vm.pop();
          const clip = this.targetClip ? this.resolveTargetDisplayObject(this.targetClip, path, true)
            : this.resolveTargetDisplayObject(this.baseClip, path, false);
          let result;
          if (clip && Number.isFinite(idx) && idx > -1 && Math.trunc(idx) < DISPLAY_PROPS.length) result = vm.getDisplayProperty(clip, Math.trunc(idx));
          vm.stackPush(result);
          break;
        }
        case 0x23: {
          const value = vm.pop();
          const idx = vm.toNumber(vm.pop());
          const path = vm.pop();
          const clip = this.targetClip ? this.resolveTargetDisplayObject(this.targetClip, path, true)
            : this.resolveTargetDisplayObject(this.baseClip, path, false);
          if (clip && Number.isFinite(idx) && idx > -1 && Math.trunc(idx) < DISPLAY_PROPS.length) vm.setDisplayProperty(clip, Math.trunc(idx), value);
          break;
        }
        case 0x24: {   // CloneSprite: depth, target name, source
          const depth = vm.toI32(vm.pop()), target = vm.toStr(vm.pop()), source = vm.pop();
          const clip = this.resolveTargetDisplayObject(this.targetClipOrRoot(), source, true);
          if (clip) vm.player.cloneSprite(clip, target, depth, null);
          break;
        }
        case 0x25: {
          const target = vm.pop();
          const clip = this.resolveTargetDisplayObject(this.targetClipOrRoot(), target, true);
          if (clip) {
            vm.player.removeDisplayObject(clip);
            if (this.targetClip && this.targetClip.removed) {
              this.targetClip = this.baseClip;
              this.scope = newTargetScope(this.scope, vm.objectOf(this.targetClipOrRoot()));
            }
          }
          break;
        }
        case 0x0a: { const a = vm.pop(), b = vm.pop(); st.push(vm.toNumber(b) + vm.toNumber(a)); break; }
        case 0x0e: { const a = vm.toNumber(vm.pop()), b = vm.toNumber(vm.pop()); st.push(b === a); break; }
        case 0x0f: { const a = vm.pop(), b = vm.pop(); st.push(vm.toNumber(b) < vm.toNumber(a)); break; }
        case 0x13: { const a = vm.toStr(vm.pop()), b = vm.toStr(vm.pop()); st.push(b === a); break; }
        case 0x14: st.push(vm.toStr(vm.pop()).length); break;
        case 0x15: {
          const lenI = vm.toI32(vm.pop());
          const startI = vm.toI32(vm.pop());
          const s = vm.toStr(vm.pop());
          const start = startI >= 1 ? startI - 1 : 0;
          let end = s.length;
          if (lenI >= 0 && start + lenI <= s.length) end = start + lenI;
          st.push(s.slice(Math.min(start, end), end));
          break;
        }
        case 0x21: { const a = vm.toStr(vm.pop()), b = vm.toStr(vm.pop()); st.push(b + a); break; }
        case 0x29: { const a = vm.toStr(vm.pop()), b = vm.toStr(vm.pop()); st.push(b < a); break; }
        case 0x68: { const a = vm.pop(), b = vm.pop(); st.push(vm.toStr(b) > vm.toStr(a)); break; }
        case 0x34: st.push(vm.player.getTimer()); break;
        case 0x3a: {
          const name = vm.toStr(vm.pop());
          const o = vm.asObject(vm.pop());
          st.push(o ? vm.deleteProp(o, name) : false);
          break;
        }
        case 0x3b: {
          const name = vm.toStr(vm.pop());
          const sep = Math.max(name.lastIndexOf(':'), name.lastIndexOf('.'));
          let ok = false;
          if (sep >= 0) {
            const o = vm.asObject(this.getVariable(name.slice(0, sep))[1]);
            if (o) ok = vm.deleteProp(o, name.slice(sep + 1));
          } else {
            for (let s = this.scope; s; s = s.parent) {
              if (vm.hasProperty(s.values, name)) { ok = vm.deleteProp(s.values, name); break; }
            }
          }
          st.push(ok);
          break;
        }
        case 0x41: {
          const name = vm.toStr(vm.pop());
          if (!this.inLocalScope() && (name.includes(':') || name.includes('.'))) {
            if (this.getVariable(name)[1] === undefined) this.setVariable(name, undefined);
          } else if (!vm.hasProperty(this.scope.values, name)) this.defineLocal(name, undefined);
          break;
        }
        case 0x42: {
          const num = vm.toNumber(vm.pop());
          if (num < 0 || num > 2147483647) { st.push(undefined); break; }
          const items = [];
          for (let i = 0; i < Math.trunc(num); i++) items.push(vm.pop());
          vm.stackPush(vm.makeArray(items));
          break;
        }
        case 0x44: st.push(vm.typeOf(vm.pop())); break;
        case 0x45: {
          const o = vm.coerceToObject(vm.pop());
          st.push(o.native && o.native.dobj ? o.native.dobj.path() : undefined);
          break;
        }
        case 0x46: case 0x55: {
          const v = ins.op === 0x46 ? this.getVariable(vm.toStr(vm.pop()))[1] : vm.pop();
          st.push(undefined);
          const o = vm.asObject(v);
          if (o) { const keys = vm.getKeys(o); for (let i = keys.length - 1; i >= 0; i--) vm.stackPush(keys[i]); }
          break;
        }
        case 0x4a: st.push(vm.toNumber(vm.pop())); break;
        case 0x4b: st.push(vm.toStr(vm.pop())); break;
        case 0x4d: { const a = vm.pop(), b = vm.pop(); st.push(a); st.push(b); break; }
        // ------------------------------------------------ AS2 classes (activation.rs)
        case 0x69: { // Extends
          const superclass = vm.coerceToObject(vm.pop());
          const subclass = vm.coerceToObject(vm.pop());
          const superProto = vm.getProp(superclass, 'prototype');
          const subProto = new AvmObject(superProto instanceof AvmObject ? superProto : null);
          subProto.defineValue('constructor', superclass, F.DONT_ENUM);
          subProto.defineValue('__constructor__', superclass, F.DONT_ENUM);
          vm.setProp(subclass, 'prototype', subProto);
          break;
        }
        case 0x53: { // NewMethod
          const methodName = vm.pop();
          const objVal = vm.pop();
          const numArgs = V.toUint32(vm.toNumber(vm.pop()));
          const args = this.popArgs(numArgs);
          if (objVal === undefined || objVal === null) { vm.stackPush(undefined); break; }
          const obj = vm.coerceToObject(objVal);
          const name = methodName === undefined ? '' : vm.toStr(methodName);
          let result;
          if (name === '') result = vm.construct(obj, args);
          else {
            const ctor = vm.getProp(obj, name);
            result = ctor instanceof AvmObject ? vm.construct(ctor, args) : undefined;
            if (TRACE_MISSING && !(ctor instanceof AvmObject)) traceMissing('class', name, obj, vm);
          }
          vm.stackPush(result);
          if (!this.continueIfBaseClipExists()) return undefined;
          break;
        }
        case 0x54: { // InstanceOf
          const constr = vm.pop(), obj = vm.pop();
          st.push(vm.instanceOf(obj, constr));
          break;
        }
        case 0x2b: { // CastOp
          const obj = vm.pop(), constr = vm.pop();
          if (isPrimitive(obj)) vm.coerceToObject(obj);
          st.push(vm.instanceOf(obj, constr) ? obj : null);
          break;
        }
        case 0x2c: { // ImplementsOp
          const ctorVal = vm.pop();
          const constructor = ctorVal instanceof AvmObject ? ctorVal : (ctorVal instanceof ClipRef ? vm.asObject(ctorVal) : null);
          const countVal = vm.pop();
          let count = isPrimitive(countVal) ? vm.toI32(countVal) : 0;
          count = Math.max(0, Math.min(count >>> 0, st.length));
          if (count > 0) {
            const interfaces = [];
            for (let i = 0; i < count; i++) {
              const v = vm.pop();
              const o = v instanceof AvmObject ? v : (v instanceof ClipRef ? vm.asObject(v) : null);
              if (o) { const proto = vm.getProp(o, 'prototype'); if (proto instanceof AvmObject) interfaces.push(proto); }
            }
            if (constructor && vm.version >= 7) {
              const proto = vm.getProp(constructor, 'prototype');
              if (proto instanceof AvmObject) proto.interfaces = interfaces;
            }
          }
          break;
        }
        case 0x08: vm.player.toggleQuality(); break; // ToggleQuality
        // ------------------------------------------------ SWF4 multibyte/char string ops (activation.rs)
        case 0x31: st.push(vm.toStr(vm.pop()).length); break; // MBStringLength
        case 0x32: { // CharToAscii (ord)
          const str = vm.toStr(vm.pop());
          const c = str.length ? str.charCodeAt(0) : 0;
          st.push(c >= 0xd800 && c <= 0xdfff ? 0xfffd : c);   // utf16_code_unit_to_char
          break;
        }
        case 0x33: { // AsciiToChar (chr)
          const c = vm.toI32(vm.pop()) & 0xffff;
          st.push(c === 0 ? '' : (vm.version < 6 || !(c >= 0xd800 && c <= 0xdfff)) ? String.fromCharCode(c) : '\ufffd');
          break;
        }
        case 0x35: { // MBStringExtract (mbsubstring), 1-based
          let len = vm.toI32(vm.pop());
          let start = vm.toI32(vm.pop());
          const str = vm.toStr(vm.pop());
          start = start >= 1 ? start - 1 : 0;
          const end = len >= 0 && start + len <= str.length ? start + len : str.length;
          st.push(str.slice(Math.min(start, end), end));
          break;
        }
        case 0x36: { // MBCharToAscii (mbord)
          const str = vm.toStr(vm.pop());
          const c = str.length ? str.charCodeAt(0) : 0;
          st.push(vm.version < 6 ? (c & 0xff) : (c >= 0xd800 && c <= 0xdfff ? 0xfffd : c));
          break;
        }
        case 0x37: { // MBAsciiToChar (mbchr)
          const c = vm.toI32(vm.pop()) & 0xffff;
          st.push(c === 0 ? '' : (c >= 0xd800 && c <= 0xdfff ? '\ufffd' : String.fromCharCode(c)));
          break;
        }
        case 0x66: { const a = vm.pop(), b = vm.pop(); st.push(vm.strictEquals(a, b)); break; }
        case 0x05: { const c = this.targetClip; if (c && c.isClip()) c.prevFrame(); break; }
        default: throw new Unsupported('opcode 0x' + ins.op.toString(16));
      }
    }
    return undefined;
  }
  popArgs(n) {
    const vm = this.vm;
    const out = [];
    const count = Math.min(n, vm.stack.length);
    for (let i = 0; i < count; i++) {
      const a = vm.stack.pop();
      if (a instanceof ClipRef) { const o = vm.resolveRef(a); out.push(o || a); } else out.push(a);
    }
    return out;
  }

  // ---------------------------------------------------------- variables
  resolve(name) {
    const v = this.vm.version;
    if (v >= 5) {
      const sensitive = v <= 5 ? this.scope.cls === 'local' : v >= 7;
      if (sensitive ? name === 'this' : F.lcAlways(name) === 'this') return [null, this.thisValue];
    }
    return this.scopeResolve(this.scope, name, true);
  }
  scopeResolve(scope, name, topLevel) {
    const vm = this.vm;
    if (vm.hasProperty(scope.values, name)) return [scope.values, vm.getProp(scope.values, name)];
    if (scope.parent) {
      const res = this.scopeResolve(scope.parent, name, false);
      if (topLevel && res[0] === null && res[1] === undefined && vm.hasOwnProperty(scope.values, name)) {
        return [scope.values, vm.getProp(vm.objectOf(this.baseClip.avm1Root()), name)];
      }
      return res;
    }
    return [null, undefined];
  }
  getVariable(path) {
    const vm = this.vm;
    const start = this.targetClipOrRoot();
    const swf5 = vm.version >= 5;
    const sep = swf5 ? Math.max(path.lastIndexOf(':'), path.lastIndexOf('.')) : path.lastIndexOf(':');
    if (sep >= 0) {
      const head = path.slice(0, sep), varName = path.slice(sep + 1);
      if (head === '') return [null, undefined];
      for (let s = this.scope; s; s = s.parent) {
        const obj = this.resolveTargetPath(start.avm1Root(), s.values, head, true, true);
        if (obj && vm.hasProperty(obj, varName)) return [obj, vm.getProp(obj, varName)];
      }
      return [null, undefined];
    }
    if (swf5 && path.includes('/')) {
      for (let s = this.scope; s; s = s.parent) {
        const obj = this.resolveTargetPath(start.avm1Root(), s.values, path, false, false);
        if (obj) return [null, obj];
      }
    }
    const r = this.resolve(path);
    if (TRACE_MISSING_VARS && r[1] === undefined) traceMissing('variable', path, null);
    return r;
  }
  setVariable(path, value) {
    const vm = this.vm;
    const start = this.targetClipOrRoot();
    if (path === '') return;
    if (path === 'this' && vm.version >= 5) { this.thisValue = value; return; }
    const sep = Math.max(path.lastIndexOf(':'), path.lastIndexOf('.'));
    if (sep >= 0) {
      const head = path.slice(0, sep), varName = path.slice(sep + 1);
      for (let s = this.scope; s; s = s.parent) {
        const obj = this.resolveTargetPath(start.avm1Root(), s.values, head, true, true);
        if (obj) { vm.setProp(obj, varName, value); return; }
      }
      return;
    }
    this.scopeSet(this.scope, path, value);
  }
  scopeSet(scope, name, value) {
    const vm = this.vm;
    const d = scope.values.native && scope.values.native.dobj;
    const removed = d ? d.removed : false;
    if (!removed && (scope.cls === 'target' || vm.hasProperty(scope.values, name))) vm.setProp(scope.values, name, value);
    else if (scope.parent) this.scopeSet(scope.parent, name, value);
    else vm.setProp(scope.values, name, value);
  }
  inLocalScope() { return this.scope.cls === 'local'; }
  defineLocal(name, value) {
    if (!this.inLocalScope() && (name.includes(':') || name.includes('.'))) { this.setVariable(name, value); return; }
    this.vm.setProp(this.scope.values, name, value);
  }
  setTarget(target) {
    const vm = this.vm;
    const base = this.baseClip;
    let clip;
    if (target === '') clip = base;
    else {
      const o = this.resolveTargetPath(base.avm1Root(), vm.objectOf(base), target, true, false);
      clip = o && o.native && o.native.dobj && !base.removed ? o.native.dobj : null;
    }
    this.targetClip = clip;
    this.scope = newTargetScope(this.scope, vm.objectOf(this.targetClipOrRoot()));
  }
  resolveTargetDisplayObject(start, target, allowEmpty) {
    const vm = this.vm;
    if (target instanceof AvmObject && target.native && target.native.dobj) return target.native.dobj;
    const path = vm.toStr(target);
    if (!allowEmpty && path === '') return null;
    const o = this.resolveTargetPath(start.avm1Root(), vm.objectOf(start), path, true, false);
    return o && o.native && o.native.dobj ? o.native.dobj : null;
  }
  resolveTargetPath(root, start, path, firstElement, handleThis) {
    const vm = this.vm;
    if (path === '') return start;
    const swf5 = vm.version >= 5;
    let object = start, isSlash = false;
    if (path[0] === '/') { path = path.slice(1); firstElement = false; object = vm.objectOf(root); isSlash = true; }
    while (path.length) {
      if (swf5) while (path[0] === ':') path = path.slice(1);
      const prefix = path.slice(0, 3);
      let val;
      if (prefix === '..' || prefix === '../' || (swf5 && prefix === '..:')) {
        if (path[2] === '/') isSlash = true;
        path = path.slice(3);
        const d = object.native && object.native.dobj;
        if (d && d.parent && !d.parent.isStage) val = d.parent.obj;
        else return null;
      } else {
        let pos = 0;
        for (; pos < path.length; pos++) {
          const c = path[pos];
          if (c === ':' && swf5) break;
          if (c === '.' && swf5 && !isSlash) break;
          if (c === '/') { isSlash = true; break; }
        }
        const name = path.slice(0, pos);
        path = path.slice(pos + 1);
        const lower = F.lc(name);
        if (swf5 && handleThis && name === 'this') val = this.thisValue;
        else if (swf5 && firstElement && name === '_root') val = this.baseClip.avm1Root().obj;
        else if (firstElement && (lower.startsWith('_level') || lower.startsWith('_flash'))) {
          const lv = vm.player.getLevel(parseLevelId(name.slice(6)));
          val = lv ? lv.obj : undefined;
        } else {
          const d = object.native && object.native.dobj;
          const child = d && d.isClip() ? d.childByName(name) : null;
          if (child) val = child.obj || (child.parent && child.parent.obj);
          else val = vm.getProp(object, name);
        }
      }
      firstElement = false;
      const o = vm.asObject(val);
      if (!o) return null;
      object = o;
    }
    return object;
  }
}

module.exports = { VM, Activation, Scope, Unsupported, ExecutionTimeout, ACTION_LIMIT, program, decodeAt, DISPLAY_PROPS };
