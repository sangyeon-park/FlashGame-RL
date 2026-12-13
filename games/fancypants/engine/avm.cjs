'use strict';
// AVM1 interpreter (SWF6) ported from Ruffle cac5c99 avm1/activation.rs, value.rs, scope.rs,
// function.rs, object.rs and object/stage_object.rs.
const F = require('./flash.cjs');
const V = require('./avm1_values.cjs');
const { AvmObject, ClipRef } = F;

const PRELOAD_THIS = 0x1, SUPPRESS_THIS = 0x2, PRELOAD_ARGUMENTS = 0x4, SUPPRESS_ARGUMENTS = 0x8,
  PRELOAD_SUPER = 0x10, SUPPRESS_SUPER = 0x20, PRELOAD_ROOT = 0x40, PRELOAD_PARENT = 0x80, PRELOAD_GLOBAL = 0x100;

const DISPLAY_PROPS = ['_x', '_y', '_xscale', '_yscale', '_currentframe', '_totalframes', '_alpha', '_visible',
  '_width', '_height', '_rotation', '_target', '_framesloaded', '_name', '_droptarget', '_url', '_highquality',
  '_focusrect', '_soundbuftime', '_quality', '_xmouse', '_ymouse'];
const DISPLAY_INDEX = new Map(DISPLAY_PROPS.map((n, i) => [n, i]));

class Unsupported extends Error {}
class ReturnSignal { constructor(value) { this.value = value; } }

// ------------------------------------------------------------------ bytecode decoding
function readStr(buf, pos) {
  let end = pos;
  while (buf[end] !== 0) end++;
  return [buf.toString('latin1', pos, end), end + 1];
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
      if (ins.target < 0) throw new Unsupported('branch before the action block at ' + ins.target);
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

class Program {
  constructor(buf) { this.buf = buf; this.at = new Array(buf.length); }
  get(pc) { return this.at[pc] || (this.at[pc] = decodeAt(this.buf, pc)); }
}
const decoded = new WeakMap();
function program(buf) {
  let p = decoded.get(buf);
  if (!p) { p = new Program(buf); decoded.set(buf, p); }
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
    const proto = typeof v === 'number' ? this.protos.number : typeof v === 'string' ? this.protos.string : this.protos.boolean;
    return new AvmObject(proto, { kind: 'boxed', value: v });
  }

  // ---------------------------------------------------------- conversions
  toPrimitiveNum(v) {
    if (v instanceof AvmObject && !(v.native && v.native.dobj)) return this.callMethod(v, 'valueOf', [], true);
    return v;
  }
  primitiveAsNumber(v) {
    if (v === undefined || v === null) return NaN; // SWF7+ (value.rs coerce_to_f64)
    if (v === false) return 0;
    if (v === true) return 1;
    if (typeof v === 'number') return v;
    if (typeof v === 'string') return V.stringToNumber(v);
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
    if (v === undefined) return 'undefined'; // SWF7+
    if (v === null) return 'null';
    if (v === true) return 'true';
    if (v === false) return 'false';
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
    if (typeof v === 'string') return v.length > 0; // SWF7+ as_bool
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
  getLocalStored(obj, name) {
    const p = obj.props.get(F.lc(name));
    if (p) return [true, p.value];
    const d = obj.native && obj.native.dobj;
    if (d) {
      const r = this.stageGetProperty(d, name);
      if (r !== NOT_FOUND) return [true, r];
    }
    return null;
  }
  getProp(obj, name) {
    let p = obj;
    for (let depth = 0; p && depth < 255; depth++) {
      const r = this.getLocalStored(p, name);
      if (r) return r[1];
      p = p.proto;
    }
    return undefined;
  }
  hasOwnProperty(obj, name) { return obj.props.has(F.lc(name)); }
  hasProperty(obj, name) {
    const d = obj.native && obj.native.dobj;
    if (!d || !d.removed) {
      if (this.hasOwnProperty(obj, name)) return true;
      if (obj.proto && this.hasProperty(obj.proto, name)) return true;
    }
    return !!d && this.hasDisplayObjectProperty(d, name);
  }
  setProp(obj, name, value) {
    if (name === '') return;
    if (obj.native && obj.native.kind === 'array') this.arraySetHook(obj, name, value);
    const d = obj.native && obj.native.dobj;
    if (d && !this.hasOwnProperty(obj, name)) {
      const idx = DISPLAY_INDEX.get(F.lcAlways(name));
      if (idx !== undefined) { this.setDisplayProperty(d, idx, value); return; }
    }
    const key = F.lc(name);
    const p = obj.props.get(key);
    if (p) { if (!(p.attrs & F.READ_ONLY)) p.value = value; }
    else obj.props.set(key, new F.Prop(name, value, 0));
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
    if (p) p.value = n; else obj.props.set('length', new F.Prop('length', n, 0));
  }
  deleteProp(obj, name) {
    const key = F.lc(name);
    const p = obj.props.get(key);
    if (p && !(p.attrs & F.DONT_DELETE)) { obj.props.delete(key); return true; }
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
    if (magic) {
      const lower = F.lc(name);
      if (lower === '_root') return d.avm1Root().obj;
      if (lower === '_parent') return d.parent && !d.parent.isStage ? this.objectOf(d.parent) : undefined;
      if (lower === '_global') return this.globals;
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
    if (magic) {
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
      case 19: return this.player.quality;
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
      case 13: d.setName(this.toStr(typeof v === 'number' && Number.isNaN(v) ? 0 : v)); return;
      case 19: { const q = this.toStr(v).toLowerCase(); if (['low', 'medium', 'high', 'best'].includes(q)) this.player.quality = q.toUpperCase(); return; }
      case 4: case 5: case 11: case 12: case 14: case 15: case 20: case 21: return;
      default: throw new Unsupported('set display property ' + DISPLAY_PROPS[idx]);
    }
  }

  // ---------------------------------------------------------- calls
  callMethod(obj, name, args, special) {
    const d = obj.native && obj.native.dobj;
    if (d && d.removed) return undefined;
    let p = obj, fn;
    for (let depth = 0; p && depth < 255; depth++) {
      const r = this.getLocalStored(p, name);
      if (r) { fn = r[1]; break; }
      p = p.proto;
    }
    if (!(fn instanceof AvmObject)) return undefined;
    return this.call(fn, obj, args);
  }
  call(fnObj, thisVal, args) {
    const n = fnObj.native;
    if (!n || n.kind !== 'function') return undefined;
    if (n.native) return n.native(this, this.coerceToObject(thisVal), args);
    return this.execFunction(n.fn, thisVal, args, fnObj);
  }
  construct(ctor, args) {
    const n = ctor.native;
    if (!n || n.kind !== 'function') return undefined;
    const prototype = this.getProp(ctor, 'prototype');
    const obj = new AvmObject(prototype instanceof AvmObject ? prototype : null);
    obj.defineValue('__constructor__', ctor, F.DONT_ENUM);
    if (n.ctor) { const r = n.ctor(this, obj, args); return r === undefined ? obj : r; }
    if (n.native) { n.native(this, obj, args); return obj; }
    this.execFunction(n.fn, obj, args, ctor);
    return obj;
  }
  execFunction(fn, thisVal, args, callee) {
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
    if (fn.flags & PRELOAD_SUPER) regs[r++] = undefined;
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
  makeArray(items) {
    const a = new AvmObject(this.protos.array, { kind: 'array' });
    items.forEach((v, i) => a.defineValue(String(i), v));
    a.defineValue('length', items.length, F.DONT_ENUM);
    return a;
  }
  shouldFireEventHandlers() { return true; }
  runAction(clip, code) {
    const clipObj = clip.obj || this.objectOf(clip);
    const scope = new Scope(this.globalScope, 'target', clipObj);
    const act = new Activation(this, scope, this.constantPool, clip, clipObj, null, null);
    act.run(code);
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
    let pc = 0;
    const n = prog.buf.length;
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
        case 0x0d: { const a = vm.toNumber(vm.pop()); const b = vm.toNumber(vm.pop()); st.push(b / a); break; }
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
        case 0x1c: { const path = vm.toStr(vm.pop()); vm.stackPush(this.getVariable(path)[1]); break; }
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
          }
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
        case 0x83: break; // getURL: navigation only
        case 0x9a: vm.pop(); vm.pop(); break;
        case 0x8b: this.setTarget(ins.str); break;
        case 0x20: {
          const target = vm.pop();
          if (this.baseClip.removed) { this.targetClip = null; break; }
          // SWF7+: SetTarget2(undefined) clears the target clip.
          if (target === undefined) this.targetClip = null;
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
    if (F.lc(name) === 'this') return [null, this.thisValue];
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
    const sep = Math.max(path.lastIndexOf(':'), path.lastIndexOf('.'));
    if (sep >= 0) {
      const head = path.slice(0, sep), varName = path.slice(sep + 1);
      if (head === '') return [null, undefined];
      for (let s = this.scope; s; s = s.parent) {
        const obj = this.resolveTargetPath(start.avm1Root(), s.values, head, true, true);
        if (obj && vm.hasProperty(obj, varName)) return [obj, vm.getProp(obj, varName)];
      }
      return [null, undefined];
    }
    if (path.includes('/')) {
      for (let s = this.scope; s; s = s.parent) {
        const obj = this.resolveTargetPath(start.avm1Root(), s.values, path, false, false);
        if (obj) return [null, obj];
      }
    }
    return this.resolve(path);
  }
  setVariable(path, value) {
    const vm = this.vm;
    const start = this.targetClipOrRoot();
    if (path === '') return;
    if (path === 'this') { this.thisValue = value; return; }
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
    let object = start, isSlash = false;
    if (path[0] === '/') { path = path.slice(1); firstElement = false; object = vm.objectOf(root); isSlash = true; }
    while (path.length) {
      while (path[0] === ':') path = path.slice(1);
      const prefix = path.slice(0, 3);
      let val;
      if (prefix === '..' || prefix === '../' || prefix === '..:') {
        if (path[2] === '/') isSlash = true;
        path = path.slice(3);
        const d = object.native && object.native.dobj;
        if (d && d.parent && !d.parent.isStage) val = d.parent.obj;
        else return null;
      } else {
        let pos = 0;
        for (; pos < path.length; pos++) {
          const c = path[pos];
          if (c === ':') break;
          if (c === '.' && !isSlash) break;
          if (c === '/') { isSlash = true; break; }
        }
        const name = path.slice(0, pos);
        path = path.slice(pos + 1);
        const lower = F.lc(name);
        if (handleThis && name === 'this') val = this.thisValue;
        else if (firstElement && name === '_root') val = this.baseClip.avm1Root().obj;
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
