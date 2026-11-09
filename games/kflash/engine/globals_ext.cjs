'use strict';
// Builtins beyond the Dad 'n Me set (Fancy Pants, Korean flash games), ported from Ruffle cac5c99
// core/src/avm1/globals/*.rs. Only behaviour the game can observe is modelled; audio, rendering,
// and networking are inert.
const F = require('./flash.cjs');
const V = require('./avm1_values.cjs');
const { AvmObject } = F;

function install(player, { def, klass, RO }) {
  const vm = player.vm, protos = player.protos, g = vm.globals;
  const DD = F.DONT_ENUM | F.DONT_DELETE;

  // ------------------------------------------------------------ Array (globals/array.rs)
  // Elements are own properties "0", "1", ...; script_object.rs get_data/set_element/length.
  const getData = (o, name) => { const p = o.props.get(F.lc(name)); return p ? p.value : undefined; };
  const length = o => vm.toI32(getData(o, 'length'));
  const getElement = (o, i) => getData(o, String(i));
  const setElement = (o, i, v) => vm.setProp(o, String(i), v);
  const deleteElement = (o, i) => vm.deleteProp(o, String(i));
  const isArray = o => o.native && o.native.kind === 'array';
  const setLength = (o, n) => vm.setArrayLength(o, n);
  const absIndex = (i, len) => (i < 0 ? Math.max(i + len, 0) : Math.min(i, len));
  const join = (o, sep) => {
    const len = length(o);
    if (len <= 0) return '';
    const parts = [];
    for (let i = 0; i < len; i++) parts.push(vm.toStr(getElement(o, i)));
    return parts.join(sep);
  };
  const ap = protos.array;
  def(ap, 'push', (vm, self, args) => {
    const old = length(self);
    args.forEach((a, i) => setElement(self, old + i, a));
    const n = old + args.length;
    setLength(self, n);
    return n;
  }, DD);
  def(ap, 'pop', (vm, self) => {
    const len = length(self);
    if (len === 0) return undefined;
    const last = getElement(self, len - 1);
    deleteElement(self, len - 1);
    if (isArray(self)) setLength(self, len - 1);
    return last;
  }, DD);
  def(ap, 'shift', (vm, self) => {
    const len = length(self);
    if (len === 0) return undefined;
    const first = getElement(self, 0);
    for (let i = 1; i < len; i++) { const e = getElement(self, i); deleteElement(self, i - 1); setElement(self, i - 1, e); }
    if (isArray(self)) setLength(self, len - 1);
    return first;
  }, DD);
  def(ap, 'unshift', (vm, self, args) => {
    const old = length(self), n = old + args.length;
    for (let i = 0; i < old; i++) {
      const from = old - i - 1, to = n - i - 1;
      const e = getElement(self, from); deleteElement(self, to); setElement(self, to, e);
    }
    args.forEach((a, i) => { deleteElement(self, i); setElement(self, i, a); });
    if (isArray(self)) setLength(self, n);
    return n;
  }, DD);
  def(ap, 'join', (vm, self, args) => join(self, args[0] === undefined ? ',' : vm.toStr(args[0])), DD);
  def(ap, 'toString', (vm, self) => join(self, ','), DD);
  def(ap, 'slice', (vm, self, args) => {
    const len = length(self);
    const start = absIndex(vm.toI32(args[0]), len);
    const end = args[1] === undefined ? len : absIndex(vm.toI32(args[1]), len);
    const items = [];
    for (let i = start; i < end; i++) items.push(getElement(self, i));
    return vm.makeArray(items);
  }, DD);
  def(ap, 'concat', (vm, self, args) => {
    const items = [];
    [self, ...args].forEach((v, index) => {
      if (v instanceof AvmObject && (isArray(v) || (index === 0 && !v.native))) {
        const len = length(v);
        for (let i = 0; i < len; i++) items.push(getElement(v, i));
      } else items.push(v);
    });
    return vm.makeArray(items);
  }, DD);
  def(ap, 'reverse', (vm, self) => {
    const len = length(self);
    for (let lo = 0; lo < Math.trunc(len / 2); lo++) {
      const hi = len - lo - 1;
      const a = getElement(self, lo), b = getElement(self, hi);
      deleteElement(self, lo); deleteElement(self, hi);
      setElement(self, lo, b); setElement(self, hi, a);
    }
    return self;
  }, DD);
  def(ap, 'splice', (vm, self, args) => {
    if (args[0] === undefined) return undefined;
    const len = length(self);
    const start = absIndex(vm.toI32(args[0]), len);
    let del;
    if (args.length > 1) {
      if (args[1] === undefined) return undefined;
      del = Math.min(vm.toI32(args[1]), len - start);
    } else del = len - start;
    if (del < 0) return undefined;
    const removed = [];
    for (let i = 0; i < del; i++) removed.push(getElement(self, start + i));
    const items = args.length > 2 ? args.slice(2) : [];
    const move = i => {
      if (self.props.has(F.lc(String(i)))) setElement(self, i - del + items.length, getElement(self, i));
      else deleteElement(self, i - del + items.length);
    };
    if (items.length > del) for (let i = len - 1; i >= start + del; i--) move(i);
    else for (let i = start + del; i < len; i++) move(i);
    items.forEach((it, i) => setElement(self, start + i, it));
    setLength(self, len - del + items.length);
    return vm.makeArray(removed);
  }, DD);

  // ------------------------------------------------------------ String (globals/string.rs)
  // JS strings are UTF-16 code units like Ruffle's WString (SWF strings are decoded per version, see
  // strings.cjs), so lengths and indices match.
  const swf5 = () => vm.version === 5;
  const wrapIndex = (i, len) => (i < 0 ? Math.max(len + i, 0) : Math.min(i, len));   // string_wrapping_index
  const clampIndex = (i, len) => (i < 0 ? 0 : Math.min(i, len));                     // string_index
  const ctorOf = name => g.getOwn(name).value.native;
  {
    const n = ctorOf('String');
    n.native = (vm, self, args) => (args.length ? (typeof args[0] === 'string' ? args[0] : vm.toStr(args[0])) : '');
    n.ctor = (vm, self, args) => {
      const value = args.length ? (typeof args[0] === 'string' ? args[0] : vm.toStr(args[0])) : '';
      self.native = { kind: 'boxed', value };
      self.defineValue('length', value.length, DD);   // lives on the object itself
      return self;
    };
  }
  def(protos.string, 'toUpperCase', (vm, self) => F.swfToUpper(vm.toStr(self)), DD);
  def(protos.string, 'toLowerCase', (vm, self) => F.swfToLower(vm.toStr(self)), DD);
  def(protos.string, 'charAt', (vm, self, args) => {
    const s = vm.toStr(self), i = vm.toI32(args[0]);
    return i >= 0 && i < s.length ? s[i] : '';
  }, DD);
  def(protos.string, 'charCodeAt', (vm, self, args) => {
    const s = vm.toStr(self), i = vm.toI32(args[0]);
    if (i < 0) return NaN;
    return i < s.length ? s.charCodeAt(i) : (swf5() ? 0 : NaN);
  }, DD);
  def(protos.string, 'concat', (vm, self, args) => {
    let s = vm.toStr(self);
    for (const a of args) s += vm.toStr(a);
    return s;
  }, DD);
  def(protos.string, 'indexOf', (vm, self, args) => {
    const s = vm.toStr(self);
    if (!args.length) return undefined;
    const pattern = vm.toStr(args[0]);
    const start = args[1] === undefined ? 0 : Math.max(vm.toI32(args[1]), 0);
    if (start > s.length) return -1;
    return s.indexOf(pattern, start);
  }, DD);
  def(protos.string, 'lastIndexOf', (vm, self, args) => {
    const s = vm.toStr(self);
    if (!args.length) return undefined;
    const pattern = vm.toStr(args[0]);
    let end;
    if (args[1] === undefined) end = s.length;
    else { const n = vm.toI32(args[1]); if (n < 0) return -1; end = n + pattern.length; }
    const hay = end <= s.length ? s.slice(0, end) : s;
    return hay.lastIndexOf(pattern);
  }, DD);
  def(protos.string, 'slice', (vm, self, args) => {
    if (!args.length) return undefined;
    const s = vm.toStr(self);
    const a = wrapIndex(vm.toI32(args[0]), s.length);
    const b = args[1] === undefined ? s.length : wrapIndex(vm.toI32(args[1]), s.length);
    return a < b ? s.slice(a, b) : '';
  }, DD);
  def(protos.string, 'substring', (vm, self, args) => {
    if (!args.length) return undefined;
    const s = vm.toStr(self);
    let a = clampIndex(vm.toI32(args[0]), s.length);
    let b = args[1] === undefined ? s.length : clampIndex(vm.toI32(args[1]), s.length);
    if (b < a) [a, b] = [b, a];
    return s.slice(a, b);
  }, DD);
  def(protos.string, 'substr', (vm, self, args) => {
    if (!args.length) return undefined;
    const s = vm.toStr(self);
    const a = wrapIndex(vm.toI32(args[0]), s.length);
    const len = args[1] === undefined ? s.length : vm.toI32(args[1]);
    const b = wrapIndex((a + len) | 0, s.length);
    return a < b ? s.slice(a, b) : '';
  }, DD);
  def(protos.string, 'split', (vm, self, args) => {
    const s = vm.toStr(self);
    const limit = args[1] === undefined ? Infinity : Math.max(vm.toI32(args[1]), 0);
    // SWF5: the default delimiter is a comma and "" behaves like undefined in later versions.
    let delim;
    if (args[0] === undefined) delim = swf5() ? ',' : null;
    else { delim = vm.toStr(args[0]); if (swf5() && delim === '') delim = null; }
    let parts;
    if (delim === null) parts = [s];
    else if (delim === '') parts = [...Array(s.length).keys()].map(i => s[i]);   // code units, no empty ends
    else parts = s.split(delim);
    return vm.makeArray(parts.slice(0, Math.min(limit, parts.length)));
  }, DD);
  def(g.getOwn('String').value, 'fromCharCode', (vm, self, args) => {
    let out = '';
    for (const a of args) {
      const c = vm.toI32(a) & 0xffff;   // coerce_to_u16 (wrapping)
      if (c === 0) break;
      out += String.fromCharCode(c);
    }
    return out;
  }, DD);

  // globals.rs update_after_event only asks for a render.
  def(g, 'updateAfterEvent', () => undefined, F.DONT_ENUM);

  // ------------------------------------------------------------ Number / Boolean called as functions
  // (globals/number.rs, boolean.rs): Number(x) converts, new Number(x) boxes; Boolean() is undefined.
  {
    const n = ctorOf('Number');
    n.native = (vm, self, args) => (args.length ? vm.toNumber(args[0]) : 0);
    n.ctor = (vm, self, args) => { self.native = { kind: 'boxed', value: args.length ? vm.toNumber(args[0]) : 0 }; return self; };
    const b = ctorOf('Boolean');
    b.native = (vm, self, args) => (args.length ? vm.toBool(args[0]) : undefined);
    b.ctor = (vm, self, args) => { self.native = { kind: 'boxed', value: args.length ? vm.toBool(args[0]) : false }; return self; };
  }

  // ------------------------------------------------------------ MovieClip (globals/movie_clip.rs)
  const { MovieClip } = require('./movieclip.cjs');
  const mc = protos.movieClip;
  const clipOf = self => (self.native && self.native.kind === 'clip' ? self.native.dobj : null);
  const mcMethod = (name, impl) => def(mc, name, (vm, self, args) => { const c = clipOf(self); return c ? impl(vm, c, args) : undefined; });
  const EMPTY_SPRITE = { type: 'sprite', id: 0, frameCount: 1, frames: [{ tags: [], label: null }], labels: {} };
  mcMethod('createEmptyMovieClip', (vm, c, args) => {
    if (args.length < 2) return undefined;
    const name = vm.toStr(args[0]);
    const depth = (vm.toI32(args[1]) + F.AVM_DEPTH_BIAS) | 0;
    const clip = new MovieClip(player, EMPTY_SPRITE);
    clip.placedByScript = true;
    clip.setName(name);
    c.replaceAtDepth(clip, depth);
    clip.postInstantiation(null, 'avm1', true);
    return clip.obj;
  });
  // container.rs highest_depth: the last key of the depth list, or 0.
  mcMethod('getNextHighestDepth', (vm, c) => {
    let highest = 0, any = false;
    for (const d of c.depthList.keys()) if (!any || d > highest) { highest = d; any = true; }
    return Math.max((highest - (F.AVM_DEPTH_BIAS - 1)) | 0, 0);
  });
  mcMethod('getSWFVersion', () => player.swf.version);
  // avm1_unload_movie on a non-root clip: unload now, then become an empty movie (flags reset).
  mcMethod('unloadMovie', (vm, c) => {
    c.avm1Unload();
    for (const child of c.renderList) child.parent = null;
    F.bumpPaths();
    c.renderList = []; c.depthList = new Map(); c.nameIndex = new Map(); c.hasPendingRemovals = false;
    require('./movieclip.cjs').markPickDirty(c);
    c.sprite = EMPTY_SPRITE; c.frames = EMPTY_SPRITE.frames; c.headerFrames = 1;
    c.tagPos = 0; c.currentFrame = 0; c.playing = true;
    c.removed = false; c.visible = true; c.transformedByScript = false; c.placedByScript = false; c.instantiatedByTimeline = false;
    return undefined;
  });
  // Loads fail in the reference runs (external requests are blocked); the clip simply stays empty.
  mcMethod('loadMovie', (vm, c, args) => { if (process.env.KFLASH_TRACE_MISSING) process.stderr.write(`[kflash] loadMovie ${vm.toStr(args[0])} into ${c.path()}
`); return undefined; });

  // ------------------------------------------------------------ SharedObject, Mouse, Stage
  // A fresh browser profile: getLocal returns an object with an empty `data` object.
  protos.sharedObject = new AvmObject(protos.object);
  def(protos.sharedObject, 'flush', () => true, DD);
  def(protos.sharedObject, 'clear', (vm, self) => { self.defineValue('data', new AvmObject(protos.object), F.DONT_DELETE); }, DD);
  const so = klass('SharedObject', protos.sharedObject);
  const locals = new Map();
  def(so, 'getLocal', (vm, self, args) => {
    const name = vm.toStr(args[0]);
    if (!locals.has(name)) {
      const o = new AvmObject(protos.sharedObject);
      o.defineValue('data', new AvmObject(protos.object), F.DONT_DELETE);
      locals.set(name, o);
    }
    return locals.get(name);
  }, DD);
  const mouse = new AvmObject(protos.object);
  g.defineValue('Mouse', mouse, F.DONT_ENUM);
  def(mouse, 'hide', () => 0, DD);
  def(mouse, 'show', () => 0, DD);
  const stage = new AvmObject(protos.object);
  g.defineValue('Stage', stage, F.DONT_ENUM);

  // ------------------------------------------------------------ AsBroadcaster (globals/as_broadcaster.rs)
  const asb = new AvmObject(protos.object);
  g.defineValue('AsBroadcaster', asb, F.DONT_ENUM);
  const nativeFn = impl => new AvmObject(protos.function, { kind: 'function', native: impl });
  const addListener = nativeFn((vm, self, args) => {
    const listener = args[0];
    const listeners = vm.getProp(self, '_listeners');
    if (listeners instanceof AvmObject) {
      const length = vm.toI32(vm.getProp(listeners, 'length'));
      let exists = false;
      for (let i = 0; i < length; i++) {
        if (vm.abstractEq(vm.getProp(listeners, String(i)), listener)) { vm.setProp(listeners, String(i), listener); exists = true; break; }
      }
      if (!exists) vm.callMethod(listeners, 'push', [listener], false);
    }
    if (self === mouse) player.mouseListenersUsed = true;
    return true;
  });
  const removeListener = nativeFn((vm, self, args) => {
    const listener = args[0];
    const listeners = vm.getProp(self, '_listeners');
    if (listeners instanceof AvmObject) {
      const length = vm.toI32(vm.getProp(listeners, 'length'));
      for (let i = 0; i < length; i++) {
        if (vm.abstractEq(vm.getProp(listeners, String(i)), listener)) { vm.callMethod(listeners, 'splice', [i, 1], false); return true; }
      }
    }
    return false;
  });
  const broadcastMessage = nativeFn((vm, self, args) => {
    if (!args.length) return undefined;   // try_get_string(0, UndefinedAs::Some)
    const name = vm.toStr(args[0]);
    vm.broadcast(self, name, args.slice(1));
    return true;
  });
  const initBroadcaster = o => {
    o.defineValue('broadcastMessage', broadcastMessage, DD);
    o.defineValue('addListener', addListener, DD);
    o.defineValue('removeListener', removeListener, DD);
    o.defineValue('_listeners', vm.makeArray([]), DD);
  };
  def(asb, 'initialize', (vm, self, args) => {
    const o = args[0];
    if (o instanceof AvmObject) initBroadcaster(o);
    return undefined;
  }, DD);
  asb.defineValue('addListener', addListener, DD);
  asb.defineValue('removeListener', removeListener, DD);
  asb.defineValue('broadcastMessage', broadcastMessage, DD);
  // globals.rs create_globals: Key, Mouse and Stage are broadcasters.
  const key = g.getOwn('Key').value;
  for (const o of [key, mouse, stage]) initBroadcaster(o);
  def(key, 'getCode', () => player.lastKeyCode, DD);
  def(key, 'getAscii', () => KEY_ASCII[player.lastKeyCode] || 0, DD);
  for (const [k, v] of Object.entries({ BACKSPACE: 8, CAPSLOCK: 20, CONTROL: 17, DELETEKEY: 46, DOWN: 40, END: 35, ENTER: 13,
    ESCAPE: 27, HOME: 36, INSERT: 45, LEFT: 37, PGDN: 34, PGUP: 33, RIGHT: 39, SHIFT: 16, SPACE: 32, TAB: 9, UP: 38 })) {
    key.defineValue(k, v, F.DONT_ENUM | F.DONT_DELETE | F.READ_ONLY);
  }

  // ------------------------------------------------------------ Object helpers (globals/object.rs, globals.rs)
  def(protos.object, 'addProperty', (vm, self, args) => {
    if (!args.length) return false;
    const name = vm.toStr(args[0]);
    const getter = args[1], setter = args[2];
    if (!(getter instanceof AvmObject) || name === '') return false;
    if (setter instanceof AvmObject) vm.addVirtual(self, name, getter, setter, 0);
    else if (setter === null) vm.addVirtual(self, name, getter, null, F.READ_ONLY);
    else return false;
    return true;
  }, DD);
  def(g.getOwn('Object').value, 'registerClass', (vm, self, args) => {
    if (args.length < 2) return false;
    const ctor = args[1];
    let c;
    if (ctor === null || ctor === undefined) c = null;
    else if (ctor instanceof AvmObject && ctor.native && ctor.native.kind === 'function') c = ctor;
    else return false;
    const name = vm.toStr(args[0]);
    if (c) player.classRegistry.set(F.lc(name), c); else player.classRegistry.delete(F.lc(name));
    return true;
  }, DD);
  def(g, 'ASSetPropFlags', (vm, self, args) => {
    if (!args.length) return undefined;
    const obj = vm.coerceToObject(args[0]);
    const u16 = v => { const n = vm.toNumber(v); return Number.isNaN(n) || n <= 0 ? 0 : n >= 65535 ? 65535 : Math.trunc(n); };
    const set = args.length > 2 ? u16(args[2]) : 0, clear = args.length > 3 ? u16(args[3]) : 0;
    const apply = prop => { prop.attrs = (prop.attrs & ~clear) | set; };
    if (args.length < 2) return undefined;
    if (args[1] === null) { for (const prop of obj.props.values()) apply(prop); return undefined; }
    const names = vm.toStr(args[1]);
    for (const n of names.split(',')) {   // set_attributes: case-insensitive lookup
      const l = F.lcAlways(n);
      for (const prop of obj.props.values()) if (F.lcAlways(prop.name) === l) { apply(prop); break; }
    }
    return undefined;
  }, F.DONT_ENUM);
  def(g, 'parseInt', (vm, self, args) => {   // globals.rs parse_int
    if (!args.length) return undefined;
    let radix = null;
    if (args.length > 1) { const r = vm.toI32(args[1]); if (r < 2 || r > 36) return NaN; radix = r; }
    let str = vm.toStr(args[0]);
    const sign = c => (c === '+' ? 1 : c === '-' ? -1 : null);
    const hasSign = sign(str[0]) !== null;
    const off = hasSign ? 1 : 0;
    const zero = str[off] === '0';
    const hex = zero && (str[off + 1] === 'x' || str[off + 1] === 'X');
    let ignoreSign = false;
    if (hex) {
      if (hasSign) { if (radix === null || radix <= 33) return NaN; ignoreSign = true; }
      else { radix = radix === null ? 16 : radix; str = str.slice(2); }
    } else if (zero && radix === null && /^[0-7]*$/.test(str.slice(1))) radix = 8;
    else if (radix === null) radix = 10;
    str = str.replace(/^[\t\n\r ]+/, '');
    let sg = 1;
    if (sign(str[0]) !== null) { sg = ignoreSign ? 1 : sign(str[0]); str = str.slice(1); }
    let result = 0, empty = true;
    for (const ch of str) {
      const d = parseInt(ch, 36);
      if (!(ch.charCodeAt(0) < 128) || Number.isNaN(d) || d >= radix) break;
      result = result * radix + d; empty = false;
    }
    return empty ? NaN : (sg < 0 ? -result : result);
  }, F.DONT_ENUM);
  installDate(player, def, klass);

  // ------------------------------------------------------------ setInterval / setTimeout (globals.rs create_timer)
  const createTimer = isTimeout => (vm, self, args) => {
    const a0 = args[0];
    let callback, interval;
    if (a0 instanceof AvmObject && a0.native && a0.native.kind === 'function') { callback = { func: a0, params: args.slice(2) }; interval = args[1]; }
    else if (a0 instanceof AvmObject) {   // Value::Object only: a movie clip reference is not one
      callback = { object: a0, method: vm.toStr(args[1]), params: args.slice(3) }; interval = args[2];
    } else return undefined;
    if (interval === undefined) return undefined;
    return player.addTimer(callback, vm.toI32(interval), isTimeout);
  };
  def(g, 'setInterval', createTimer(false), F.DONT_ENUM);
  def(g, 'setTimeout', createTimer(true), F.DONT_ENUM);
  def(g, 'clearInterval', (vm, self, args) => { player.removeTimer(vm.toI32(args[0])); return undefined; }, F.DONT_ENUM);
  def(g, 'clearTimeout', (vm, self, args) => { player.removeTimer(vm.toI32(args[0])); return undefined; }, F.DONT_ENUM);

  // ------------------------------------------------------------ Function.call / apply (globals/function.rs)
  const thisArg = v => (v === undefined || v === null ? g : (v instanceof AvmObject ? v : vm.coerceToObject(v)));
  def(protos.function, 'call', (vm, self, args) => vm.execCallable(self, thisArg(args[0]), args.slice(1), 1), DD);
  def(protos.function, 'apply', (vm, self, args) => {
    const argsObj = args[1];
    const length = argsObj instanceof AvmObject ? Math.max(vm.toI32(vm.getProp(argsObj, 'length')), 0) : 0;
    const list = [];
    for (let i = 0; i < length; i++) list.push(vm.getProp(vm.coerceToObject(argsObj), String(i)));
    return vm.execCallable(self, thisArg(args[0]), list, 1);
  }, DD);
}
// ------------------------------------------------------------ Date (globals/date.rs)
// Ruffle's `new Date()` reads JS `new Date()`: the capture page (games/kflash/capture_clock.js) either
// pins it at its seed clock or runs it on the page clock (Player dateMode); the page runs in the
// Asia/Seoul time zone (UTC+9, no daylight saving since 1988), so local time is UTC + 9 h here too.
const TZ_OFFSET_MS = 9 * 3600 * 1000;
function installDate(player, def, klass) {
  const vm = player.vm, protos = player.protos;
  const DD = F.DONT_ENUM | F.DONT_DELETE;
  protos.date = new AvmObject(protos.object);
  const msDay = 86400000;
  const day = t => Math.floor(t / msDay);
  const timeWithinDay = t => ((t % msDay) + msDay) % msDay;
  const daysInYear = y => (y % 4 !== 0 ? 365 : y % 100 !== 0 ? 366 : y % 400 !== 0 ? 365 : 366);
  const dayFromYear = y => 365 * (y - 1970) + Math.floor((y - 1969) / 4) - Math.floor((y - 1901) / 100) + Math.floor((y - 1601) / 400);
  const yearFromTime = t => { let y = Math.floor(t / (msDay * 365.2425)) + 1970; while (dayFromYear(y) * msDay > t) y--; while (dayFromYear(y + 1) * msDay <= t) y++; return y; };
  const inLeap = t => daysInYear(yearFromTime(t)) === 366 ? 1 : 0;
  const dayWithinYear = t => day(t) - dayFromYear(yearFromTime(t));
  const MONTH_START = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
  const monthFromTime = t => { const d = dayWithinYear(t), l = inLeap(t); for (let m = 0; m < 12; m++) if (d < MONTH_START[m + 1] + (m >= 1 ? l : 0)) return m; return 11; };
  const dateFromTime = t => { const m = monthFromTime(t); return dayWithinYear(t) - MONTH_START[m] - (m >= 2 ? inLeap(t) : 0) + 1; };
  const parts = t => ({
    fullYear: yearFromTime(t), month: monthFromTime(t), date: dateFromTime(t), day: ((day(t) + 4) % 7 + 7) % 7,
    hours: Math.floor(timeWithinDay(t) / 3600000), minutes: Math.floor(timeWithinDay(t) / 60000) % 60,
    seconds: Math.floor(timeWithinDay(t) / 1000) % 60, milliseconds: timeWithinDay(t) % 1000,
  });
  const timeOf = self => (self.native && self.native.kind === 'date' ? self.native.time : NaN);
  const getter = (name, field, local) => def(protos.date, name, (vm, self) => {
    const t = timeOf(self);
    if (!Number.isFinite(t)) return NaN;
    const v = parts(local ? t + TZ_OFFSET_MS : t)[field];
    return field === 'fullYear' && name.endsWith('Year') && !name.endsWith('FullYear') ? v - 1900 : v;
  }, DD);
  for (const [n, f] of [['FullYear', 'fullYear'], ['Year', 'fullYear'], ['Month', 'month'], ['Date', 'date'], ['Day', 'day'],
    ['Hours', 'hours'], ['Minutes', 'minutes'], ['Seconds', 'seconds'], ['Milliseconds', 'milliseconds']]) {
    getter('get' + n, f, true);
    getter('getUTC' + n, f, false);
  }
  def(protos.date, 'getTime', (vm, self) => timeOf(self), DD);
  def(protos.date, 'valueOf', (vm, self) => timeOf(self), DD);
  def(protos.date, 'getTimezoneOffset', (vm, self) => (Number.isFinite(timeOf(self)) ? -TZ_OFFSET_MS / 60000 : NaN), DD);
  def(protos.date, 'setTime', (vm, self, args) => {
    const t = args.length ? vm.toNumber(args[0]) : NaN;
    if (self.native && self.native.kind === 'date') self.native.time = t;
    return t;
  }, DD);
  for (const n of ['setFullYear', 'setMonth', 'setDate', 'setHours', 'setMinutes', 'setSeconds', 'setMilliseconds', 'setYear', 'toString',
    'setUTCFullYear', 'setUTCMonth', 'setUTCDate', 'setUTCHours', 'setUTCMinutes', 'setUTCSeconds', 'setUTCMilliseconds']) {
    def(protos.date, n, () => { throw new Error(`Date.${n} is not ported`); }, DD);
  }
  const makeDay = (year, month, date) => {
    const y = year + Math.floor(month / 12), mn = ((month % 12) + 12) % 12;
    return dayFromYear(y) + MONTH_START[mn] + (mn >= 2 && daysInYear(y) === 366 ? 1 : 0) + date - 1;
  };
  const ctor = klass('Date', protos.date, (vm, self, args) => {
    const nums = args.map(a => vm.toNumber(a));
    let t;
    if (!nums.length) { t = player.dateNowMs(); if (vm.version > 7) t = Math.round(t); }
    else if (nums.length === 1) t = nums[0];
    else {
      const [y, m, d = 1, h = 0, mi = 0, sec = 0, ms = 0] = nums;
      const year = Number.isFinite(y) && y >= 0 && y <= 99 ? 1900 + Math.trunc(y) : y;
      t = makeDay(Math.trunc(year), Math.trunc(m), Math.trunc(d)) * msDay + ((Math.trunc(h) * 60 + Math.trunc(mi)) * 60 + Math.trunc(sec)) * 1000 + Math.trunc(ms) - TZ_OFFSET_MS;
    }
    self.native = { kind: 'date', time: t };
    return self;
  });
  // `Date()` called as a function returns a string (not used by the ported games).
  ctor.native.native = () => { throw new Error('Date() as a function is not ported'); };
}

// Key.getAscii for the keys the engine sends (letters/digits as typed; space and enter).
const KEY_ASCII = { 13: 13, 32: 32, 8: 8, 9: 9, 27: 27 };
for (let c = 48; c <= 57; c++) KEY_ASCII[c] = c;
for (let c = 65; c <= 90; c++) KEY_ASCII[c] = c + 32;

module.exports = { install };
