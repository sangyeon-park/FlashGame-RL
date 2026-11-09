'use strict';
// Frame loop, action queue, AVM1 execution list and the builtins this game touches.
// Mirrors Ruffle cac5c99 player.rs (run_frame / run_actions), avm1/runtime.rs and avm1/globals.
const F = require('./flash.cjs');
const { MovieClip } = require('./movieclip.cjs');
const { VM, ExecutionTimeout } = require('./avm.cjs');
const libm = require('./libm.cjs');
const V = require('./avm1_values.cjs');
const { AvmObject } = F;

// Flash Player / Ruffle random(): avmplus MathUtils RandomFastNext + RandomPureHasher.
class AvmRng {
  constructor(seed) { this.u = seed >>> 0; this.calls = 0; }
  fastNext() {
    if (this.u & 1) this.u = ((this.u >>> 1) ^ 0x48000000) >>> 0;
    else this.u = this.u >>> 1;
    return this.u | 0;
  }
  hash(s) {
    s = (((s << 13) ^ s) - (s >> 21)) | 0;
    let r = Math.imul(s, s);
    r = Math.imul(r, 15731);
    r = (r + 789221) | 0;
    r = Math.imul(r, s);
    r = (r + 1376312589) | 0;
    r &= 0x7fffffff;
    r = (r + s) | 0;
    r = (((r << 13) ^ r) - (r >> 21)) | 0;
    return r;
  }
  next() {
    if (this.u === 0) throw new Error('AvmRng seed must be nonzero');
    this.calls++;
    if (this.onCall) this.onCall(this.calls);
    let a = this.fastNext();
    a = this.hash(Math.imul(a, 71));
    return a & 0x7fffffff;
  }
}

class Player {
  constructor(swf, { seed = 1, swfBytes = 0 } = {}) {
    this.swf = swf;
    F.setCaseSensitive(swf.version >= 7);
    this.exports = new Map(Object.entries(swf.exports).map(([k, v]) => [k.toLowerCase(), v]));
    this.queues = [[], [], []];
    this.queueHeads = [0, 0, 0];
    this.execHead = null;
    this.instanceCounter = 0;
    this.quality = 'HIGH';
    this.keys = new Set();
    this.traces = [];
    this.onTrace = null;
    this.rng = new AvmRng(seed);
    this.swfBytes = swfBytes;
    this.frameCount = 0;
    this.vm = new VM(this);
    this.levels = new Map();
    this.stage = { isStage: true, matrix: F.IDENTITY(), parent: null };
    installGlobals(this);
    const root = new MovieClip(this, swf.root);
    root.isLevel = true;
    root.levelId = 0;
    root.parent = this.stage;
    F.bumpPaths();
    root.setName('');
    root.depth = 0;
    this.root = root;
    this.levels.set(0, root);
    root.postInstantiated = true;
    this.addToExecList(root);
    root.obj = new AvmObject(this.protos.movieClip, { kind: 'clip', dobj: root });
  }
  getLevel(id) { return this.levels.get(id) || null; }
  // getTimer() is wall-clock time in Flash/Ruffle; headless runs use a virtual clock that advances
  // 34 ms per frame so the game's 33 ms busy-wait frame limiter never spins.
  getTimer() { return (this.frameCount * 34) >>> 0; }
  trace(s) { this.traces.push(s); if (this.onTrace) this.onTrace(s); }
  setDefaultInstanceName(d) {
    if (d.name === null) { d.setName('instance' + this.instanceCounter); this.instanceCounter = (this.instanceCounter + 1) | 0; }
  }
  addToExecList(clip) {
    if (!clip.inExecList) { clip.nextExec = this.execHead; this.execHead = clip; clip.inExecList = true; }
  }
  instantiateById(id) {
    const c = this.swf.characters[id];
    if (!c) return null;
    switch (c.type) {
      case 'sprite': return new MovieClip(this, c);
      case 'shape': case 'morph': case 'text': case 'bitmap': return new F.Graphic(this, c);
      case 'edittext': return new F.EditText(this, c);
      case 'button': return new F.Button(this, c);
      default: return null;
    }
  }
  queueAction(clip, action, priority) { this.queues[priority].push({ clip, action }); }
  removeDisplayObject(d) {
    if (d.depth >= F.AVM_DEPTH_BIAS && d.depth < F.AVM_MAX_REMOVE_DEPTH && !d.removed) {
      if (d.parent && d.parent.isClip && d.parent.isClip()) d.parent.removeChild(d);
    }
  }

  // ---------------------------------------------------------------- one Flash frame
  runFrame() {
    if (this.halted) { this.frameCount++; return; }
    this.vm.actions = 0;
    try { this.runFrameScripts(); } catch (e) {
      if (!(e instanceof ExecutionTimeout)) throw e;
      this.halted = true;   // like Ruffle's Avm1::halt(): no script runs again
      this.vm.clear();
    }
    this.frameCount++;
  }
  runFrameScripts() {
    this.removePending();
    let prev = null;
    for (let clip = this.execHead; clip;) {
      const next = clip.nextExec;
      if (clip.removed) {
        if (prev) prev.nextExec = next; else this.execHead = next;
        clip.nextExec = null;
        clip.inExecList = false;
      } else {
        clip.runFrameAvm1();
        prev = clip;
      }
      clip = next;
    }
    this.vm.clear();
    this.runActions();
  }
  removePending() {
    const out = [];
    const find = obj => {
      if (!obj.renderList) return;
      for (const child of obj.renderList) {
        if (child.pendingRemoval) out.push(child);
        else find(child);
      }
    };
    for (const level of this.levels.values()) find(level);
    for (const child of out) {
      const p = child.parent;
      if (p && p.isClip && p.isClip()) { p.removeChildDirectly(child); p.updatePendingRemovals(); }
    }
  }
  runActions() {
    const vm = this.vm;
    for (;;) {
      let item = null;
      for (let i = 0; i < 3; i++) {
        const q = this.queues[i];
        if (this.queueHeads[i] < q.length) { item = q[this.queueHeads[i]]; q[this.queueHeads[i]++] = undefined; break; }
      }
      if (!item) {
        for (let i = 0; i < 3; i++) { this.queues[i].length = 0; this.queueHeads[i] = 0; }
        break;
      }
      const { clip, action } = item;
      if (!action.isUnload && (clip.removed || clip.pendingRemoval)) continue;
      switch (action.type) {
        case 'normal': case 'init': vm.runAction(clip, action.code); break;
        case 'construct': for (const code of action.events) vm.runAction(clip, code); break;
        case 'method': vm.runMethod(clip, action.object, action.name, []); break;
      }
    }
  }
}

// ---------------------------------------------------------------- builtins
function fnObject(vm, native, ctor) {
  const o = new AvmObject(vm.protos.function, { kind: 'function', native, ctor });
  const proto = new AvmObject(vm.protos.object);
  proto.defineValue('constructor', o, F.DONT_ENUM);
  o.defineValue('prototype', proto, F.DONT_ENUM);
  return o;
}
function method(obj, name, impl) { obj.defineValue(name, { __pending: impl }, F.DONT_ENUM | F.DONT_DELETE); }

function installGlobals(player) {
  const vm = player.vm;
  const protos = vm.protos = player.protos = {};
  protos.object = new AvmObject(null);
  protos.function = new AvmObject(protos.object);
  const nativeFn = impl => new AvmObject(protos.function, { kind: 'function', native: impl });
  const def = (obj, name, impl, attrs = F.DONT_ENUM | F.DONT_DELETE) => obj.defineValue(name, nativeFn(impl), attrs);
  const RO = F.DONT_ENUM | F.DONT_DELETE | F.READ_ONLY;
  vm.makeFunction = fn => {
    const o = new AvmObject(protos.function, { kind: 'function', fn });
    const proto = new AvmObject(protos.object);
    proto.defineValue('constructor', o, F.DONT_ENUM);
    o.defineValue('prototype', proto, F.DONT_ENUM);
    return o;
  };
  def(protos.object, 'valueOf', (vm, self) => self);
  def(protos.object, 'toString', () => '[object Object]');
  def(protos.object, 'hasOwnProperty', (vm, self, args) => vm.hasOwnProperty(self, vm.toStr(args[0])));
  def(protos.function, 'call', (vm, self, args) => vm.call(self, args[0], args.slice(1)));

  const g = vm.globals = new AvmObject(protos.object);
  const klass = (name, proto, ctor) => {
    const c = new AvmObject(protos.function, { kind: 'function', native: ctor || ((vm, self) => undefined), ctor });
    c.defineValue('prototype', proto, F.DONT_ENUM | F.DONT_DELETE);
    proto.defineValue('constructor', c, F.DONT_ENUM | F.DONT_DELETE);
    g.defineValue(name, c, F.DONT_ENUM);
    return c;
  };
  klass('Object', protos.object, (vm, self, args) => {
    const v = args[0];
    if (v instanceof AvmObject) return v;
    return self;
  });
  klass('Function', protos.function);
  protos.array = new AvmObject(protos.object);
  klass('Array', protos.array, (vm, self, args) => {
    const a = vm.makeArray(args.length === 1 && typeof args[0] === 'number' ? [] : args);
    return a;
  });
  protos.number = new AvmObject(protos.object);
  def(protos.number, 'valueOf', (vm, self) => (self.native && self.native.kind === 'boxed' ? self.native.value : NaN));
  def(protos.number, 'toString', (vm, self) => vm.toStr(self.native && self.native.kind === 'boxed' ? self.native.value : NaN));
  klass('Number', protos.number);
  protos.string = new AvmObject(protos.object);
  def(protos.string, 'valueOf', (vm, self) => (self.native && self.native.kind === 'boxed' ? self.native.value : ''));
  def(protos.string, 'toString', (vm, self) => (self.native && self.native.kind === 'boxed' ? self.native.value : ''));
  def(protos.string, 'charCodeAt', (vm, self, args) => {
    const str = vm.toStr(self), i = vm.toI32(args[0]);
    return i >= 0 && i < str.length ? str.charCodeAt(i) : NaN;
  });
  klass('String', protos.string);
  protos.boolean = new AvmObject(protos.object);
  def(protos.boolean, 'valueOf', (vm, self) => (self.native && self.native.kind === 'boxed' ? self.native.value : false));
  klass('Boolean', protos.boolean);

  // MovieClip
  protos.movieClip = new AvmObject(protos.object);
  const mc = protos.movieClip;
  const clipOf = self => (self.native && self.native.kind === 'clip' ? self.native.dobj : null);
  const mcMethod = (name, impl) => def(mc, name, (vm, self, args) => { const c = clipOf(self); return c ? impl(vm, c, args) : undefined; });
  mcMethod('gotoAndStop', (vm, c, args) => vm.gotoFrameValue(c, args[0], true, 0));
  mcMethod('gotoAndPlay', (vm, c, args) => vm.gotoFrameValue(c, args[0], false, 0));
  mcMethod('play', (vm, c) => { c.play(); });
  mcMethod('stop', (vm, c) => { c.stop(); });
  mcMethod('nextFrame', (vm, c) => { c.nextFrame(); });
  mcMethod('prevFrame', (vm, c) => { c.prevFrame(); });
  mcMethod('getBytesLoaded', () => player.swfBytes);
  mcMethod('getBytesTotal', () => player.swfBytes);
  mcMethod('getDepth', (vm, c) => c.depth - F.AVM_DEPTH_BIAS);
  def(mc, 'removeMovieClip', (vm, self) => { if (self.native && self.native.dobj) player.removeDisplayObject(self.native.dobj); });
  mcMethod('attachMovie', (vm, c, args) => {
    if (args.length < 3) return undefined;
    const exportName = vm.toStr(args[0]), instanceName = vm.toStr(args[1]);
    const depth = (vm.toI32(args[2]) + F.AVM_DEPTH_BIAS) | 0;
    if (depth < 0 || depth > F.AVM_MAX_DEPTH) return undefined;
    const id = player.exports.get(exportName.toLowerCase());
    const clip = id === undefined ? null : player.instantiateById(id);
    if (!clip) return undefined;
    clip.placedByScript = true;
    clip.setName(instanceName);
    c.replaceAtDepth(clip, depth);
    const init = args[3] instanceof AvmObject ? args[3] : null;
    clip.postInstantiation(init, 'avm1', true);
    return clip.obj;
  });
  mcMethod('swapDepths', (vm, c, args) => {
    const arg = args[0];
    if (c.removed) return undefined;
    const parent = c.parent && c.parent.isClip && c.parent.isClip() && !c.isLevel ? c.parent : null;
    if (!parent) return undefined;
    let depth = null;
    if (typeof arg === 'number') depth = (V.toInt32(arg) + F.AVM_DEPTH_BIAS) | 0;
    else {
      const act = vm.current;
      const target = act.resolveTargetDisplayObject(c, arg, false);
      if (target && target.parent === parent && !target.removed) depth = target.depth;
    }
    if (depth !== null) {
      if (depth < 0 || depth > F.AVM_MAX_DEPTH) return undefined;
      if (depth !== c.depth) { parent.swapAtDepth(c, depth); c.transformedByScript = true; }
    }
    return undefined;
  });
  const pointMethod = toGlobal => (vm, c, args) => {
    const point = args[0];
    if (!(point instanceof AvmObject)) return undefined;
    const xs = vm.getLocalStored(point, 'x'), ys = vm.getLocalStored(point, 'y');
    const x = xs ? xs[1] : undefined, y = ys ? ys[1] : undefined;
    if (typeof x !== 'number' || typeof y !== 'number') return undefined;
    const px = F.twipsFromPixels(x), py = F.twipsFromPixels(y);
    let out;
    if (toGlobal) out = F.matPoint(c.localToGlobalMatrix(), px, py);
    else {
      const inv = F.matInverse(c.localToGlobalMatrix());
      out = inv ? F.matPoint(inv, px, py) : [px, py];
    }
    vm.setProp(point, 'x', out[0] / 20);
    vm.setProp(point, 'y', out[1] / 20);
    return undefined;
  };
  mcMethod('hitTest', (vm, c, args) => {
    if (args.length > 1) {
      const x = vm.toNumber(args[0]), y = vm.toNumber(args[1]);
      const shape = args.length > 2 ? vm.toBool(args[2]) : false;
      if (Number.isFinite(x) && Number.isFinite(y)) {
        // Point is in root coordinates: transform from _root to world space.
        const [px, py] = F.matPoint(c.avm1Root().localToGlobalMatrix(), V.asI32(x * 20), V.asI32(y * 20));
        return shape ? c.hitTestShape(px, py, F.HIT_SKIP_MASK) : c.hitTestBounds(px, py);
      }
    } else if (args.length === 1) {
      const other = vm.current.resolveTargetDisplayObject(c, args[0], false);
      if (other) {
        const a = c.worldBounds(), b = other.worldBounds();
        return F.rectValid(a) && a.xMin <= b.xMax && a.xMax >= b.xMin && a.yMin <= b.yMax && a.yMax >= b.yMin;
      }
    }
    return false;
  });
  mcMethod('localToGlobal', pointMethod(true));
  mcMethod('globalToLocal', pointMethod(false));
  klass('MovieClip', mc);

  // Math
  const math = new AvmObject(protos.object);
  g.defineValue('Math', math, F.DONT_ENUM);
  math.defineValue('PI', Math.PI, F.DONT_ENUM | F.DONT_DELETE | F.READ_ONLY);
  const mathFn = (name, arity2, f) => def(math, name, (vm, self, args) => {
    const x = vm.toNumber(args[0]), y = vm.toNumber(args[1]);
    // SWF7+ does not check method arity (globals/math.rs).
    return f(x, y);
  }, RO);
  mathFn('abs', false, x => Math.abs(x));
  mathFn('sin', false, x => libm.sin(x));
  mathFn('cos', false, x => libm.cos(x));
  mathFn('atan2', true, (x, y) => libm.atan2(x, y));
  mathFn('floor', false, x => Math.floor(x));
  mathFn('ceil', false, x => Math.ceil(x));
  mathFn('round', false, x => Math.floor(x + 0.5));
  mathFn('sqrt', false, x => Math.sqrt(x));
  def(math, 'min', (vm, self, args) => {
    const x = vm.toNumber(args[0]), y = vm.toNumber(args[1]);
    return Number.isNaN(x) || Number.isNaN(y) ? NaN : Math.min(x, y);
  }, RO);
  def(math, 'max', (vm, self, args) => {
    const x = vm.toNumber(args[0]), y = vm.toNumber(args[1]);
    return Number.isNaN(x) || Number.isNaN(y) ? NaN : Math.max(x, y);
  }, RO);
  def(math, 'random', () => player.rng.next() / 2147483648, RO);

  // Key
  const key = new AvmObject(protos.object);
  g.defineValue('Key', key, F.DONT_ENUM);
  def(key, 'isDown', (vm, self, args) => player.keys.has(V.toInt32(vm.toNumber(args[0])) >>> 0), RO);

  // Sound and Color only affect audio and rendering; record calls for the recorder.
  protos.sound = new AvmObject(protos.object);
  for (const name of ['attachSound', 'start', 'stop', 'setVolume', 'setPan', 'setTransform']) def(protos.sound, name, () => undefined, RO);
  def(protos.sound, 'getVolume', () => 100);
  klass('Sound', protos.sound, (vm, self, args) => { self.native = { kind: 'sound', target: args[0] }; return undefined; });
  protos.color = new AvmObject(protos.object);
  for (const name of ['setTransform', 'setRGB']) def(protos.color, name, () => undefined);
  klass('Color', protos.color, (vm, self, args) => { self.native = { kind: 'color', target: args[0] }; return undefined; });

  vm.globalScope = { parent: null, cls: 'global', values: g };
  require('./globals_ext.cjs').install(player, { def, klass, RO });

  vm.gotoFrameValue = (clip, value, stop, sceneOffset) => {
    let call = null;
    if (typeof value === 'number' && Math.trunc(value) === value) call = [clip, V.toInt32(value)];
    else {
      const s = vm.toStr(value);
      const r = resolveVariablePath(vm, clip, s);
      if (r && r[0] && r[0].native && r[0].native.kind === 'clip') {
        const target = r[0].native.dobj;
        const n = parseFrameNumber(r[1]);
        if (n !== null) call = [target, n];
        else { const f = target.frameLabelToNumber(r[1]); if (f !== undefined) call = [target, f]; }
      }
    }
    if (call) {
      let frame = (call[1] - 1) | 0;
      frame = (frame + sceneOffset) | 0;
      frame = frame >= 2147483647 ? 2147483647 : frame + 1;
      if (frame > 0) call[0].gotoFrame(Math.min(frame, 65535), stop);
    }
    return undefined;
  };
}

// Ruffle Activation::resolve_variable_path: "path:var" or "path.var"; plain names stay on `start`.
function resolveVariablePath(vm, start, path) {
  const sep = Math.max(path.lastIndexOf(':'), path.lastIndexOf('.'));
  if (sep < 0) return [start.obj, path];
  const act = vm.current;
  const obj = act.resolveTargetPath(start.avm1Root(), start.obj, path.slice(0, sep), true, true);
  return obj ? [obj, path.slice(sep + 1)] : null;
}
function parseFrameNumber(s) {
  // Rust str::parse::<f64> then f64_to_wrapping_i32
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s) && !/^[+-]?(inf|infinity|nan)$/i.test(s)) return null;
  return V.toInt32(Number(s));
}

module.exports = { Player, AvmRng };
