'use strict';
// Builtins that Fancy Pants (SWF8) uses beyond the Dad 'n Me set, ported from Ruffle cac5c99
// core/src/avm1/globals/*.rs. Only behaviour the game can observe is modelled; audio, rendering,
// networking and the mouse are inert.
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
  def(protos.string, 'indexOf', (vm, self, args) => {
    const s = vm.toStr(self);
    if (!args.length) return undefined;
    const pattern = vm.toStr(args[0]);
    const start = args[1] === undefined ? 0 : Math.max(vm.toI32(args[1]), 0);
    if (start > s.length) return -1;
    const i = s.indexOf(pattern, start);
    return i;
  }, DD);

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
    c.sprite = EMPTY_SPRITE; c.frames = EMPTY_SPRITE.frames; c.headerFrames = 1;
    c.tagPos = 0; c.currentFrame = 0; c.playing = true;
    c.removed = false; c.visible = true; c.transformedByScript = false; c.placedByScript = false; c.instantiatedByTimeline = false;
    return undefined;
  });
  // Loads fail in the reference runs (external requests are blocked); the clip simply stays empty.
  mcMethod('loadMovie', () => undefined);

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
  def(mouse, 'addListener', () => undefined, DD);
  const stage = new AvmObject(protos.object);
  g.defineValue('Stage', stage, F.DONT_ENUM);
}

module.exports = { install };
