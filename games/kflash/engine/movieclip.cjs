'use strict';
// AVM1 MovieClip: container (depth/render lists) and timeline, mirroring Ruffle cac5c99
// display_object/container.rs and display_object/movie_clip.rs.
const F = require('./flash.cjs');

const EV = { LOAD: 1 << 0, ENTER_FRAME: 1 << 1, UNLOAD: 1 << 2, INITIALIZE: 1 << 9, CONSTRUCT: 1 << 18 };
// swf::ClipEventFlag bit of each mouse clip event (events.rs ClipEvent::flag).
const MOUSE_EVENT_FLAG = {
  mouseMove: 1 << 3, mouseDown: 1 << 4, mouseUp: 1 << 5, keyDown: 1 << 6, keyUp: 1 << 7, press: 1 << 10, release: 1 << 11, releaseOutside: 1 << 12,
  rollOver: 1 << 13, rollOut: 1 << 14, dragOver: 1 << 15, dragOut: 1 << 16,
};
const BUTTON_EVENT_FLAGS = (1 << 16) | (1 << 15) | (1 << 17) | (1 << 10) | (1 << 14) | (1 << 13) | (1 << 11) | (1 << 12);
const BUTTON_EVENT_METHODS = ['onDragOver', 'onDragOut', 'onPress', 'onRelease', 'onReleaseOutside', 'onRollOut', 'onRollOver'];
function isButtonEvent(ev) { return !!(MOUSE_EVENT_FLAG[ev] & BUTTON_EVENT_FLAGS); }

class MovieClip extends F.DisplayObject {
  constructor(player, sprite) {
    super(player, sprite);
    this.sprite = sprite;
    this.frames = sprite.frames;
    this.headerFrames = sprite.frameCount;
    this.currentFrame = 0;
    this.tagPos = 0; // index of the next frame whose tags have not been read
    this.playing = true;
    this.initialized = false;
    this.postInstantiated = false;
    this.loopQueued = false;
    this.clipActions = [];
    this.nextExec = null;
    this.inExecList = false;
    this.depthList = new Map();
    this.nameIndex = new Map(); // lower-case name -> children in the render list
    this.renderList = [];
    this.hasPendingRemovals = false;
    this.isLevel = false;
    this.pickDirty = true;
    this.mouseDirty = true;
  }
  isClip() { return true; }
  framesLoaded() { return this.frames.length; }

  // ------------------------------------------------------------- container
  childByDepth(depth) { return this.depthList.get(depth); }
  indexAdd(child) {
    if (child.lname === null) return;
    const a = this.nameIndex.get(child.lname);
    if (a) a.push(child); else this.nameIndex.set(child.lname, [child]);
  }
  indexRemove(child) {
    if (child.lname === null) return;
    const a = this.nameIndex.get(child.lname);
    if (!a) return;
    const i = a.indexOf(child);
    if (i >= 0) a.splice(i, 1);
    if (!a.length) this.nameIndex.delete(child.lname);
  }
  childByName(name) {
    const lower = F.lc(name);
    if (!this.hasPendingRemovals) {
      const a = this.nameIndex.get(lower);
      if (!a) return undefined;
      if (a.length === 1) return a[0];
      let best, bi = Infinity;
      for (const c of a) { const i = this.renderList.indexOf(c); if (i >= 0 && i < bi) { bi = i; best = c; } }
      return best;
    }
    if (this.hasPendingRemovals) {
      let best = null;
      for (const [depth, child] of this.depthList) {
        if (child.name !== null && F.lc(child.name) === lower && (best === null || depth < best[0])) best = [depth, child];
      }
      return best ? best[1] : undefined;
    }
    for (const child of this.renderList) if (child.name !== null && F.lc(child.name) === lower) return child;
    return undefined;
  }
  depthAbove(depth) {
    let best;
    for (const d of this.depthList.keys()) if (d > depth && (best === undefined || d < best)) best = d;
    return best === undefined ? undefined : this.depthList.get(best);
  }
  depthBelow(depth) {
    let best;
    for (const d of this.depthList.keys()) if (d < depth && (best === undefined || d > best)) best = d;
    return best === undefined ? undefined : this.depthList.get(best);
  }
  rawReplaceAtDepth(child, depth) {
    markPickDirty(this);
    const prev = this.depthList.get(depth);
    this.depthList.set(depth, child);
    if (prev) {
      const pos = this.renderList.indexOf(prev);
      if (pos >= 0) { this.renderList[pos] = child; this.indexRemove(prev); this.indexAdd(child); return prev; }
      this.renderList.push(child);
      this.indexAdd(child);
      return undefined;
    }
    const above = this.depthAbove(depth);
    if (above) {
      const pos = this.renderList.indexOf(above);
      if (pos >= 0) this.renderList.splice(pos, 0, child); else this.renderList.push(child);
    } else this.renderList.push(child);
    this.indexAdd(child);
    return undefined;
  }
  replaceAtDepth(child, depth) {
    const removed = this.rawReplaceAtDepth(child, depth);
    child.parent = this;
    F.bumpPaths();
    child.placeFrame = 0;
    child.depth = depth;
    if (removed) removed.avm1Unload();
    return removed;
  }
  removeChildFromDepthList(child) {
    if (this.depthList.get(child.depth) === child) { this.depthList.delete(child.depth); return true; }
    return false;
  }
  removeChild(child) {
    if (shouldDelayRemoval(child)) {
      this.removeChildFromDepthList(child);
      queueRemoval(child);
      this.hasPendingRemovals = true;
      this.depthList.set(child.depth, child);
      return;
    }
    this.removeChildDirectly(child);
  }
  removeChildDirectly(child) {
    markPickDirty(this);
    this.removeChildFromDepthList(child);
    const pos = this.renderList.indexOf(child);
    if (pos >= 0) {
      this.renderList.splice(pos, 1);
      this.indexRemove(child);
      child.avm1Unload();
    }
  }
  swapAtDepth(child, depth) {
    markPickDirty(this);
    const prevDepth = child.depth;
    child.depth = depth;
    child.parent = this;
    F.bumpPaths();
    const prev = this.depthList.get(depth);
    this.depthList.set(depth, child);
    if (prev) {
      child.clipDepth = 0;
      prev.depth = prevDepth;
      prev.clipDepth = 0;
      prev.transformedByScript = true;
      this.depthList.set(prevDepth, prev);
      const a = this.renderList.indexOf(prev), b = this.renderList.indexOf(child);
      if (a >= 0 && b >= 0) { this.renderList[a] = child; this.renderList[b] = prev; }
    } else {
      this.depthList.delete(prevDepth);
      const old = this.renderList.indexOf(child);
      if (old >= 0) this.renderList.splice(old, 1);
      const below = this.depthBelow(depth);
      if (below) {
        const pos = this.renderList.indexOf(below);
        this.renderList.splice(pos >= 0 ? pos + 1 : 0, 0, child);
      } else this.renderList.splice(0, 0, child);
    }
  }
  updatePendingRemovals() {
    this.hasPendingRemovals = [...this.depthList.values()].some(c => c.pendingRemoval);
  }

  // ------------------------------------------------------------- hit testing (movie_clip.rs hit_test_shape)
  hitTestShape(px, py, options) {
    if ((options & F.HIT_SKIP_INVISIBLE) && this.visible === false) return false;
    if (!F.rectContains(this.worldBounds(), px, py)) return false;
    if (!this.globalInvertible()) return false;
    if (!(options & F.HIT_SKIP_CHILDREN)) {
      let clipDepth = 0;
      for (const child of this.renderList) {
        if (child.clipDepth > 0) {
          clipDepth = child.hitTestShape(px, py, F.HIT_SKIP_MASK | F.HIT_SKIP_INVISIBLE) ? 0 : child.clipDepth;
        } else if (child.depth >= clipDepth && child.hitTestShape(px, py, options)) return true;
      }
    }
    return false;
  }

  // ------------------------------------------------------------- lifecycle
  postInstantiation(initObject, instantiatedBy, runFrame) {
    if (this.postInstantiated) return;
    this.postInstantiated = true;
    this.player.setDefaultInstanceName(this);
    this.player.addToExecList(this);
    this.constructAsAvm1Object(initObject, runFrame, instantiatedBy);
  }
  // movie_clip.rs construct_as_avm1_object: a symbol registered with Object.registerClass gets that
  // class's prototype; its constructor runs at once for script-created clips, else in the
  // construct action (after the prototype is set again and the construct events run).
  constructAsAvm1Object(initObject, runFrame, instantiatedBy) {
    const p = this.player;
    if (!this.obj) {
      const ctor = p.registeredConstructor(this.sprite);
      let proto = p.protos.movieClip;
      if (ctor) { const pr = p.vm.getProp(ctor, 'prototype'); proto = pr instanceof F.AvmObject ? pr : null; }
      this.obj = new F.AvmObject(proto, { kind: 'clip', dobj: this });
      if (runFrame) this.runFrameAvm1();
      if (initObject) {
        const keys = [...initObject.props.values()].filter(q => !(q.attrs & F.DONT_ENUM)).map(q => q.name).reverse();
        for (const k of keys) p.vm.setProp(this.obj, k, p.vm.getProp(initObject, k));
      }
      if (ctor && instantiatedBy === 'avm1') { p.vm.constructOnExisting(ctor, this.obj, []); return; }
      const events = [];
      for (const h of this.clipActions) {
        if (h.events & EV.INITIALIZE) p.queueAction(this, { type: 'init', code: h.actions }, 0);
        if (h.events & EV.CONSTRUCT) events.push(h.actions);
      }
      p.queueAction(this, { type: 'construct', events, ctor }, 1);
    } else if (runFrame) this.runFrameAvm1();
  }
  eventDispatch(flag, methodName) {
    const p = this.player;
    if (!this.obj) return;
    for (const h of this.clipActions) {
      if (h.events & flag) p.queueAction(this, { type: 'normal', code: h.actions, isUnload: flag === EV.UNLOAD }, 2);
    }
    if (methodName && p.vm.shouldFireEventHandlers(this)) {
      p.queueAction(this, { type: 'method', object: this.obj, name: methodName, isUnload: flag === EV.UNLOAD }, 2);
    }
  }
  runFrameAvm1() {
    if (!this.initialized) {
      this.eventDispatch(EV.LOAD, 'onLoad');
      this.initialized = true;
    } else {
      this.eventDispatch(EV.ENTER_FRAME, 'onEnterFrame');
    }
    if (this.playing) this.runFrameInternal(true, true);
  }
  stop() { this.playing = false; }
  play() { this.playing = true; }
  determineNextFrame() {
    if (this.currentFrame < this.framesLoaded()) return 'next';
    if (this.framesLoaded() <= 1) return 'same';
    return 'first';
  }
  runFrameInternal(runDisplayActions) {
    const next = this.determineNextFrame();
    if (next === 'next') this.currentFrame++;
    else if (next === 'first') return this.runGoto(1, true);
    else this.stop();
    const frame = this.frames[this.tagPos];
    if (frame) {
      for (const tag of frame.tags) {
        if (tag.tag === 'action') {
          if (tag.actions.length) this.player.queueAction(this, { type: 'normal', code: tag.actions }, 2);
        } else if (runDisplayActions && tag.tag === 'place') this.placeObject(tag);
        else if (runDisplayActions && tag.tag === 'remove') this.removeObjectTag(tag.depth);
      }
      this.tagPos++;
    }
  }
  placeObject(p) {
    if (!p.move && p.id !== undefined) this.instantiateChild(p.id, p.depth, p);
    else if (p.move && p.id !== undefined) {
      const child = this.childByDepth(p.depth);
      if (child) { child.replaceWith(p.id); child.applyPlaceObject(p); child.placeFrame = this.currentFrame; }
    } else if (p.move) {
      const child = this.childByDepth(p.depth);
      if (child) child.applyPlaceObject(p);
    }
  }
  removeObjectTag(depth) {
    const child = this.childByDepth(depth);
    if (child) this.removeChild(child);
  }
  instantiateChild(id, depth, place) {
    if (this.depthList.has(depth)) return null;
    const child = this.player.instantiateById(id, this.sprite.lib || this.player.swf);
    if (!child) return null;
    this.replaceAtDepth(child, depth);
    child.instantiatedByTimeline = true;
    child.depth = depth;
    child.parent = this;
    F.bumpPaths();
    child.placeFrame = this.currentFrame;
    child.applyPlaceObject(place);
    if (place.name !== undefined) { child.setName(place.name); child.hasExplicitName = true; }
    if (place.clipDepth !== undefined) child.clipDepth = place.clipDepth;
    if (place.clipActions && child.isClip()) child.clipActions = place.clipActions;
    child.postInstantiation(null, 'movie', false);
    if (child.isClip()) child.runFrameAvm1();
    return child;
  }
  gotoFrame(frame, stop) {
    if (stop) this.stop(); else this.play();
    frame = Math.max(frame, 1);
    if (frame !== this.currentFrame) this.runGoto(frame, false);
  }
  nextFrame() { if (this.currentFrame < this.headerFrames) this.gotoFrame(this.currentFrame + 1, true); }
  prevFrame() { if (this.currentFrame > 1) this.gotoFrame(this.currentFrame - 1, true); }
  frameLabelToNumber(label) { return this.sprite.labels[F.lcAlways(label)]; }

  runGoto(frame, isImplicit) {
    const frameBeforeRewind = this.currentFrame;
    const commands = [];
    let isRewind = false;
    if (frame <= this.currentFrame) { this.tagPos = 0; this.currentFrame = 0; isRewind = true; }
    const fromFrame = this.currentFrame;
    if (isImplicit) this.loopQueued = true;
    let framePos = this.tagPos;
    let index = 0;
    const clamped = Math.min(frame, Math.max(this.framesLoaded(), 0));
    while (this.currentFrame < clamped && this.tagPos < this.frames.length) {
      this.currentFrame++;
      framePos = this.tagPos;
      for (const tag of this.frames[this.tagPos].tags) {
        if (tag.tag === 'place') {
          index++;
          const cmd = gotoPlace(this.currentFrame, tag, isRewind, index);
          const i = commands.findIndex(o => o.place.depth === tag.depth);
          if (i >= 0) mergeGoto(commands[i], cmd); else commands.push(cmd);
        } else if (tag.tag === 'remove') {
          const i = commands.findIndex(o => o.place.depth === tag.depth);
          if (i >= 0) { commands[i] = commands[commands.length - 1]; commands.pop(); }
          if (!isRewind) {
            const toFrame = this.currentFrame;
            this.currentFrame = fromFrame;
            const child = this.childByDepth(tag.depth);
            if (child) this.removeChild(child);
            this.currentFrame = toFrame;
          }
        }
      }
      this.tagPos++;
    }
    const hitTarget = this.currentFrame === frame;
    if (isRewind) {
      const finals = new Map();
      for (const cmd of commands) finals.set(cmd.place.depth, cmd);
      const doomed = this.renderList.filter(c => !this.survivesRewind(c, finals, frame));
      for (const c of doomed) this.removeChild(c);
    }
    const run = cmd => {
      const p = cmd.place;
      const child = this.childByDepth(p.depth);
      const action = p.move && p.id === undefined ? 'modify' : (p.move ? 'replace' : 'place');
      if (child && (isRewind || action === 'modify')) child.applyPlaceObject(p);
      else if (action === 'replace' && child) { child.replaceWith(p.id); child.applyPlaceObject(p); child.placeFrame = cmd.frame; }
      else if (action === 'place' || action === 'replace') {
        const c = this.instantiateChild(p.id, p.depth, p);
        if (c) c.placeFrame = cmd.frame;
      }
    };
    commands.sort((a, b) => a.index - b.index);
    for (const cmd of commands) if (cmd.frame < frame) run(cmd);
    if (hitTarget) {
      this.currentFrame--;
      this.tagPos = framePos;
      this.runFrameInternal(false);
    } else this.currentFrame = clamped;
    for (const cmd of commands) if (cmd.frame >= frame) run(cmd);
  }
  survivesRewind(old, finals, frame) {
    const candidate = old.depth < F.AVM_DEPTH_BIAS;
    if (!candidate && !(old.character && old.character.type === 'morph')) return true;
    const fp = finals.get(old.depth);
    if (!fp) return false;
    const p = fp.place;
    if (old.placedByScript && old.depth < F.AVM_DEPTH_BIAS) return false;
    const idEq = !p.move || p.id !== undefined ? old.id === p.id : false;
    const ratioEq = p.ratio === undefined || old.ratio === p.ratio;
    const clipDepthEq = p.clipDepth === undefined || old.clipDepth === p.clipDepth;
    const cxEq = p.cxform === undefined || F.cxEq(old.cx, p.cxform);
    const mEq = p.matrix === undefined || F.matEq(old.matrix, p.matrix);
    if (old.isClip()) return ratioEq;
    if (old instanceof F.Graphic) return ratioEq && idEq && clipDepthEq && mEq && cxEq;
    return ratioEq && idEq && clipDepthEq;
  }
  avm1Unload() {
    for (const child of this.renderList) child.avm1Unload();
    if (!this.pendingRemoval) this.eventDispatch(EV.UNLOAD, 'onUnload');
    this.removed = true;
  }
  hasUnloadHandler() { return this.clipActions.some(h => h.events & EV.UNLOAD); }

  // ------------------------------------------------------------- mouse input (movie_clip.rs TInteractiveObject)
  isInteractive() { return true; }
  enabled() {
    if (!this.obj) return false;
    const vm = this.player.vm;
    const v = vm.getProp(this.obj, 'enabled');
    return v === undefined ? true : vm.toBool(v);
  }
  isButtonMode() {
    const G = F.BUTTON_GEN;
    if (this.bmGen === G.gen && !G.noCache && !this.removed) return this.bmValue;
    const v = this.computeButtonMode();
    this.bmGen = G.gen; this.bmValue = v;
    return v;
  }
  computeButtonMode() {
    let flags = 0;
    for (const h of this.clipActions) flags |= h.events;
    if (flags & BUTTON_EVENT_FLAGS) return true;
    if (!this.parent || this.parent.isStage) return false;
    if (!this.obj) return false;
    const vm = this.player.vm;
    return BUTTON_EVENT_METHODS.some(m => vm.hasProperty(this.obj, m));
  }
  filterClipEvent(ev) {
    if (isButtonEvent(ev)) {
      if (this.visible === false && ev !== 'releaseOutside') return false;
      if (!this.enabled()) return false;
    }
    return true;
  }
  clipEventDispatch(ev) {
    const p = this.player;
    const frameName = (ev === 'rollOut' || ev === 'releaseOutside') ? '_up'
      : (ev === 'rollOver' || ev === 'release' || ev === 'dragOut') ? '_over'
      : (ev === 'press' || ev === 'dragOver') ? '_down' : null;
    if (frameName) {
      const f = this.frameLabelToNumber(frameName);
      if (f !== undefined && this.isButtonMode()) this.gotoFrame(f, true);
    }
    if (p.swf.version >= 5 && this.obj) {
      const flag = MOUSE_EVENT_FLAG[ev];
      if (flag) for (const h of this.clipActions) if (h.events & flag) p.queueAction(this, { type: 'normal', code: h.actions }, 2);
      const name = F.EVENT_METHOD[ev];
      if (name && p.vm.shouldFireEventHandlers(this, ev === 'keyDown' || ev === 'keyUp')) p.queueAction(this, { type: 'method', object: this.obj, name }, 2);
    }
    return false;
  }
  // mouse_pick_avm1 (hitArea and drawings are not modelled; masks follow clip depths).
  // Whether any descendant could be picked with requireButtonMode: a button, a selectable text field
  // or a clip in button mode. Cached until the subtree's render lists change (markPickDirty) or a
  // button handler property changes anywhere (BUTTON_GEN). A subtree without one always picks null.
  mayPick() {
    const G = F.BUTTON_GEN;
    if (!this.pickDirty && this.mpGen === G.gen && !G.noCache) return this.mpValue;
    let v = this.isButtonMode();
    for (const c of this.renderList) {
      const hit = c.isClip() ? c.mayPick() : (c.character && c.character.type === 'button') || (c.isSelectable ? c.isSelectable() : false);
      v = v || hit;
    }
    this.pickDirty = false; this.mpGen = G.gen; this.mpValue = v;
    return v;
  }
  // Whether any clip in this subtree (including clips inside buttons) has onClipEvent(mouseMove /
  // mouseDown / mouseUp) handlers. Same invalidation as mayPick. Computes every child (no early
  // exit) so that a clean node only has clean descendants.
  mayMouse() {
    if (!this.mouseDirty) return this.mmValue;
    let v = false;
    for (const h of this.clipActions) if (h.events & MOUSE_CLIP_BITS) v = true;
    for (const c of this.renderList) if (containerMayMouse(c)) v = true;
    this.mouseDirty = false; this.mmValue = v;
    return v;
  }
  mousePick(px, py, requireButtonMode) {
    if (this.removed || this.visible === false) return null;
    if (requireButtonMode && !this.mayPick()) return null;
    if (this.isButtonMode() && requireButtonMode && this.obj && this.player.vm.getProp(this.obj, 'hitArea') !== undefined) {
      throw new Error('hitArea mouse picking is not ported');
    }
    if (this.isButtonMode() && this.hitTestShape(px, py, F.HIT_SKIP_INVISIBLE | F.HIT_SKIP_MASK)) return this;
    if (!this.globalInvertible()) return null;
    let hitDepth = 0, result = null;
    const options = F.HIT_SKIP_INVISIBLE | F.HIT_SKIP_MASK;
    const checkNonInteractive = !requireButtonMode;
    for (let i = this.renderList.length - 1; i >= 0; i--) {
      const child = this.renderList[i];
      if (child.clipDepth > 0) {
        if (result && child.clipDepth >= hitDepth) {
          if (child.hitTestShape(px, py, F.HIT_MOUSE_PICK)) return result;
          result = null;
        }
      } else if (!result) {
        if (child.isInteractive()) result = child.mousePick(px, py, requireButtonMode);
        else if (checkNonInteractive && child.hitTestShape(px, py, options)) result = this;
        if (result) hitDepth = child.depth;
      }
    }
    return result;
  }
}

// Mark a container and its ancestors as needing a new mayPick(); a dirty node's ancestors are dirty.
function markPickDirty(node) {
  for (let n = node; n && !n.isStage; n = n.parent) { if (n.pickDirty && n.mouseDirty) break; n.pickDirty = true; n.mouseDirty = true; }
}
const MOUSE_CLIP_BITS = (1 << 3) | (1 << 4) | (1 << 5);
function containerMayMouse(c) {
  if (c.isClip()) return c.mayMouse();
  if (!c.renderList) return false;
  let v = false;
  for (const k of c.renderList) if (containerMayMouse(k)) v = true;
  return v;
}

// Buttons share the timeline container's depth/render list handling (container.rs ChildContainer).
for (const k of ['childByDepth', 'indexAdd', 'indexRemove', 'childByName', 'depthAbove', 'depthBelow', 'rawReplaceAtDepth',
  'replaceAtDepth', 'removeChildFromDepthList', 'removeChild', 'removeChildDirectly', 'updatePendingRemovals']) {
  F.Button.prototype[k] = MovieClip.prototype[k];
}

function gotoPlace(frame, tag, isRewind, index) {
  const place = { ...tag };
  if (isRewind && !tag.move && tag.id !== undefined) {
    if (place.matrix === undefined) place.matrix = F.IDENTITY();
    if (place.cxform === undefined) place.cxform = F.DEFAULT_CX();
    if (place.ratio === undefined) place.ratio = 0;
  }
  return { frame, place, index };
}
function mergeGoto(cur, next) {
  const c = cur.place, n = next.place;
  const nextModify = n.move && n.id === undefined;
  if (!nextModify) { c.move = n.move; c.id = n.id; cur.frame = next.frame; }
  if (n.matrix !== undefined) c.matrix = n.matrix;
  if (n.cxform !== undefined) c.cxform = n.cxform;
  if (n.ratio !== undefined) c.ratio = n.ratio;
}

function shouldDelayRemoval(child) {
  if (child.isClip()) {
    if (child.hasUnloadHandler()) return true;
    if (child.obj && child.player.vm.hasProperty(child.obj, 'onUnload')) return true;
  }
  if (child.renderList) for (const c of child.renderList) if (shouldDelayRemoval(c)) return true;
  return false;
}
function queueRemoval(child) {
  if (child.renderList) for (const c of child.renderList) queueRemoval(c);
  child.depth = -child.depth - 1;
  child.pendingRemoval = true;
  child.player.removalsQueued = true;
  if (child.isClip()) child.eventDispatch(EV.UNLOAD, 'onUnload');
}

module.exports = { MovieClip, EV, MOUSE_EVENT_FLAG, isButtonEvent, markPickDirty, containerMayMouse };
