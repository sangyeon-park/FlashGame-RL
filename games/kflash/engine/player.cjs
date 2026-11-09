'use strict';
// Frame loop, action queue, AVM1 execution list, mouse input and the builtins the games touch.
// Mirrors Ruffle cac5c99 player.rs (run_frame / run_actions / handle_input_event / update_drag /
// update_mouse_state), avm1/runtime.rs and avm1/globals.
const F = require('./flash.cjs');
const { MovieClip, isButtonEvent, containerMayMouse } = require('./movieclip.cjs');
const { VM, ExecutionTimeout } = require('./avm.cjs');
const libm = require('./libm.cjs');
const V = require('./avm1_values.cjs');
const { setStringVersion } = require('./strings.cjs');
const { BinaryHeap } = require('./binary_heap.cjs');
const { AvmObject } = F;

function matDelta(s, dx, dy) {
  dx = Math.fround(dx); dy = Math.fround(dy);
  return [F.roundToI32(Math.fround(Math.fround(s.a * dx) + Math.fround(s.c * dy))),
          F.roundToI32(Math.fround(Math.fround(s.b * dx) + Math.fround(s.d * dy)))];
}

// Flash Player / Ruffle random(): avmplus MathUtils RandomFastNext + RandomPureHasher.
// avm_rng.rs: seeded on first use (u == 0) from the page clock in microseconds (as u32); `seedFn`
// gives that seed lazily, otherwise `seed` is used as given (the pinned-clock pages).
class AvmRng {
  constructor(seed, seedFn = null) { this.u = seed >>> 0; this.seedFn = seedFn; this.calls = 0; }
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
    if (this.u === 0) {
      if (!this.seedFn) throw new Error('AvmRng seed must be nonzero');
      this.u = this.seedFn() >>> 0;
    }
    this.calls++;
    if (this.onCall) this.onCall(this.calls);
    let a = this.fastNext();
    a = this.hash(Math.imul(a, 71));
    return a & 0x7fffffff;
  }
}

class Player {
  // dateMode 'pinned': the reference page fixes `new Date()` at clockMs (random() seeded from it);
  // 'clock': `new Date()` is clockMs + the page clock, as in a browser, and random() is seeded from it
  // on first use (games whose logic compares Date with getTimer, e.g. NHN's speed-hack check).
  constructor(swf, { seed = 1, swfBytes = 0, clockMs = 1, loadImport = null, launchTicks = 0, dateMode = 'pinned' } = {}) {
    this.dateMode = dateMode;
    this.getTimeCalls = 0;
    this.timeOffset = 0;
    // Page clock of the Ruffle web reference (games/kflash/capture_clock.js): every tick advances
    // performance.now() by 1000/fps + 0.00001 ms (ruffle_mouse.py), and the movie's first frame runs on
    // tick `launchTicks + 1` (the ticks before it load and preload the movie). getTimer() is the time
    // since launch, timers advance by each tick's clock difference (timer.rs update_timers).
    this.tickMs = 1000 / swf.frameRate + 0.00001;
    this.pageClock = 0;
    for (let i = 0; i < launchTicks; i++) this.pageClock += this.tickMs;
    this.timers = new BinaryHeap((a, b) => a.tickTime >= b.tickTime);   // Ord: tick_time reversed
    this.timerCounter = 0;
    this.timerNowUs = 0;
    this.dateClockMs = clockMs;   // the page clock's `new Date()` (see globals_ext.cjs installDate)
    this.swf = swf;
    F.setCaseSensitive(swf.version >= 7);
    setStringVersion(swf.version);
    this.exports = new Map(Object.entries(swf.exports).map(([k, v]) => [k.toLowerCase(), v]));
    this.classRegistry = new Map();
    this.lastKeyCode = 0;
    this.hasKeyPressHandlers = hasKeyPressHandlers(swf);
    this.importAssets(loadImport);
    this.queues = [[], [], []];
    this.queueHeads = [0, 0, 0];
    this.execHead = null;
    this.instanceCounter = 0;
    this.quality = 'HIGH';
    this.keys = new Set();
    this.traces = [];
    this.onTrace = null;
    this.rng = dateMode === 'clock' ? new AvmRng(0, () => Number(BigInt(this.dateNowMs()) * 1000n % 4294967296n)) : new AvmRng(seed);
    this.swfBytes = swfBytes;
    this.frameCount = 0;
    // Mouse state (player.rs mouse_position / MouseData / DragObject). Positions are stage twips.
    this.mouse = { x: 0, y: 0, down: false, hovered: null, pressed: null };
    this.drag = null;
    this.updatingDropTarget = false;
    this.onFSCommand = null;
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
  // activation.rs action_toggle_quality: HIGH/BEST -> LOW, back to BEST if bitmap downsampling was on.
  toggleQuality() {
    if (this.quality === 'HIGH' || this.quality === 'BEST') { this.downsampling = this.quality === 'BEST'; this.quality = 'LOW'; }
    else this.quality = this.downsampling ? 'BEST' : 'HIGH';
  }
  // movie_clip.rs preload -> do_init_action: DoInitAction blocks (AS2 #initclip class definitions) run
  // while the movie is preloaded, before the frame holding them is run, in tag order, in the root's
  // timeline scope (avm1/runtime.rs run_stack_frame_for_init_action, which first pushes undefined).
  // The headless player has the whole movie loaded before frame 1, so all of them run here.
  runInitActions() {
    for (const frame of this.swf.root.frames) for (const t of frame.tags) {
      if (t.tag !== 'initaction' || !t.actions.length) continue;
      this.vm.stack.push(undefined);
      this.vm.runAction(this.root, t.actions);
    }
    for (const c of Object.values(this.swf.characters)) {
      if (c && c.frames && c.frames.some(f => f.tags.some(t => t.tag === 'initaction'))) {
        throw new Error(`DoInitAction inside DefineSprite ${c.id} (not ported)`);
      }
    }
  }
  // getTimer() is wall-clock time in Flash/Ruffle; headless runs use a virtual clock that advances
  // 34 ms per frame so the game's 33 ms busy-wait frame limiter never spins.
  // activation.rs action_get_time: time since launch plus the busy-loop offset (from the 20th call
  // in one update, +1 ms every 5th call; Player::tick then delays the next frame by the offset).
  getTimer() {
    this.getTimeCalls++;
    if (this.getTimeCalls >= 20 && this.getTimeCalls % 5 === 0) this.timeOffset++;
    return (Math.floor(this.pageClock) + this.timeOffset) >>> 0;
  }
  // JS `new Date()` on the reference page (ms, truncated by the Date constructor).
  dateNowMs() { return this.dateMode === 'clock' ? Math.trunc(this.dateClockMs + this.pageClock) : this.dateClockMs; }
  trace(s) { this.traces.push(s); if (this.onTrace) this.onTrace(s); }
  setDefaultInstanceName(d) {
    if (d.name === null) { d.setName('instance' + this.instanceCounter); this.instanceCounter = (this.instanceCounter + 1) | 0; }
  }
  addToExecList(clip) {
    if (!clip.inExecList) { clip.nextExec = this.execHead; this.execHead = clip; clip.inExecList = true; }
  }
  // movie_clip.rs clone_sprite (CloneSprite / duplicateMovieClip).
  cloneSprite(sprite, target, depth, initObject) {
    const parent = sprite.parent;
    if (!parent || parent.isStage || !parent.isClip || !parent.isClip() || sprite.isLevel) return null;   // not the root
    if (depth < 0 || depth > F.AVM_MAX_DEPTH) return null;
    if (!sprite.id) throw new Error('duplicating a script-created clip is not ported');
    if (!sprite.isClip()) throw new Error('duplicating a ' + (sprite.character && sprite.character.type) + ' is not ported');
    const clone = this.instantiateById(sprite.id, (parent.sprite && parent.sprite.lib) || this.swf);
    if (!clone) return null;
    clone.placedByScript = true;
    clone.setName(target);
    parent.replaceAtDepth(clone, depth);
    clone.matrix = { ...sprite.matrix };
    clone.cx = sprite.cx ? { ...sprite.cx } : sprite.cx;
    clone.clipActions = sprite.clipActions;
    if (sprite.drawing) throw new Error('duplicating drawn content is not ported');
    clone.postInstantiation(initObject, 'avm1', true);
    return clone;
  }
  instantiateById(id, lib = this.swf) {
    const c = lib.characters[id];
    if (!c) return null;
    switch (c.type) {
      case 'sprite': return new MovieClip(this, c);
      case 'shape': case 'morph': case 'text': case 'bitmap': return new F.Graphic(this, c);
      case 'edittext': return new F.EditText(this, c);
      case 'button': return new F.Button(this, c);
      default: return null;
    }
  }
  queueAction(clip, action, priority) {
    // A method that no object ever defined cannot be found when the action runs: do not queue it.
    if (action.type === 'method' && !F.nameMaybeDefined(action.name)) { F.SKIPPED_METHODS.add(F.lcAlways(action.name)); return; }
    this.queues[priority].push({ clip, action });
  }
  removeDisplayObject(d) {
    if (d.depth >= F.AVM_DEPTH_BIAS && d.depth < F.AVM_MAX_REMOVE_DEPTH && !d.removed) {
      if (d.parent && d.parent.isClip && d.parent.isClip()) d.parent.removeChild(d);
    }
  }

  // ---------------------------------------------------------------- one Flash frame
  // One Ruffle web tick that runs exactly one frame: run_frame inside Player::update (actions,
  // drag, mouse state), then the tick's trailing update for the stream manager (the same again).
  runFrame() {
    const prevClock = this.pageClock;
    this.pageClock += this.tickMs;
    const dtUs = Math.floor((this.pageClock - prevClock) * 1000);
    if (this.halted) { this.frameCount++; return; }
    this.guard(() => {
      this.getTimeCalls = 0;   // a new UpdateContext for each of run_frame, update_timers and the trailing update
      if (!this.preloaded) { this.preloaded = true; this.runInitActions(); }
      this.runFrameScripts();
      this.afterUpdate();
      this.getTimeCalls = 0;
      this.updateTimers(dtUs);
      this.getTimeCalls = 0;
      this.runActions();
      this.afterUpdate();
    });
    if (this.timeOffset) throw new Error('getTimer busy-loop offset: Ruffle would delay the next frame (not ported)');
    this.frameCount++;
  }
  // ---------------------------------------------------------------- timers (timer.rs)
  // Ruffle keeps timers in a std BinaryHeap ordered by tick_time (min first); timers due at the same
  // microsecond come out in heap order, reproduced by binary_heap.cjs.
  addTimer(callback, interval, isTimeout) {
    const iv = Math.max(interval, 10) * 1000;
    this.timerCounter = (this.timerCounter + 1) | 0;
    this.timers.push({ id: this.timerCounter, callback, tickTime: this.timerNowUs + iv, interval: iv, isTimeout });
    return this.timerCounter;
  }
  removeTimer(id) {
    const n = this.timers.length;
    this.timers.retain(t => t.id !== id);
    return this.timers.length < n;
  }
  updateTimers(dtUs) {
    this.timerNowUs += dtUs;
    if (!this.timers.length) return;
    let ticks = 0;
    for (;;) {
      const timer = this.timers.peek();
      if (!timer || !(timer.tickTime < this.timerNowUs)) break;
      if (++ticks > 10) { this.timerNowUs = timer.tickTime - 100; break; }
      const cb = timer.callback, expected = timer.id;
      let cancel = false;
      if (cb.func) this.vm.runCallback(this.root, () => this.vm.call(cb.func, undefined, cb.params));
      else {
        const d = cb.object.native && cb.object.native.kind === 'clip' ? cb.object.native.dobj : null;
        if (d && d.removed) cancel = true;
        else this.vm.runCallback(this.root, () => this.vm.callMethod(cb.object, cb.method, cb.params, true));
      }
      this.runActions();
      if (!this.timers.length) break;
      const next = this.timers.peek();
      if (next.id === expected) {
        if (next.isTimeout || cancel) this.timers.pop();
        else { next.tickTime += next.interval; this.timers.fixTop(); }
      }
    }
  }
  guard(fn) {
    if (this.halted) return;
    this.vm.actions = 0;
    try { fn(); } catch (e) {
      if (!(e instanceof ExecutionTimeout)) throw e;
      this.halted = true;   // like Ruffle's Avm1::halt(): no script runs again
      this.vm.clear();
    }
  }
  afterUpdate() { this.updateDrag(); this.updateMouseState(false, false); }
  fscommand(command, args) { if (this.onFSCommand) this.onFSCommand(command, args); }

  // ---------------------------------------------------------------- mouse input (between frames)
  // Pixel coordinates in stage space; Ruffle web passes the pointer offset (integer CSS px at 1:1).
  mouseMove(x, y) { this.inputEvent('move', x, y); }
  mouseDown(x, y) { this.inputEvent('down', x, y); }
  mouseUp(x, y) { this.inputEvent('up', x, y); }
  // ---------------------------------------------------------------- keyboard input (between frames)
  // player.rs handle_input_event for KeyDown/KeyUp: key state, keyDown/keyUp clip events on every
  // clip, then Key.onKeyDown/onKeyUp listeners (a queued NotifyListeners action), then the queue.
  // `code` is the Flash key code (37-40 arrows, 32 space, ...).
  keyDown(code) { this.keyEvent(true, code); }
  keyUp(code) { this.keyEvent(false, code); }
  keyEvent(down, code) {
    if (this.hasKeyPressHandlers) throw new Error('keyPress button/clip handlers are not ported');
    this.getTimeCalls = 0;
    if (down) { this.keys.add(code); this.lastKeyCode = code; } else this.keys.delete(code);
    this.guard(() => {
      this.stageClipEvent(down ? 'keyDown' : 'keyUp');
      this.queueAction(this.root, { type: 'notify', listener: 'Key', method: down ? 'onKeyDown' : 'onKeyUp', args: [] }, 2);
      this.runActions();
    });
  }
  // movie_clip.rs import_assets + loader.rs load_asset_movie + export_assets: every ImportAssets tag
  // (in order) loads its movie, whose exports named like an import so far are registered under the
  // importer's id (the first registration of an id wins) and exported under that name. Ruffle waits
  // for each load before preloading on, so all of this precedes the first frame.
  importAssets(loadImport) {
    const imports = this.swf.imports || [];
    if (!imports.length) return;
    if (!loadImport) throw new Error('the movie imports assets: pass loadImport(url) -> SWF bytes');
    const { parseSwf } = require('./swf.cjs');
    const byName = new Map();
    for (const imp of imports) {
      if (!imp.url) continue;
      for (const a of imp.assets) byName.set(a.name, a.id);
      const bytes = loadImport(imp.url);
      let movie = IMPORT_CACHE.get(bytes);
      if (!movie) { movie = parseSwf(bytes); IMPORT_CACHE.set(bytes, movie); }
      if (movie.version !== this.swf.version) throw new Error(`imported movie is SWF${movie.version}, importer SWF${this.swf.version} (not ported)`);
      for (const [name, exportId] of Object.entries(movie.exports)) {
        const ch = movie.characters[exportId];
        const id = byName.get(name);
        if (!ch || id === undefined) continue;
        if (!this.swf.characters[id]) this.swf.characters[id] = ch;
        this.exports.set(name.toLowerCase(), id);
        if (ch.type === 'sprite') ch.exportedName = name;   // register_export on the importer
      }
    }
    setStringVersion(this.swf.version);
  }
  registeredConstructor(sprite) {
    const name = sprite && sprite.exportedName;
    return name === undefined ? null : (this.classRegistry.get(F.lc(name)) || null);
  }
  inputEvent(type, x, y) {
    this.getTimeCalls = 0;
    const m = this.mouse;
    const prev = m.down;
    if (type === 'down') { m.down = true; this.keys.add(1); }
    else if (type === 'up') { m.down = false; this.keys.delete(1); }
    const changed = prev !== m.down;
    this.guard(() => {
      // Clip events on every clip, Mouse listeners (a queued NotifyListeners action), then the queue.
      this.stageClipEvent(type === 'move' ? 'mouseMove' : type === 'down' ? 'mouseDown' : 'mouseUp');
      if (this.mouseListenersUsed) {
        const method = type === 'move' ? 'onMouseMove' : type === 'down' ? 'onMouseDown' : 'onMouseUp';
        this.queueAction(this.root, { type: 'notify', listener: 'Mouse', method, args: [] }, 2);
      }
      this.runActions();
      const nx = V.asI32(x * 20), ny = V.asI32(y * 20);
      const moved = nx !== m.x || ny !== m.y;
      m.x = nx; m.y = ny;
      this.updateDrag();
      this.updateMouseState(changed, moved);
    });
  }
  // interactive.rs handle_clip_event (+ propagate_to_children).
  handleClipEvent(obj, ev) {
    if (!obj.filterClipEvent(ev)) return false;
    // mouseMove/Down/Up dispatch only queues actions (no display list changes), so the render list
    // can be walked in place, top to bottom.
    if ((ev === 'mouseMove' || ev === 'mouseDown' || ev === 'mouseUp' || ev === 'keyDown' || ev === 'keyUp') && obj.renderList) {
      const kids = obj.renderList;
      for (let i = kids.length - 1; i >= 0; i--) { const child = kids[i]; if (child.isInteractive() && this.handleClipEvent(child, ev)) return true; }
    }
    return obj.clipEventDispatch(ev);
  }
  stageClipEvent(ev) {
    const levels = [...this.levels.entries()].sort((a, b) => b[0] - a[0]).map(e => e[1]);
    // When no object ever defined onMouseMove/onMouseDown/onMouseUp, the broadcast can only queue
    // onClipEvent handlers (buttons and text fields do nothing with these events), so subtrees without
    // such handlers are skipped. The skipped method name guards against a later definition.
    const method = F.EVENT_METHOD[ev];
    if (ev === 'keyDown' || ev === 'keyUp') {   // methods need focus (none here): only onClipEvent handlers fire
      for (const level of levels) if (this.handleClipEvent(level, ev)) return true;
      return false;
    }
    if (!F.nameMaybeDefined(method)) {
      F.SKIPPED_METHODS.add(F.lcAlways(method));
      for (const level of levels) this.clipEventsOnly(level, ev);
      return false;
    }
    for (const level of levels) if (this.handleClipEvent(level, ev)) return true;
    return false;
  }
  clipEventsOnly(obj, ev) {
    if (!containerMayMouse(obj) || !obj.filterClipEvent(ev)) return;
    const kids = obj.renderList;
    for (let i = kids.length - 1; i >= 0; i--) if (kids[i].isInteractive()) this.clipEventsOnly(kids[i], ev);
    if (obj.isClip()) obj.clipEventDispatch(ev);
  }
  runMousePick(requireButtonMode) {
    const levels = [...this.levels.entries()].sort((a, b) => b[0] - a[0]).map(e => e[1]);
    for (const level of levels) {
      const r = level.mousePick(this.mouse.x, this.mouse.y, requireButtonMode);
      if (r) return r;
    }
    return null;
  }
  startDrag(dobj, lockCenter, constraint) {
    let rect = null;
    if (constraint) {
      let [x0, y0, x1, y1] = constraint.map(v => V.asI32((Number.isFinite(v) ? v : 0) * 20));
      if (x1 < x0) [x0, x1] = [x1, x0];
      if (y1 < y0) [y0, y1] = [y1, y0];
      rect = { xMin: x0, yMin: y0, xMax: x1, yMax: y1 };
    }
    this.drag = { obj: dobj, lastX: this.mouse.x, lastY: this.mouse.y, lockCenter, rect };
  }
  stopDrag() { this.updateDrag(); this.drag = null; }
  // player.rs update_drag
  updateDrag() {
    if (this.updatingDropTarget || !this.drag) return;
    const drag = this.drag, d = drag.obj, m = this.mouse;
    if (d.removed) { this.drag = null; return; }
    const l2g = d.parent && !d.parent.isStage ? d.parent.localToGlobalMatrix() : F.IDENTITY();
    const g2l = F.matInverse(l2g) || F.IDENTITY();
    const clamp = (x, y) => (drag.rect ? [Math.min(Math.max(x, drag.rect.xMin), drag.rect.xMax), Math.min(Math.max(y, drag.rect.yMin), drag.rect.yMax)] : [x, y]);
    let nx, ny;
    if (drag.lockCenter) {
      [nx, ny] = clamp(...F.matPoint(g2l, m.x, m.y));
    } else {
      const px = d.matrix.tx, py = d.matrix.ty;
      const [dx, dy] = matDelta(g2l, (m.x - drag.lastX) | 0, (m.y - drag.lastY) | 0);
      [nx, ny] = clamp((px + dx) | 0, (py + dy) | 0);
      const [ex, ey] = matDelta(l2g, (nx - px) | 0, (ny - py) | 0);
      drag.lastX = (drag.lastX + ex) | 0; drag.lastY = (drag.lastY + ey) | 0;
    }
    d.setX(nx); d.setY(ny);
    if (d.isClip() && this.swf.usesDropTarget) {
      const wasVisible = d.visible;
      d.visible = false;
      this.updatingDropTarget = true;
      const target = this.runMousePick(false);
      this.updatingDropTarget = false;
      d.dropTarget = target;
      d.visible = wasVisible;
    }
  }
  // display_object.rs local_mouse_position with a 1:1 view matrix; returns local twips.
  localMouse(d) {
    const T2P = F.mat(Math.fround(0.05), 0, 0, Math.fround(0.05), 0, 0);
    const [gx, gy] = F.matPoint(T2P, ...F.matPoint(F.IDENTITY(), this.mouse.x, this.mouse.y));
    const m = F.matMul(F.matMul(F.IDENTITY(), T2P), d.isStage ? F.IDENTITY() : d.localToGlobalMatrix());
    const inv = F.matInverse(m) || F.IDENTITY();
    return F.matPoint(inv, gx, gy);
  }
  static sameCharacter(a, b) { return a.depth === b.depth && a.id === b.id; }
  findFirstCharacterInstance(obj, prev) {
    if (!obj.renderList) return null;
    for (const child of obj.renderList) {
      if (Player.sameCharacter(child, prev)) return child;
      const r = this.findFirstCharacterInstance(child, prev);
      if (r) return r;
    }
    return null;
  }
  // player.rs update_mouse_state (left button only; the cursor is not modelled).
  updateMouseState(changed, moved) {
    const m = this.mouse;
    let skipHover = !moved && !changed && m.hovered !== null;
    const newOver = this.runMousePick(true);
    const events = [];
    let newOverUpdated = false;
    if (m.hovered) {
      const hovered = m.hovered;
      if (hovered.removed) {
        m.hovered = null;
        if (newOver && Player.sameCharacter(newOver, hovered)) {
          if (hovered.state !== undefined && newOver.setState) newOver.setState(hovered.state);
          m.hovered = newOver;
          newOverUpdated = true;
        }
      }
      if (hovered.visible === false) skipHover = false;
    }
    if (m.pressed && m.pressed.removed) {
      const pressed = m.pressed;
      m.pressed = null;
      const found = this.findFirstCharacterInstance(this.root, pressed);
      if (found) {
        if (pressed.state !== undefined && found.setState) found.setState(pressed.state);
        m.pressed = found.isInteractive() ? found : null;
      }
    }
    const curOver = m.hovered;
    if (!skipHover && curOver !== newOver) {
      if (m.down) {
        m.hovered = newOver;
        if (m.pressed) {
          if (m.pressed === curOver) events.push([m.pressed, 'dragOut']);
          else if (m.pressed === newOver) events.push([m.pressed, 'dragOver']);
        }
        if (!this.drag) {
          if (curOver && m.pressed !== curOver) events.push([curOver, 'dragOut']);
          if (newOver && m.pressed !== newOver) events.push([newOver, 'dragOver']);
        }
      } else {
        if (curOver) events.push([curOver, 'rollOut']);
        if (newOver) events.push([newOver, 'rollOver']);
      }
    }
    if (!skipHover && !newOverUpdated) m.hovered = newOver;
    if (changed) {
      if (m.down) {
        if (m.hovered) { events.push([m.hovered, 'press']); m.pressed = m.hovered; }
      } else {
        let inside = m.pressed === m.hovered;
        if (m.pressed && m.hovered && !inside) inside = Player.sameCharacter(m.pressed, m.hovered);
        if (inside) { if (m.pressed) events.push([m.pressed, 'release']); }
        else {
          if (m.pressed) events.push([m.pressed, 'releaseOutside']);
          if (m.hovered) events.push([m.hovered, 'rollOver']);
        }
        m.pressed = null;
      }
    }
    for (const [obj, ev] of events) if (!obj.removed) this.handleClipEvent(obj, ev);
    this.runActions();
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
    if (!this.removalsQueued) return;   // set by movieclip.cjs queueRemoval
    const out = [];
    const find = obj => {
      if (!obj.renderList) return;
      for (const child of obj.renderList) {
        if (child.pendingRemoval) out.push(child);
        else find(child);
      }
    };
    for (const level of this.levels.values()) find(level);
    let left = false;
    for (const child of out) {
      const p = child.parent;
      if (p && p.isClip && p.isClip()) { p.removeChildDirectly(child); p.updatePendingRemovals(); } else left = true;
    }
    this.removalsQueued = left;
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
        F.SKIPPED_METHODS.clear();
        break;
      }
      const { clip, action } = item;
      if (!action.isUnload && (clip.removed || clip.pendingRemoval)) continue;
      switch (action.type) {
        case 'normal': case 'init': vm.runAction(clip, action.code); break;
        case 'construct':
          if (action.ctor) {   // player.rs run_actions Construct { constructor: Some }
            const proto = vm.getProp(action.ctor, 'prototype');
            if (clip.obj) {
              clip.obj.proto = proto instanceof AvmObject ? proto : null; clip.obj.protoDefined = true;
              for (const code of action.events) vm.runAction(clip, code);
              vm.constructOnExisting(action.ctor, clip.obj, []);
            }
          } else for (const code of action.events) vm.runAction(clip, code);
          break;
        case 'notify': vm.notifySystemListeners(action.listener, action.method, action.args); break;
        case 'method': if (F.nameMaybeDefined(action.name)) vm.runMethod(clip, action.object, action.name, []); break;
      }
    }
  }
}

// Parsed imported movies by their bytes (loadImport should return the same Buffer each time).
const IMPORT_CACHE = new WeakMap();
// Buttons with keyPress conditions or onClipEvent(keyPress) handlers (not ported).
function hasKeyPressHandlers(swf) {
  const sprites = [swf.root, ...Object.values(swf.characters).filter(c => c && c.frames)];
  for (const c of Object.values(swf.characters)) if (c && c.type === 'button' && c.conds.some(k => (k.cond >> 9) & 0x7f)) return true;
  for (const s of sprites) for (const f of s.frames) for (const t of f.tags) {
    if (t.clipActions && t.clipActions.some(h => h.events & (1 << 17))) return true;
  }
  return false;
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
  // movie_clip.rs duplicate_movie_clip: biased depth, optional init object (not version-gated).
  mcMethod('duplicateMovieClip', (vm, c, args) => {
    if (args.length < 1) return undefined;
    const name = vm.toStr(args[0]);
    const depth = ((args.length > 1 ? vm.toI32(args[1]) : 0) + F.AVM_DEPTH_BIAS) | 0;
    const init = args.length > 2 ? vm.coerceToObject(args[2]) : null;
    const clone = player.cloneSprite(c, name, depth, init instanceof AvmObject ? init : null);
    return clone ? clone.obj : undefined;
  });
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
        // Rectangle::intersects only checks that `self` is valid; an invalid rect is all 0x7ffffff.
        const a = c.worldBounds(), I = 0x7ffffff;
        const b = other.worldBounds() || { xMin: I, xMax: I, yMin: I, yMax: I };
        return F.rectValid(a) && a.xMin <= b.xMax && a.xMax >= b.xMin && a.yMin <= b.yMax && a.yMax >= b.yMin;
      }
    }
    return false;
  });
  mcMethod('startDrag', (vm, c, args) => {
    const lock = args.length > 0 ? vm.toBool(args[0]) : false;
    const cons = args.length > 1 ? [1, 2, 3, 4].map(i => vm.toNumber(args[i])) : null;
    player.startDrag(c, lock, cons);
  });
  mcMethod('stopDrag', () => { player.stopDrag(); });
  mc.defineValue('useHandCursor', true, F.DONT_ENUM);
  mc.defineValue('enabled', true, F.DONT_ENUM);
  mcMethod('localToGlobal', pointMethod(true));
  mcMethod('globalToLocal', pointMethod(false));
  klass('MovieClip', mc);
  protos.button = new AvmObject(protos.object);
  protos.button.defineValue('useHandCursor', true);
  protos.button.defineValue('enabled', true);
  klass('Button', protos.button);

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
