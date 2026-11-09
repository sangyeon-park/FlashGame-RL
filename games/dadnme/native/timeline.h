// MovieClip container operations and timeline (movieclip.cjs).
#pragma once
#include "display.h"

HD bool vmHasProperty(Env *e, i32 obj, i32 name);
HD void runFrameAvm1(Env *e, i32 id);

HD void queueAction(Env *e, i32 clip, i32 type, i32 block, i32 obj, i32 name, i32 isUnload, i32 priority) {
  i32 t = e->qTail[priority];
  if (t >= e->cap.queue) { fail(e, 9, priority); return; }
  QA *q = &e->queue[priority][t];
  q->clip = clip; q->type = type; q->block = block; q->obj = obj; q->name = name; q->isUnload = isUnload;
  e->qTail[priority] = t + 1;
}
HD void setDefaultInstanceName(Env *e, i32 id) {
  if (D(e, id)->name < 0) {
    u8 buf[24]; i32 n = 0;
    const char *pre = "instance"; while (pre[n]) { buf[n] = pre[n]; n++; }
    i32 v = e->instanceCounter; u8 tmp[12]; i32 k = 0; bool neg = v < 0; u32 u = neg ? 0u - (u32)v : (u32)v;
    do { tmp[k++] = '0' + u % 10; u /= 10; } while (u);
    if (neg) buf[n++] = '-';
    while (k) buf[n++] = tmp[--k];
    setName(e, id, intern(e, buf, n));
    e->instanceCounter = (i32)((u32)e->instanceCounter + 1u);
  }
}
HD void addToExecList(Env *e, i32 id) {
  DObj *d = D(e, id);
  if (!d->inExecList) { d->nextExec = e->execHead; e->execHead = id; d->inExecList = 1; }
}

HD void avm1Unload(Env *e, i32 id);
HD i32 rawReplaceAtDepth(Env *e, i32 pid, i32 child, i32 depth) {
  i32 prev = depthSet(e, pid, depth, child);
  DObj *p = D(e, pid);
  if (prev >= 0) {
    i32 pos = renderIndex(e, p, prev);
    if (pos >= 0) { e->ints[p->render + pos] = child; return prev; }
    listInsert(e, &p->render, &p->renderCount, &p->renderCap, p->renderCount, child);
    return -1;
  }
  i32 above = depthAbove(e, p, depth);
  if (above >= 0) {
    i32 pos = renderIndex(e, p, above);
    listInsert(e, &p->render, &p->renderCount, &p->renderCap, pos >= 0 ? pos : p->renderCount, child);
  } else listInsert(e, &p->render, &p->renderCount, &p->renderCap, p->renderCount, child);
  return -1;
}
HD i32 replaceAtDepth(Env *e, i32 pid, i32 child, i32 depth) {
  i32 removed = rawReplaceAtDepth(e, pid, child, depth);
  DObj *c = D(e, child);
  c->parent = pid; c->placeFrame = 0; c->depth = depth;
  e->pathEpoch++;
  if (removed >= 0) avm1Unload(e, removed);
  return removed;
}
HD bool shouldDelayRemoval(Env *e, i32 id) {
  DObj *d = D(e, id);
  if (d->kind == DK_CLIP) {
    const i32 *ca = e->P->sec[S_CLIPACTIONS];
    for (i32 i = 0; i < d->clipActionsCount; i++) if (ca[(d->clipActionsFirst + i) * 3] & EV_UNLOAD) return true;
    if (d->obj >= 0 && vmHasProperty(e, d->obj, N_onunload)) return true;
  }
  for (i32 i = 0; d->render >= 0 && i < d->renderCount; i++) if (shouldDelayRemoval(e, e->ints[D(e, id)->render + i])) return true;
  return false;
}
HD void eventDispatch(Env *e, i32 id, i32 flag, i32 methodName);
HD void queueRemoval(Env *e, i32 id) {
  DObj *d = D(e, id);
  for (i32 i = 0; d->render >= 0 && i < d->renderCount; i++) queueRemoval(e, e->ints[D(e, id)->render + i]);
  d = D(e, id);
  d->depth = -d->depth - 1;
  d->pendingRemoval = 1;
  if (d->kind == DK_CLIP) eventDispatch(e, id, EV_UNLOAD, N_onunload);
}
HD void removeChildDirectly(Env *e, i32 pid, i32 child) {
  depthRemove(e, pid, child);
  DObj *p = D(e, pid);
  i32 pos = renderIndex(e, p, child);
  if (pos >= 0) {
    listRemoveAt(e, p->render, &p->renderCount, pos);
    avm1Unload(e, child);
  }
}
HD void removeChild(Env *e, i32 pid, i32 child) {
  if (shouldDelayRemoval(e, child)) {
    depthRemove(e, pid, child);
    queueRemoval(e, child);
    D(e, pid)->hasPendingRemovals = 1;
    depthSet(e, pid, D(e, child)->depth, child);
    return;
  }
  removeChildDirectly(e, pid, child);
}
HD void swapAtDepth(Env *e, i32 pid, i32 child, i32 depth) {
  DObj *c = D(e, child);
  i32 prevDepth = c->depth;
  c->depth = depth; c->parent = pid;
  i32 prev = depthSet(e, pid, depth, child);
  if (prev >= 0) {
    c = D(e, child); c->clipDepth = 0;
    DObj *q = D(e, prev); q->depth = prevDepth; q->clipDepth = 0; q->transformedByScript = 1;
    depthSet(e, pid, prevDepth, prev);
    DObj *p = D(e, pid);
    i32 a = renderIndex(e, p, prev), b = renderIndex(e, p, child);
    if (a >= 0 && b >= 0) { e->ints[p->render + a] = child; e->ints[p->render + b] = prev; }
    return;
  }
  depthDeleteKey(e, pid, prevDepth);
  DObj *p = D(e, pid);
  i32 old = renderIndex(e, p, child);
  if (old >= 0) listRemoveAt(e, p->render, &p->renderCount, old);
  i32 below = depthBelow(e, p, depth);
  if (below >= 0) {
    i32 pos = renderIndex(e, p, below);
    listInsert(e, &p->render, &p->renderCount, &p->renderCap, pos >= 0 ? pos + 1 : 0, child);
  } else listInsert(e, &p->render, &p->renderCount, &p->renderCap, 0, child);
}
HD void updatePendingRemovals(Env *e, i32 pid) {
  DObj *p = D(e, pid);
  p->hasPendingRemovals = 0;
  for (i32 i = 0; i < p->depthCount; i++) if (D(e, e->ints[p->depthArr + 2 * i + 1])->pendingRemoval) { p->hasPendingRemovals = 1; break; }
}

// ------------------------------------------------------------------------------------------- lifecycle
HD i32 instantiateById(Env *e, i32 id);
HD void buttonPostInstantiation(Env *e, i32 id);
HD void clipPostInstantiation(Env *e, i32 id, bool runFrame) {
  DObj *d = D(e, id);
  if (d->postInstantiated) return;
  d->postInstantiated = 1;
  setDefaultInstanceName(e, id);
  addToExecList(e, id);
  d = D(e, id);
  if (d->obj < 0) {
    i32 o = newObj(e, e->pMovieClip, K_CLIP);
    e->objs[o].a = id;
    D(e, id)->obj = o;
    if (runFrame) runFrameAvm1(e, id);
    d = D(e, id);
    const i32 *ca = e->P->sec[S_CLIPACTIONS];
    for (i32 i = 0; i < d->clipActionsCount; i++) {
      const i32 *h = ca + (d->clipActionsFirst + i) * 3;
      if (h[0] & EV_INITIALIZE) queueAction(e, id, QA_INIT, h[2], -1, -1, 0, 0);
    }
    queueAction(e, id, QA_CONSTRUCT, -1, -1, -1, 0, 1);
  } else if (runFrame) runFrameAvm1(e, id);
}
HD void postInstantiation(Env *e, i32 id, bool runFrame) {
  DObj *d = D(e, id);
  if (d->kind == DK_CLIP) clipPostInstantiation(e, id, runFrame);
  else if (d->kind == DK_EDITTEXT) {
    setDefaultInstanceName(e, id);
    i32 o = newObj(e, e->pObject, K_EDITTEXT); e->objs[o].a = id; D(e, id)->obj = o;
  } else if (d->kind == DK_BUTTON) buttonPostInstantiation(e, id);
}
HD void eventDispatch(Env *e, i32 id, i32 flag, i32 methodName) {
  DObj *d = D(e, id);
  if (d->obj < 0) return;
  const i32 *ca = e->P->sec[S_CLIPACTIONS];
  for (i32 i = 0; i < d->clipActionsCount; i++) {
    const i32 *h = ca + (d->clipActionsFirst + i) * 3;
    if (h[0] & flag) queueAction(e, id, QA_NORMAL, h[2], -1, -1, flag == EV_UNLOAD, 2);
  }
  if (methodName >= 0) queueAction(e, id, QA_METHOD, -1, d->obj, methodName, flag == EV_UNLOAD, 2);
}
HD void runFrameInternal(Env *e, i32 id, bool runDisplayActions);
HD void runGoto(Env *e, i32 id, i32 frame, bool isImplicit);
HD void runFrameAvm1(Env *e, i32 id) {
  DObj *d = D(e, id);
  if (!d->initialized) { eventDispatch(e, id, EV_LOAD, N_onload); D(e, id)->initialized = 1; }
  else eventDispatch(e, id, EV_ENTER_FRAME, N_onenterframe);
  if (D(e, id)->playing) runFrameInternal(e, id, true);
}
HD void applyPlaceObject(Env *e, i32 id, const i32 *t, const i32 *defaults) {
  DObj *d = D(e, id);
  if (!d->transformedByScript) {
    i32 flags = t[2];
    if ((flags & 4) || (defaults && defaults[0])) {
      if (flags & 4) { d->a = bitsf(t[4]); d->b = bitsf(t[5]); d->c = bitsf(t[6]); d->d = bitsf(t[7]); d->tx = t[8]; d->ty = t[9]; }
      else { d->a = 1; d->b = 0; d->c = 0; d->d = 1; d->tx = 0; d->ty = 0; }
      d->scaleRotCached = 0;
    }
    if ((flags & 8) || (defaults && defaults[1])) {
      if (flags & 8) for (int k = 0; k < 8; k++) d->cx[k] = t[10 + k];
      else { d->cx[0] = d->cx[1] = d->cx[2] = d->cx[3] = 256; d->cx[4] = d->cx[5] = d->cx[6] = d->cx[7] = 0; }
    }
    if ((flags & 16) || (defaults && defaults[2])) d->ratio = (flags & 16) ? t[18] : 0;
  }
}
HD i32 instantiateChild(Env *e, i32 pid, i32 charId, i32 depth, const i32 *t, const i32 *defaults) {
  if (childByDepth(e, pid, depth) >= 0) return -1;
  i32 c = instantiateById(e, charId);
  if (c < 0) return -1;
  replaceAtDepth(e, pid, c, depth);
  DObj *d = D(e, c);
  d->instantiatedByTimeline = 1; d->depth = depth; d->parent = pid; d->placeFrame = D(e, pid)->currentFrame;
  applyPlaceObject(e, c, t, defaults);
  if (t[2] & 32) { setName(e, c, t[19]); D(e, c)->hasExplicitName = 1; }
  if (t[2] & 64) D(e, c)->clipDepth = t[20];
  if ((t[2] & 128) && D(e, c)->kind == DK_CLIP) { D(e, c)->clipActionsFirst = t[21]; D(e, c)->clipActionsCount = t[22]; }
  postInstantiation(e, c, false);
  if (D(e, c)->kind == DK_CLIP) runFrameAvm1(e, c);
  return c;
}
HD void replaceWith(Env *e, i32 id, i32 charId) {
  DObj *d = D(e, id);
  if (d->kind != DK_GRAPHIC) return;
  i32 t = charRow(e, charId)[0];
  if (t == CH_SHAPE || t == CH_MORPH || t == CH_TEXT) d->charId = charId;
}
HD void placeObject(Env *e, i32 id, const i32 *t) {
  i32 flags = t[2];
  bool move = flags & 1, hasId = flags & 2;
  if (!move && hasId) instantiateChild(e, id, t[3], t[1], t, 0);
  else if (move && hasId) {
    i32 c = childByDepth(e, id, t[1]);
    if (c >= 0) { replaceWith(e, c, t[3]); applyPlaceObject(e, c, t, 0); D(e, c)->placeFrame = D(e, id)->currentFrame; }
  } else if (move) {
    i32 c = childByDepth(e, id, t[1]);
    if (c >= 0) applyPlaceObject(e, c, t, 0);
  }
}
HD void stopClip(DObj *d) { d->playing = 0; }
HD void runFrameInternal(Env *e, i32 id, bool runDisplayActions) {
  DObj *d = D(e, id);
  i32 loaded = spriteFrames(e, d->sprite);
  if (d->currentFrame < loaded) d->currentFrame++;
  else if (loaded > 1) { runGoto(e, id, 1, true); return; }
  else stopClip(d);
  d = D(e, id);
  if (d->tagPos < loaded) {
    i32 n; const i32 *tags = frameTags(e, d->sprite, d->tagPos, &n);
    for (i32 i = 0; i < n; i++) {
      const i32 *t = tags + i * TAG_STRIDE;
      if (t[0] == TG_ACTION) { if (t[1] >= 0) queueAction(e, id, QA_NORMAL, t[1], -1, -1, 0, 2); }
      else if (runDisplayActions && t[0] == TG_PLACE) placeObject(e, id, t);
      else if (runDisplayActions && t[0] == TG_REMOVE) { i32 c = childByDepth(e, id, t[1]); if (c >= 0) removeChild(e, id, c); }
    }
    D(e, id)->tagPos++;
  }
}
HD void gotoFrame(Env *e, i32 id, i32 frame, bool stop) {
  DObj *d = D(e, id);
  d->playing = stop ? 0 : 1;
  if (frame < 1) frame = 1;
  if (frame != d->currentFrame) runGoto(e, id, frame, false);
}
HD i32 frameLabelToNumber(Env *e, i32 id, i32 label) {
  i32 l = lowerOf(e, label);
  const i32 *row = spriteRow(e, D(e, id)->sprite);
  const i32 *labels = e->P->sec[S_LABELS] + row[4] * 2;
  for (i32 i = 0; i < row[5]; i++) if (labels[i * 2] == l) return labels[i * 2 + 1];
  return -1;
}

// Goto commands: one per depth; copies of the place tag with merged fields.
struct GotoCmd { i32 frame, index, depth, flags, id, matrix[6], cx[8], ratio, name, clipDepth, caFirst, caCount; u8 dm, dc, dr; const i32 *tag; };
HD void cmdFromTag(GotoCmd *g, const i32 *t, i32 frame, i32 index, bool isRewind) {
  g->frame = frame; g->index = index; g->depth = t[1]; g->flags = t[2]; g->id = t[3]; g->tag = t;
  for (int k = 0; k < 6; k++) g->matrix[k] = t[4 + k];
  for (int k = 0; k < 8; k++) g->cx[k] = t[10 + k];
  g->ratio = t[18]; g->name = t[19]; g->clipDepth = t[20]; g->caFirst = t[21]; g->caCount = t[22];
  g->dm = g->dc = g->dr = 0;
  bool place = !(g->flags & 1) && (g->flags & 2);
  if (isRewind && place) {
    if (!(g->flags & 4)) g->dm = 1;
    if (!(g->flags & 8)) g->dc = 1;
    if (!(g->flags & 16)) g->dr = 1;
  }
}
HD void cmdMerge(GotoCmd *c, GotoCmd *n) {
  bool nextModify = (n->flags & 1) && !(n->flags & 2);
  if (!nextModify) { c->flags = (c->flags & ~3) | (n->flags & 3); c->id = n->id; c->frame = n->frame; }
  if (n->flags & 4) { c->flags |= 4; c->dm = 0; for (int k = 0; k < 6; k++) c->matrix[k] = n->matrix[k]; }
  else if (n->dm) { c->flags &= ~4; c->dm = 1; }
  if (n->flags & 8) { c->flags |= 8; c->dc = 0; for (int k = 0; k < 8; k++) c->cx[k] = n->cx[k]; }
  else if (n->dc) { c->flags &= ~8; c->dc = 1; }
  if (n->flags & 16) { c->flags |= 16; c->dr = 0; c->ratio = n->ratio; }
  else if (n->dr) { c->flags &= ~16; c->dr = 1; }
}
HD void cmdTag(GotoCmd *g, i32 *t, i32 *defaults) {
  for (int k = 0; k < TAG_STRIDE; k++) t[k] = 0;
  t[0] = TG_PLACE; t[1] = g->depth; t[2] = g->flags; t[3] = g->id;
  for (int k = 0; k < 6; k++) t[4 + k] = g->matrix[k];
  for (int k = 0; k < 8; k++) t[10 + k] = g->cx[k];
  t[18] = g->ratio; t[19] = g->name; t[20] = g->clipDepth; t[21] = g->caFirst; t[22] = g->caCount;
  defaults[0] = g->dm; defaults[1] = g->dc; defaults[2] = g->dr;
}
#define MAX_GOTO 512
HD bool survivesRewind(Env *e, i32 old, GotoCmd *cmds, i32 n) {
  DObj *o = D(e, old);
  bool candidate = o->depth < AVM_DEPTH_BIAS;
  bool morph = o->kind == DK_GRAPHIC && charRow(e, o->charId)[0] == CH_MORPH;
  if (!candidate && !morph) return true;
  GotoCmd *fp = 0;
  for (i32 i = 0; i < n; i++) if (cmds[i].depth == o->depth) { fp = &cmds[i]; }
  if (!fp) return false;
  if (o->placedByScript && o->depth < AVM_DEPTH_BIAS) return false;
  bool place = !(fp->flags & 1) || (fp->flags & 2);
  bool idEq = place ? o->charId == fp->id : false;
  bool hasRatio = (fp->flags & 16) || fp->dr, hasCx = (fp->flags & 8) || fp->dc, hasM = (fp->flags & 4) || fp->dm;
  i32 ratio = (fp->flags & 16) ? fp->ratio : 0;
  bool ratioEq = !hasRatio || o->ratio == ratio;
  bool clipDepthEq = !(fp->flags & 64) || o->clipDepth == fp->clipDepth;
  bool cxEq = true;
  if (hasCx) {
    i32 def[8] = {256, 256, 256, 256, 0, 0, 0, 0};
    for (int k = 0; k < 8; k++) if (o->cx[k] != ((fp->flags & 8) ? fp->cx[k] : def[k])) { cxEq = false; break; }
  }
  bool mEq = true;
  if (hasM) {
    if (fp->flags & 4) mEq = o->a == bitsf(fp->matrix[0]) && o->b == bitsf(fp->matrix[1]) && o->c == bitsf(fp->matrix[2]) && o->d == bitsf(fp->matrix[3]) && o->tx == fp->matrix[4] && o->ty == fp->matrix[5];
    else mEq = o->a == 1 && o->b == 0 && o->c == 0 && o->d == 1 && o->tx == 0 && o->ty == 0;
  }
  if (o->kind == DK_CLIP) return ratioEq;
  if (o->kind == DK_GRAPHIC) return ratioEq && idEq && clipDepthEq && mEq && cxEq;
  return ratioEq && idEq && clipDepthEq;
}
HD void runGotoCommand(Env *e, i32 id, GotoCmd *g, bool isRewind) {
  i32 t[TAG_STRIDE], defaults[3];
  cmdTag(g, t, defaults);
  i32 child = childByDepth(e, id, g->depth);
  bool move = g->flags & 1, hasId = g->flags & 2;
  bool modify = move && !hasId, replace = move && hasId;
  if (child >= 0 && (isRewind || modify)) applyPlaceObject(e, child, t, defaults);
  else if (replace && child >= 0) { replaceWith(e, child, g->id); applyPlaceObject(e, child, t, defaults); D(e, child)->placeFrame = g->frame; }
  else if (!modify) {
    i32 c = instantiateChild(e, id, g->id, g->depth, t, defaults);
    if (c >= 0) D(e, c)->placeFrame = g->frame;
  }
}
HD void runGoto(Env *e, i32 id, i32 frame, bool isImplicit) {
  u64 scratchMark=e->scratchTop;
  u64 scratchEnd=scratchMark+sizeof(GotoCmd)*MAX_GOTO+sizeof(i32)*1024;
  if(scratchEnd>(1<<20)){fail(e,33,(i32)scratchEnd);return;}
  GotoCmd *cmds=(GotoCmd *)(e->scratch+scratchMark);
  i32 *doomed=(i32 *)(e->scratch+scratchMark+sizeof(GotoCmd)*MAX_GOTO);
  e->scratchTop=scratchEnd;
  i32 n = 0;
  DObj *d = D(e, id);
  bool isRewind = false;
  if (frame <= d->currentFrame) { d->tagPos = 0; d->currentFrame = 0; isRewind = true; }
  i32 fromFrame = d->currentFrame;
  if (isImplicit) d->loopQueued = 1;
  i32 framePos = d->tagPos;
  i32 index = 0;
  i32 loaded = spriteFrames(e, d->sprite);
  i32 clamped = frame < loaded ? frame : loaded;
  while (D(e, id)->currentFrame < clamped && D(e, id)->tagPos < loaded) {
    d = D(e, id);
    d->currentFrame++;
    framePos = d->tagPos;
    i32 nt; const i32 *tags = frameTags(e, d->sprite, d->tagPos, &nt);
    for (i32 i = 0; i < nt; i++) {
      const i32 *t = tags + i * TAG_STRIDE;
      if (t[0] == TG_PLACE) {
        index++;
        GotoCmd g; cmdFromTag(&g, t, D(e, id)->currentFrame, index, isRewind);
        i32 k = -1;
        for (i32 j = 0; j < n; j++) if (cmds[j].depth == t[1]) { k = j; break; }
        if (k >= 0) cmdMerge(&cmds[k], &g);
        else { if (n >= MAX_GOTO) { fail(e, 10, n); e->scratchTop=scratchMark; return; } cmds[n++] = g; }
      } else if (t[0] == TG_REMOVE) {
        i32 k = -1;
        for (i32 j = 0; j < n; j++) if (cmds[j].depth == t[1]) { k = j; break; }
        if (k >= 0) { cmds[k] = cmds[n - 1]; n--; }
        if (!isRewind) {
          i32 toFrame = D(e, id)->currentFrame;
          D(e, id)->currentFrame = fromFrame;
          i32 c = childByDepth(e, id, t[1]);
          if (c >= 0) removeChild(e, id, c);
          D(e, id)->currentFrame = toFrame;
        }
      }
    }
    D(e, id)->tagPos++;
  }
  bool hitTarget = D(e, id)->currentFrame == frame;
  if (isRewind) {
    // Snapshot the render list: removals mutate it.
    DObj *p = D(e, id);
    i32 count = p->renderCount;
    i32 nd = 0;
    if (count > 1024) { fail(e, 11, count); e->scratchTop=scratchMark; return; }
    for (i32 i = 0; i < count; i++) { i32 c = e->ints[D(e, id)->render + i]; if (!survivesRewind(e, c, cmds, n)) doomed[nd++] = c; }
    for (i32 i = 0; i < nd; i++) removeChild(e, id, doomed[i]);
  }
  // stable sort by index (insertion)
  for (i32 i = 1; i < n; i++) { GotoCmd t = cmds[i]; i32 j = i - 1; while (j >= 0 && cmds[j].index > t.index) { cmds[j + 1] = cmds[j]; j--; } cmds[j + 1] = t; }
  for (i32 i = 0; i < n; i++) if (cmds[i].frame < frame) runGotoCommand(e, id, &cmds[i], isRewind);
  if (hitTarget) {
    D(e, id)->currentFrame--;
    D(e, id)->tagPos = framePos;
    runFrameInternal(e, id, false);
  } else D(e, id)->currentFrame = clamped;
  for (i32 i = 0; i < n; i++) if (cmds[i].frame >= frame) runGotoCommand(e, id, &cmds[i], isRewind);
  e->scratchTop=scratchMark;
}
HD void avm1Unload(Env *e, i32 id) {
  DObj *d = D(e, id);
  // Only MovieClip unloads its children (other display objects just mark themselves removed).
  for (i32 i = 0; d->kind == DK_CLIP && d->render >= 0 && i < d->renderCount; i++) { avm1Unload(e, e->ints[D(e, id)->render + i]); d = D(e, id); }
  d = D(e, id);
  if (d->kind == DK_CLIP && !d->pendingRemoval) eventDispatch(e, id, EV_UNLOAD, N_onunload);
  D(e, id)->removed = 1;
  e->pathEpoch++;
}
