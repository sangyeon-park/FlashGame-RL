// Environment memory layout, player start, frame loop and mark/sweep GC (player.cjs runFrame/runActions).
#pragma once
#include "runtime.h"

HD u64 alignUp(u64 x) { return (x + 15) & ~(u64)15; }
HD u64 envLayout(Caps c, Env *e, u8 *base) {
  u64 off = alignUp(sizeof(Env));
#define CARVE(field, type, count) do { if (e) e->field = (type *)(base + off); off = alignUp(off + (u64)sizeof(type) * (u64)(count)); } while (0)
  CARVE(objs, Obj, c.objs); CARVE(props, Prop, c.props); CARVE(propHash, i32, c.propHash);
  CARVE(scopes, Scope, c.scopes); CARVE(refs, Ref, c.refs); CARVE(dobjs, DObj, c.dobjs); CARVE(ints, i32, c.ints);
  CARVE(dstrOff, i32, c.dstrs); CARVE(dstrLen, i32, c.dstrs); CARVE(dstrLower, i32, c.dstrs); CARVE(dstrHash, i32, c.dstrHash);
  CARVE(dstrBytes, u8, c.dstrBytes); CARVE(stack, V, c.stack);
  CARVE(queue[0], QA, c.queue); CARVE(queue[1], QA, c.queue); CARVE(queue[2], QA, c.queue);
  CARVE(regStack, V, c.regs);
  CARVE(scratch, u8, 1<<20);
#undef CARVE
  return off;
}
HD void envInit(Env *e, const Prog *p, Caps c, u32 seed, char *traceBuf, i32 traceCap) {
  u8 *base = (u8 *)e;
  // clear the header, then bind arrays
  for (unsigned i = 0; i < sizeof(Env); i++) base[i] = 0;
  e->P = p; e->cap = c;
  envLayout(c, e, base);
  e->freeObj = e->freeProp = e->freeScope = e->freeRef = e->freeDobj = -1;
  for (i32 i = 0; i < 16; i++) e->intFree[i] = -1;
  for (i32 i = 0; i < c.propHash; i++) e->propHash[i] = -1;
  for (i32 i = 0; i < c.dstrHash; i++) e->dstrHash[i] = -1;
  e->constantPool = -1;
  e->quality = 2;
  e->rngU = seed ? seed : 1;
  e->execHead = -1;
  e->traceBuf = traceBuf; e->traceCap = traceCap;
  e->current = 0;
  installGlobals(e);
  i32 root = newDobj(e, DK_CLIP, -1);
  DObj *r = D(e, root);
  r->sprite = p->rootSprite; r->isLevel = 1; r->parent = -1; r->depth = 0;
  setName(e, root, N_EMPTY);
  e->root = root;
  r = D(e, root);
  r->postInstantiated = 1;
  addToExecList(e, root);
  i32 o = newObj(e, e->pMovieClip, K_CLIP); e->objs[o].a = root; D(e, root)->obj = o;
}

HD void runAction(Env *e, i32 clip, i32 block) {
  if (block < 0) return;
  i32 clipObj = objectOf(e, clip);
  Act a;
  a.caller = (Act *)e->current; a.escaped = false; a.scopeMark = 0;
  a.scope = newScope(e, e->globalScope, SC_TARGET, clipObj);
  i32 entry = a.scope;
  a.pool = e->constantPool; a.baseClip = clip; a.targetClip = clip; a.thisV = vobj(clipObj); a.callee = -1; a.regCount = -1; a.regBase = 0;
  runBlock(e, &a, block);
  if (!a.escaped) freeScope(e, entry);
}
HD void runMethod(Env *e, i32 clip, i32 obj, i32 name) {
  Act a;
  a.caller = (Act *)e->current; a.escaped = false; a.scopeMark = 0;
  a.scope = e->globalScope; a.pool = e->constantPool; a.baseClip = clip; a.targetClip = clip; a.thisV = V_UNDEF;
  a.callee = -1; a.regCount = -1; a.regBase = 0;
  void *prev = e->current;
  e->current = &a;
  callMethod(e, obj, name, 0, 0);
  e->current = prev;
}
HD void removePending(Env *e, i32 id, i32 *out, i32 *n, i32 cap) {
  DObj *d = D(e, id);
  for (i32 i = 0; d->render >= 0 && i < d->renderCount; i++) {
    i32 c = e->ints[D(e, id)->render + i];
    if (D(e, c)->pendingRemoval) { if (*n < cap) out[(*n)++] = c; else fail(e, 21, *n); }
    else removePending(e, c, out, n, cap);
    d = D(e, id);
  }
}
HD void runActions(Env *e) {
  for (;;) {
    QA item; bool have = false;
    for (int i = 0; i < 3; i++) if (e->qHead[i] < e->qTail[i]) { item = e->queue[i][e->qHead[i]++]; have = true; break; }
    if (!have) { for (int i = 0; i < 3; i++) e->qHead[i] = e->qTail[i] = 0; break; }
    if (e->error) continue;
    DObj *c = D(e, item.clip);
    if (!item.isUnload && (c->removed || c->pendingRemoval)) continue;
    switch (item.type) {
      case QA_NORMAL: case QA_INIT: runAction(e, item.clip, item.block); break;
      case QA_CONSTRUCT: {
        const i32 *ca = e->P->sec[S_CLIPACTIONS];
        for (i32 i = 0; i < D(e, item.clip)->clipActionsCount; i++) {
          const i32 *h = ca + (D(e, item.clip)->clipActionsFirst + i) * 3;
          if (h[0] & EV_CONSTRUCT) runAction(e, item.clip, h[2]);
        }
        break;
      }
      case QA_METHOD: runMethod(e, item.clip, item.obj, item.name); break;
    }
  }
}

// ------------------------------------------------------------------------------------------- GC
HD void gcCollect(Env *e);
HD bool gcNeeded(Env *e) {
  Caps c = e->cap;
  return e->liveObjs * 10 > c.objs * 6 || e->liveProps * 10 > c.props * 6 || e->liveScopes * 10 > c.scopes * 6 ||
         e->liveRefs * 10 > c.refs * 6 || e->liveDobjs * 10 > c.dobjs * 6 || (e->liveProps + e->propsSinceGc) * 10 > c.propHash * 6;
}
HD void runFrame(Env *e) {
  i32 out[256]; i32 n = 0;
  removePending(e, e->root, out, &n, 256);
  for (i32 i = 0; i < n; i++) {
    i32 c = out[i], p = D(e, c)->parent;
    if (p >= 0 && isClip(e, p)) { removeChildDirectly(e, p, c); updatePendingRemovals(e, p); }
  }
  i32 prev = -1;
  for (i32 clip = e->execHead; clip >= 0 && !e->error;) {
    i32 next = D(e, clip)->nextExec;
    if (D(e, clip)->removed) {
      if (prev >= 0) D(e, prev)->nextExec = next; else e->execHead = next;
      D(e, clip)->nextExec = -1; D(e, clip)->inExecList = 0;
    } else { runFrameAvm1(e, clip); prev = clip; }
    clip = next;
  }
  e->sp = 0;
  for (int i = 0; i < 4; i++) e->registers[i] = V_UNDEF;
  runActions(e);
  e->frameCount++;
  if (gcNeeded(e)) gcCollect(e);
}

// Mark from the display tree, exec list, globals and the operand stack; refs hold their clip weakly.
#define MARK_OBJ 1
#define MARK_SCOPE 2
#define MARK_DOBJ 3
#define MARK_REF 4
struct MarkStack { i32 *items; i32 n, cap; };
HDI void markPush(Env *e, MarkStack *m, i32 kind, i32 id) {
  if (id < 0) return;
  bool fresh;
  switch (kind) {
    case MARK_OBJ: fresh = !e->objs[id].mark; e->objs[id].mark = 1; break;
    case MARK_SCOPE: fresh = !e->scopes[id].mark; e->scopes[id].mark = 1; break;
    case MARK_DOBJ: fresh = !e->dobjs[id].mark; e->dobjs[id].mark = 1; break;
    default: fresh = !e->refs[id].mark; e->refs[id].mark = 1; break;
  }
  if (!fresh) return;
  if (m->n + 2 > m->cap) { fail(e, 22, m->n); return; }
  m->items[m->n++] = kind; m->items[m->n++] = id;
}
HDI void markValue(Env *e, MarkStack *m, V v) {
  if (VTAG(v) == T_OBJ) markPush(e, m, MARK_OBJ, VID(v));
  else if (VTAG(v) == T_REF) markPush(e, m, MARK_REF, VID(v));
}
HD void gcCollect(Env *e) {
  for (i32 i = 0; i < e->nObjs; i++) e->objs[i].mark = 0;
  for (i32 i = 0; i < e->nScopes; i++) e->scopes[i].mark = 0;
  for (i32 i = 0; i < e->nDobjs; i++) e->dobjs[i].mark = 0;
  for (i32 i = 0; i < e->nRefs; i++) e->refs[i].mark = 0;
  // The mark stack lives in the (now unused) register stack.
  MarkStack m; m.items = (i32 *)e->regStack; m.n = 0; m.cap = e->cap.regs * 2;
  markPush(e, &m, MARK_OBJ, e->globals);
  markPush(e, &m, MARK_SCOPE, e->globalScope);
  i32 protos[9] = {e->pObject, e->pFunction, e->pArray, e->pNumber, e->pString, e->pBoolean, e->pMovieClip, e->pSound, e->pColor};
  for (int i = 0; i < 9; i++) markPush(e, &m, MARK_OBJ, protos[i]);
  markPush(e, &m, MARK_DOBJ, e->root);
  for (i32 c = e->execHead; c >= 0; c = D(e, c)->nextExec) markPush(e, &m, MARK_DOBJ, c);
  for (i32 i = 0; i < e->sp; i++) markValue(e, &m, e->stack[i]);
  for (int i = 0; i < 4; i++) markValue(e, &m, e->registers[i]);
  while (m.n > 0 && !e->error) {
    i32 id = m.items[--m.n], kind = m.items[--m.n];
    if (kind == MARK_OBJ) {
      Obj *o = &e->objs[id];
      markPush(e, &m, MARK_OBJ, o->proto);
      for (i32 p = o->firstProp; p >= 0; p = e->props[p].next) markValue(e, &m, e->props[p].value);
      o = &e->objs[id];
      if (o->kind == K_CLIP || o->kind == K_EDITTEXT || o->kind == K_BUTTON) markPush(e, &m, MARK_DOBJ, o->a);
      if (o->kind == K_FUNC) { markPush(e, &m, MARK_SCOPE, o->b); if (o->d <= 0) markPush(e, &m, MARK_REF, (i32)o->num); }
    } else if (kind == MARK_SCOPE) {
      markPush(e, &m, MARK_OBJ, e->scopes[id].values);
      markPush(e, &m, MARK_SCOPE, e->scopes[id].parent);
    } else if (kind == MARK_DOBJ) {
      DObj *d = D(e, id);
      markPush(e, &m, MARK_OBJ, d->obj);
      markPush(e, &m, MARK_DOBJ, d->parent);
      markPush(e, &m, MARK_REF, d->ref);
      for (i32 i = 0; d->render >= 0 && i < d->renderCount; i++) markPush(e, &m, MARK_DOBJ, e->ints[d->render + i]);
      for (i32 i = 0; d->depthArr >= 0 && i < d->depthCount; i++) markPush(e, &m, MARK_DOBJ, e->ints[d->depthArr + 2 * i + 1]);
    }
  }
  // weak clip cache: an unreachable clip object behaves as removed (path lookup)
  for (i32 i = 0; i < e->nRefs; i++) if (e->refs[i].mark && e->refs[i].cached >= 0 && !e->objs[e->refs[i].cached].mark) e->refs[i].cached = -1;
  for (i32 i = 0; i < e->nObjs; i++) if (e->objs[i].kind != K_FREE && !e->objs[i].mark) {
    // release props without touching the hash (rebuilt below)
    for (i32 p = e->objs[i].firstProp; p >= 0;) { i32 nx = e->props[p].next; e->props[p].owner = -1; e->props[p].next = e->freeProp; e->freeProp = p; e->liveProps--; p = nx; }
    e->objs[i].firstProp = -1;
    e->objs[i].kind = K_FREE; e->objs[i].a = e->freeObj; e->freeObj = i; e->liveObjs--;
  }
  for (i32 i = 0; i < e->nScopes; i++) if (e->scopes[i].cls >= 0 && !e->scopes[i].mark) freeScope(e, i);
  for (i32 i = 0; i < e->nRefs; i++) if (e->refs[i].next == -2 && !e->refs[i].mark) { e->refs[i].next = e->freeRef; e->freeRef = i; e->liveRefs--; }
  for (i32 i = 0; i < e->nDobjs; i++) {
    DObj *d = D(e, i);
    if (d->kind != DK_FREE && !d->mark) {
      freeInts(e, d->render, d->renderCap); freeInts(e, d->depthArr, d->depthCap * 2);
      d->kind = DK_FREE; d->freeNext = e->freeDobj; e->freeDobj = i; e->liveDobjs--;
    }
  }
  for (i32 i = 0; i < e->cap.propHash; i++) e->propHash[i] = -1;
  e->propsSinceGc = 0;  // tombstone count
  i32 mask = e->cap.propHash - 1;
  for (i32 i = 0; i < e->nProps; i++) if (e->props[i].owner >= 0) {
    for (u32 h = propSlot(e->props[i].owner, e->props[i].key, mask);; h = (h + 1) & mask) if (e->propHash[h] < 0) { e->propHash[h] = i; break; }
  }
}
