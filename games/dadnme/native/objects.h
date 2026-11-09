// Arena allocation, AVM1 objects/properties (case-insensitive keys), scopes, clip references.
#pragma once
#include "engine.h"

#define DONT_ENUM 1
#define DONT_DELETE 2
#define READ_ONLY 4

HD i32 newObj(Env *e, i32 proto, i32 kind) {
  i32 id;
  if (e->freeObj >= 0) { id = e->freeObj; e->freeObj = e->objs[id].a; }
  else { if (e->nObjs >= e->cap.objs) { fail(e, 3, e->nObjs); return 0; } id = e->nObjs++; }
  Obj *o = &e->objs[id];
  o->proto = proto; o->kind = kind; o->a = o->b = o->c = o->d = -1; o->firstProp = -1; o->mark = 0; o->num = 0;
  e->liveObjs++;
  return id;
}
HDI u32 propSlot(i32 owner, i32 key, i32 mask) {
  u32 h = (u32)owner * 0x9E3779B1u ^ ((u32)key * 0x85EBCA77u);
  h ^= h >> 15;
  return h & (u32)mask;
}
HD i32 findProp(Env *e, i32 owner, i32 lkey) {
  i32 mask = e->cap.propHash - 1;
  for (u32 i = propSlot(owner, lkey, mask), n = 0; n <= (u32)mask; i = (i + 1) & mask, n++) {
    i32 p = e->propHash[i];
    if (p == -1) return -1;
    if (p >= 0 && e->props[p].owner == owner && e->props[p].key == lkey) return p;
  }
  return -1;
}
HD i32 addProp(Env *e, i32 owner, i32 lkey, i32 name, V value, i32 attrs) {
  i32 id;
  if (e->freeProp >= 0) { id = e->freeProp; e->freeProp = e->props[id].next; }
  else { if (e->nProps >= e->cap.props) { fail(e, 4, e->nProps); return 0; } id = e->nProps++; }
  Prop *p = &e->props[id];
  p->owner = owner; p->key = lkey; p->name = name; p->attrs = attrs; p->value = value;
  // Ordered per-object list (insertion order) for GC and init-object copies.
  p->next = -1;
  Obj *o = &e->objs[owner];
  if (o->firstProp < 0) o->firstProp = id;
  else { i32 q = o->firstProp; while (e->props[q].next >= 0) q = e->props[q].next; e->props[q].next = id; }
  i32 mask = e->cap.propHash - 1;
  for (u32 i = propSlot(owner, lkey, mask);; i = (i + 1) & mask) {
    if (e->propHash[i] < 0) { if (e->propHash[i] == -2) e->propsSinceGc--; e->propHash[i] = id; break; }
  }
  e->liveProps++;
  return id;
}
HD void defineValue(Env *e, i32 owner, i32 name, V value, i32 attrs) {
  i32 lk = lowerOf(e, name);
  i32 p = findProp(e, owner, lk);
  if (p >= 0) { e->props[p].value = value; e->props[p].attrs = attrs; }
  else addProp(e, owner, lk, name, value, attrs);
}
// Removes every property of `owner` (eager release of dead activation locals).
HD void dropProps(Env *e, i32 owner) {
  i32 mask = e->cap.propHash - 1;
  for (i32 p = e->objs[owner].firstProp; p >= 0;) {
    i32 next = e->props[p].next;
    for (u32 i = propSlot(owner, e->props[p].key, mask);; i = (i + 1) & mask) {
      if (e->propHash[i] == p) { e->propHash[i] = -2; e->propsSinceGc++; break; }
      if (e->propHash[i] == -1) break;
    }
    e->props[p].owner = -1; e->props[p].next = e->freeProp; e->freeProp = p; e->liveProps--;
    p = next;
  }
  e->objs[owner].firstProp = -1;
}
HD void freeObj(Env *e, i32 id) {
  dropProps(e, id);
  e->objs[id].kind = K_FREE; e->objs[id].a = e->freeObj; e->freeObj = id; e->liveObjs--;
}

HD i32 newScope(Env *e, i32 parent, i32 cls, i32 values) {
  i32 id;
  if (e->freeScope >= 0) { id = e->freeScope; e->freeScope = e->scopes[id].parent; }
  else { if (e->nScopes >= e->cap.scopes) { fail(e, 5, e->nScopes); return 0; } id = e->nScopes++; }
  Scope *s = &e->scopes[id];
  s->parent = parent; s->cls = cls; s->values = values; s->mark = 0;
  e->liveScopes++;
  return id;
}
HD void freeScope(Env *e, i32 id) { e->scopes[id].cls = -1; e->scopes[id].parent = e->freeScope; e->freeScope = id; e->liveScopes--; }

HD i32 newRef(Env *e, i32 path, i32 cached) {
  i32 id;
  if (e->freeRef >= 0) { id = e->freeRef; e->freeRef = e->refs[id].next; }
  else { if (e->nRefs >= e->cap.refs) { fail(e, 6, e->nRefs); return 0; } id = e->nRefs++; }
  Ref *r = &e->refs[id];
  r->path = path; r->cached = cached; r->mark = 0; r->next = -2;
  e->liveRefs++;
  return id;
}

// Child list storage: power-of-two blocks in the int arena with per-size free lists.
HD i32 allocInts(Env *e, i32 capacity, i32 *cls) {
  i32 c = 0; while ((4 << c) < capacity) c++;
  *cls = c;
  i32 size = 4 << c;
  if (e->intFree[c] >= 0) { i32 off = e->intFree[c]; e->intFree[c] = e->ints[off]; return off; }
  if (e->nInts + size > e->cap.ints) { fail(e, 7, e->nInts); return 0; }
  i32 off = e->nInts; e->nInts += size;
  return off;
}
HD void freeInts(Env *e, i32 off, i32 capacity) {
  if (off < 0) return;
  i32 c = 0; while ((4 << c) < capacity) c++;
  e->ints[off] = e->intFree[c]; e->intFree[c] = off;
}
