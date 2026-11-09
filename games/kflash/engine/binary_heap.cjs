'use strict';
// Rust std::collections::BinaryHeap (library/alloc/src/collections/binary_heap), as used by Ruffle's
// timer queue (core/src/timer.rs): a max-heap over `Ord`, with the std sift algorithms, so elements
// that compare equal come out in the same order as in Ruffle. `le(a, b)` is `a <= b` in that order.
class BinaryHeap {
  constructor(le) { this.data = []; this.le = le; }
  get length() { return this.data.length; }
  peek() { return this.data.length ? this.data[0] : undefined; }
  push(item) { const old = this.data.length; this.data.push(item); this.siftUp(0, old); }
  pop() {
    const d = this.data;
    if (!d.length) return undefined;
    let item = d.pop();
    if (d.length) { const top = d[0]; d[0] = item; item = top; this.siftDownToBottom(0); }
    return item;
  }
  // PeekMut after a mutation through DerefMut: sift_down(0) when dropped.
  fixTop() { if (this.data.length) this.siftDownRange(0, this.data.length); }
  // retain (keeps order of the survivors, then RebuildOnDrop -> rebuild_tail(first removed index)).
  retain(keep) {
    const d = this.data;
    let rebuildFrom = d.length, w = 0;
    for (let i = 0; i < d.length; i++) {
      if (keep(d[i])) d[w++] = d[i];
      else if (i < rebuildFrom) rebuildFrom = i;
    }
    d.length = w;
    this.rebuildTail(rebuildFrom);
  }
  rebuildTail(start) {
    const len = this.data.length;
    if (start === len) return;
    const tail = len - start;
    const log2 = x => 31 - Math.clz32(x);
    let rebuild;
    if (start < tail) rebuild = true;
    else if (len <= 2048) rebuild = 2 * len < tail * log2(start);
    else rebuild = 2 * len < tail * 11;
    if (rebuild) { for (let n = Math.floor(len / 2); n > 0;) { n--; this.siftDownRange(n, len); } }
    else for (let i = start; i < len; i++) this.siftUp(0, i);
  }
  siftUp(start, pos) {
    const d = this.data, el = d[pos];
    while (pos > start) {
      const parent = (pos - 1) >> 1;
      if (this.le(el, d[parent])) break;
      d[pos] = d[parent]; pos = parent;
    }
    d[pos] = el;
    return pos;
  }
  siftDownRange(pos, end) {
    const d = this.data, el = d[pos], le = this.le;
    let child = 2 * pos + 1;
    while (child <= Math.max(end - 2, 0) && end >= 2) {
      if (le(d[child], d[child + 1])) child += 1;
      if (le(d[child], el)) { d[pos] = el; return pos; }   // hole.element() >= child
      d[pos] = d[child]; pos = child; child = 2 * pos + 1;
    }
    if (child === end - 1 && !le(d[child], el)) { d[pos] = d[child]; pos = child; }   // element < child
    d[pos] = el;
    return pos;
  }
  siftDownToBottom(pos) {
    const d = this.data, end = d.length, start = pos, el = d[pos];
    let child = 2 * pos + 1;
    while (child <= Math.max(end - 2, 0) && end >= 2) {
      if (this.le(d[child], d[child + 1])) child += 1;
      d[pos] = d[child]; pos = child; child = 2 * pos + 1;
    }
    if (child === end - 1) { d[pos] = d[child]; pos = child; }
    d[pos] = el;
    this.siftUp(start, pos);
  }
}
module.exports = { BinaryHeap };
