// Synchronize all shards before the policy receives the next 128-world batch.
globalThis.qwopPool = [];
let qwopRequestId = 0;
globalThis.qwopPoolInit = async function(source, count, workerCount, limit, penalty, rewardOptions={}) {
  globalThis.obs = new Float32Array(count*288);
  globalThis.metrics = new Float64Array(count*9);
  globalThis.finalObs = new Float32Array(count*288);
  const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
  let offset = 0;
  try {
    for (let i=0;i<workerCount;i++) {
      const size = Math.floor(count/workerCount) + (i<count%workerCount ? 1 : 0);
      const shard = {worker:new Worker(url), offset, size, pending:new Map()};
      offset += size;
      shard.worker.onmessage = ({data:reply}) => {
        const pending = shard.pending.get(reply.id);
        if (!pending) return;
        shard.pending.delete(reply.id);
        clearTimeout(pending.timer);
        if (reply.error) pending.reject(Error(reply.error)); else pending.resolve(reply);
      };
      shard.worker.onerror = event => {
        for (const pending of shard.pending.values()) {
          clearTimeout(pending.timer);
          pending.reject(Error(event.message || 'QWOP worker failed'));
        }
        shard.pending.clear();
      };
      qwopPool.push(shard);
    }
    const replies = await Promise.all(qwopPool.map(shard => qwopPoolRequest(shard,
      {command:'init',count:shard.size,limit,penalty,rewardOptions})));
    qwopPoolMerge(replies);
    return qwopPack(false);
  } catch(error) {
    qwopPoolClose();
    throw error;
  } finally {
    URL.revokeObjectURL(url);
  }
};
function qwopPoolRequest(shard, command) {
  const id = ++qwopRequestId;
  return new Promise((resolve,reject) => {
    const timer = setTimeout(() => {
      shard.pending.delete(id);
      reject(Error('QWOP worker response timed out'));
    }, 55000);
    shard.pending.set(id,{resolve,reject,timer});
    shard.worker.postMessage({...command,id});
  });
}
function qwopPoolMerge(replies) {
  let includeFinal = false;
  for (let i=0;i<qwopPool.length;i++) {
    const shard = qwopPool[i], reply = replies[i];
    const bytes = new Uint8Array(reply.packet);
    const obsBytes = shard.size*288*4, metricBytes = shard.size*9*8;
    if (bytes.byteLength !== obsBytes+metricBytes+(reply.includeFinal?obsBytes:0))
      throw Error('Invalid QWOP worker batch');
    new Uint8Array(obs.buffer).set(bytes.subarray(0,obsBytes),shard.offset*288*4);
    new Uint8Array(metrics.buffer).set(bytes.subarray(obsBytes,obsBytes+metricBytes),shard.offset*9*8);
    if (reply.includeFinal) {
      includeFinal = true;
      new Uint8Array(finalObs.buffer).set(bytes.subarray(obsBytes+metricBytes),shard.offset*288*4);
    }
  }
  return includeFinal;
}
globalThis.qwopPoolStep = async function(values, activeMask=null) {
  if (!qwopPool.length) throw Error('QWOP worker pool is closed');
  const replies = await Promise.all(qwopPool.map(shard => qwopPoolRequest(shard,
    {command:'step',actions:values.slice(shard.offset,shard.offset+shard.size),
     activeMask:activeMask?activeMask.slice(shard.offset,shard.offset+shard.size):null})));
  return qwopPack(qwopPoolMerge(replies));
};
globalThis.qwopPoolReset = async function() {
  if (!qwopPool.length) throw Error('QWOP worker pool is closed');
  // qwopReset retains cached terminal rows and metrics, matching the serial adapter.
  const replies = await Promise.all(qwopPool.map(shard => qwopPoolRequest(shard,{command:'reset'})));
  qwopPoolMerge(replies);
  return qwopPack(false);
};
globalThis.qwopPoolSetAutoreset = async function(enabled) {
  await Promise.all(qwopPool.map(shard => qwopPoolRequest(shard,{command:'autoreset',enabled})));
  return true;
};
globalThis.qwopPoolClose = function() {
  for (const shard of qwopPool) {
    shard.worker.terminate();
    for (const pending of shard.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(Error('QWOP worker pool closed'));
    }
    shard.pending.clear();
  }
  qwopPool.length = 0;
};
