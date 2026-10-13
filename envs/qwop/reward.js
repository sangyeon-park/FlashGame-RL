// EDIT HERE: native progress/completion_time reward, shared by all runtimes.
// Shared reward calculation; game state, contacts and success rules are unchanged.
globalThis.qwopFrameReward = function(previous,current,ended,success,deathReward,options={},frame=0,truncated=false) {
  if(options.mode==='completion_time') {
    const horizon=options.horizon_frames;
    if(!Number.isInteger(horizon)||horizon<1||frame<1||frame>horizon)
      throw Error('Invalid finite-task horizon/frame');
    const terminal=ended||truncated;
    const phi=d=>(options.potential_scale ?? .1)*Math.max(0,Math.min(d/100,1));
    // All failures have total base return -1, regardless of failure time.
    const remainingCost=terminal ? (ended&&success ? 1 : -(horizon-frame)/horizon) : 0;
    return -1/horizon+remainingCost+(terminal ? 0 : phi(current))-phi(previous);
  }
  const cap=options.progress_cap ?? null;
  const start=cap===null ? previous : Math.min(previous,cap);
  const finish=cap===null ? current : Math.min(current,cap);
  return finish-start-(options.time_penalty ?? .01)+
    (ended ? (success ? (options.success_reward ?? 20) : deathReward) : 0);
};
if(typeof module!=='undefined')module.exports=globalThis.qwopFrameReward;
