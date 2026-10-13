// Each worker owns independent original Box2D worlds and local adapter arrays.
globalThis.onmessage = ({data: message}) => {
  try {
    if (message.command === 'init') {
      qwopInit(message.count, message.limit, message.penalty, message.rewardOptions);
    } else if (message.command === 'reset') {
      qwopReset();
    } else if (message.command === 'autoreset') {
      globalThis.qwopAutoReset = message.enabled;
    } else if (message.command === 'step') {
      actions.set(message.actions);
      qwopStep(message.activeMask || null);
    } else {
      throw Error('Unknown QWOP worker command');
    }
    const includeFinal = message.command === 'step' &&
      games.some((g,i) => !!metrics[i*9+1] || !!metrics[i*9+2]);
    const packet = new Uint8Array(obs.byteLength + metrics.byteLength +
                                 (includeFinal ? finalObs.byteLength : 0));
    let offset = 0;
    for (const array of includeFinal ? [obs,metrics,finalObs] : [obs,metrics]) {
      packet.set(new Uint8Array(array.buffer), offset);
      offset += array.byteLength;
    }
    // Transfer a snapshot; never detach the arrays owned by the game engine.
    postMessage({id:message.id, includeFinal, packet:packet.buffer}, [packet.buffer]);
  } catch (error) {
    postMessage({id:message.id, error:String(error.stack || error)});
  }
};
