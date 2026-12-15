// Deterministic browser clock and PCM sink for the unmodified Ruffle web audio mixer (Fancy Pants copy
// of dadnme_capture_clock.js). Ruffle mixes its original SWF sounds into ping-pong AudioBuffers; we
// copy those buffers and fire their completion callbacks on the same ideal clock as the frames.
// An argument-less `new Date` returns window.rlSeedClock (Ruffle seeds AVM1 random() from it), or, with
// window.rlPinDate false, rlSeedClock + rlClock like a browser clock. Games that compare Date with getTimer
// (NHN SecurityNumber speed-hack check in Struggling) need the running Date.
window.rlClock = 0;
window.rlRaf = new Map();
window.rlNextRaf = 1;
window.rlAudio = [];
window.rlSources = [];
window.rlContexts = [];
const epoch = window.rlSeedClock;
Object.defineProperty(performance, 'now', {value: () => window.rlClock});
{
  const RealDate = Date;
  class SeedDate extends RealDate {
    constructor(...a) { if (a.length) super(...a); else super(window.rlPinDate === false ? window.rlSeedClock + window.rlClock : window.rlSeedClock); }
    static now() { return epoch + window.rlClock; }
  }
  window.Date = SeedDate;
}
window.requestAnimationFrame = callback => {const id=rlNextRaf++;rlRaf.set(id,callback);return id;};
window.cancelAnimationFrame = id => rlRaf.delete(id);
function base64(bytes) {
  let s='';for(let i=0;i<bytes.length;i+=16384)s+=String.fromCharCode(...bytes.subarray(i,i+16384));
  return btoa(s);
}
class PcmContext {
  constructor(options={}) {this.sampleRate=options.sampleRate||44100;this.state='running';this.destination={};rlContexts.push(this);}
  get currentTime(){return rlClock/1000;}
  get baseLatency(){return 0;}
  resume(){this.state='running';return Promise.resolve();}
  suspend(){this.state='suspended';return Promise.resolve();}
  close(){this.state='closed';return Promise.resolve();}
  createBuffer(channels,length,sampleRate){return new AudioBuffer({numberOfChannels:channels,length,sampleRate});}
  createBufferSource(){
    const ctx=this;
    return {buffer:null,onended:null,dead:false,connect(){},disconnect(){},
      start(when=0){
        const b=this.buffer,pcm=new Float32Array(b.length*2),l=b.getChannelData(0),r=b.getChannelData(Math.min(1,b.numberOfChannels-1));
        for(let i=0;i<b.length;i++){pcm[2*i]=l[i];pcm[2*i+1]=r[i];}
        rlAudio.push({time:when,rate:b.sampleRate,pcm:base64(new Uint8Array(pcm.buffer))});
        this.end=when+b.duration;this.context=ctx;rlSources.push(this);
      },stop(){this.dead=true;}};
  }
}
window.AudioContext=PcmContext;
window.webkitAudioContext=PcmContext;
window.rlAdvance = function(ms) {
  const target=rlClock+ms;
  for(let guard=0;guard<10000;guard++){
    let first=null;
    for(const s of rlSources)if(!s.dead && s.context.state==='running' && s.end*1000<=target && (!first||s.end<first.end))first=s;
    if(!first)break;
    rlClock=Math.max(rlClock,first.end*1000);first.dead=true;if(first.onended)first.onended(new Event('ended'));
  }
  rlSources=rlSources.filter(s=>!s.dead);
  rlClock=target;
  const callbacks=[...rlRaf.values()];rlRaf.clear();for(const cb of callbacks)cb(rlClock);
};
window.rlCanvas = function(root=document) {
  for(const el of root.querySelectorAll('*')){
    if(el.tagName==='CANVAS')return el;
    if(el.shadowRoot){const c=rlCanvas(el.shadowRoot);if(c)return c;}
  }
  return null;
};
window.rlRead = function(capture=true) {
  const canvas=rlCanvas();
  const result={clock:rlClock,png:capture&&canvas?canvas.toDataURL('image/png').split(',')[1]:null,audio:rlAudio};
  rlAudio=[];return result;
};
