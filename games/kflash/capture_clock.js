// Deterministic browser clock, PCM sink, FSCommand line sink and synthetic mouse for the unmodified
// Ruffle web player (generalised from tools/benchmark/fancypants_capture_clock.js).
// - performance.now / requestAnimationFrame run on window.rlClock, advanced only by rlAdvance(ms).
// - An argument-less `new Date` returns window.rlSeedClock (Ruffle seeds AVM1 random() from it), or,
//   with window.rlPinDate false, rlSeedClock + rlClock like a browser clock (Date.now() always is).
// - Ruffle mixes its original SWF sounds into AudioBuffers; we copy them (rlRead) on the same clock.
// - rlMouse(type, x, y) dispatches a synchronous primary-pointer event on Ruffle's canvas at stage
//   pixel (x, y); the page shows the stage at 1:1 so offsetX/offsetY are stage pixels.
window.rlSeedClock = window.rlSeedClock || 1700000000000;
window.rlClock = 0;
window.rlRaf = new Map();
window.rlNextRaf = 1;
window.rlAudio = [];
window.rlSources = [];
window.rlContexts = [];
window.rlLines = [];
window.rlOther = [];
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
        if(window.rlCaptureAudio)rlAudio.push({time:when,rate:b.sampleRate,pcm:base64(new Uint8Array(pcm.buffer))});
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
window.rlButtons = 0;
window.rlMouse = function(type, x, y) {
  const canvas = rlCanvas();
  const r = canvas.getBoundingClientRect();
  const down = type === 'down', up = type === 'up';
  if (down) rlButtons = 1; else if (up) rlButtons = 0;
  const init = {bubbles: true, cancelable: true, composed: true, clientX: r.left + x, clientY: r.top + y, screenX: r.left + x, screenY: r.top + y,
    pointerId: 1, pointerType: 'mouse', isPrimary: true, button: down || up ? 0 : -1, buttons: rlButtons, view: window};
  canvas.dispatchEvent(new PointerEvent(type === 'move' ? 'pointermove' : type === 'down' ? 'pointerdown' : 'pointerup', init));
};
// rlKey('keydown'|'keyup', flashKeyCode): a synchronous keyboard event on the player element, where
// Ruffle web listens (it dispatches its own virtual-keyboard events there too).
const RL_KEYS = {37: ['ArrowLeft', 'ArrowLeft'], 38: ['ArrowUp', 'ArrowUp'], 39: ['ArrowRight', 'ArrowRight'], 40: ['ArrowDown', 'ArrowDown'],
  32: [' ', 'Space'], 13: ['Enter', 'Enter'], 16: ['Shift', 'ShiftLeft'], 17: ['Control', 'ControlLeft']};
window.rlKey = function(type, keyCode) {
  const [key, code] = RL_KEYS[keyCode] || [String.fromCharCode(keyCode).toLowerCase(), 'Key' + String.fromCharCode(keyCode)];
  const target = window.player;
  target.dispatchEvent(new KeyboardEvent(type, {key, code, keyCode, which: keyCode, bubbles: true, cancelable: true, composed: true}));
};
window.rlRead = function(capture=true) {
  const canvas=rlCanvas();
  const result={clock:rlClock,png:capture&&canvas?canvas.toDataURL('image/png').split(',')[1]:null,audio:rlAudio};
  rlAudio=[];return result;
};
