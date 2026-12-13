"""Record native QWOP rendering and audio, controlled by live model inference.

Rendering/audio stay native. Default protocol: hold O until native death, then
press R and begin live model control. The complete sequence is recorded. Each
model-controlled update consumes a fresh prediction and is captured after render.
"""
import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from playwright.sync_api import sync_playwright

from envs.qwop.html import state as qwop_state
from games.qwop.html.runtimes import adapter_source
from models.mlp import build_model
from runtime.paths import resource_path
from training.checkpoints import checkpoint_env_config


AUDIO_TAP = r"""
(() => {
  globalThis.recordAudioContexts=[];
  const connect=AudioNode.prototype.connect;
  AudioNode.prototype.connect=function(destination,...args){
    const result=connect.call(this,destination,...args);
    const ctx=this.context;
    if(destination===ctx.destination&&ctx.__recordDestination){
      connect.call(this,ctx.__recordDestination);
      const analyser=ctx.createAnalyser();analyser.fftSize=2048;
      connect.call(this,analyser);ctx.__recordAnalysers.push(analyser);
    }
    return result;
  };
  for(const name of ['AudioContext','webkitAudioContext']){
    const Native=window[name];if(!Native)continue;
    window[name]=new Proxy(Native,{construct(target,args){
      const ctx=Reflect.construct(target,args);
      ctx.__recordDestination=ctx.createMediaStreamDestination();
      ctx.__recordAnalysers=[];recordAudioContexts.push(ctx);return ctx;
    }});
  }
})();
"""


CONTROLLER = r"""
async options => {
  const g=app._game;globalThis.recordGame=g;
  const PARTS=options.parts, JOINTS=options.joints;
  const refreshBodies=()=>{
    g.fastBodies=PARTS.map(n=>g[n]._components.get('physicsBody').body);
    g.fastJoints=JOINTS.map(n=>g[n]);
  };
  refreshBodies();
  globalThis.recordState={frame:0,rows:[],missed:[],prediction:null,pending:false,
    capturedPhysicsFrames:0,recordedFrames:[],inferenceRows:[],audioRmsMax:0,done:false,errors:[],armed:false,
    phase:options.protocol==='o-death-reset'?'warmup':'model',modelFrames:0,nativeResetFrames:0,uncontrolledResetFrames:0,
    warmupFrames:0,warmupRows:[],warmupCapturedFrames:0,
    preparationFrames:0,preparationRows:[],preparationCapturedFrames:0};
  const S=recordState;
  const snapshot=()=>{
    const all=new Float32Array(288);
    qwopObserve(g,all,0,S.frame,7500,PARTS,g.fastBodies,g.fastJoints);
    return {obs:options.indices.map(i=>all[i]),frame:S.frame,
      distance:g.fastBodies[0].getPosition().x/10,score:g.score,scoreTime:g.scoreTime,
      landed:!!g.jumpLanded,ended:!!g.gameEnded,fallen:!!g.fallen};
  };
  const infer=async()=>{
    S.pending=true;const state=snapshot();
    try{
      const response=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({frame:state.frame,obs:state.obs})});
      if(!response.ok)throw Error('Inference HTTP '+response.status);
      const prediction=await response.json();
      if(prediction.frame!==S.frame)throw Error('Stale model output');
      S.prediction=prediction;
    }catch(e){S.errors.push(String(e));}finally{S.pending=false;}
  };
  const layers=options.layers.map(l=>l.kind==='linear'?{...l,weight:l.weight.map(r=>Float32Array.from(r))}:l);
  const predict=obs=>{
    let v=Float32Array.from(obs);
    for(const l of layers){
      if(l.kind==='linear'){
        const y=new Float32Array(l.bias.length);
        for(let j=0;j<y.length;j++){let z=l.bias[j];const w=l.weight[j];for(let k=0;k<v.length;k++)z+=w[k]*v[k];y[j]=z;}v=y;
      }else if(l.kind==='norm'){
        let mean=0;for(const x of v)mean+=x;mean/=v.length;
        let variance=0;for(const x of v)variance+=(x-mean)*(x-mean);variance/=v.length;
        v=Float32Array.from(v,(x,j)=>(x-mean)/Math.sqrt(variance+l.eps)*l.weight[j]+l.bias[j]);
      }else v=Float32Array.from(v,x=>Math.max(0,x));
    }
    return Array.from(v);
  };
  const canvas=document.querySelector('canvas');
  if(canvas.width!==640||canvas.height!==400)throw Error('Unexpected original canvas dimensions');
  const ctx=recordAudioContexts.find(c=>c.__recordAnalysers.length);
  if(!ctx)throw Error('Native game WebAudio output was not found');
  await ctx.resume();
  const stream=canvas.captureStream(0);const track=stream.getVideoTracks()[0];
  stream.addTrack(ctx.__recordDestination.stream.getAudioTracks()[0]);
  const formats=['video/mp4;codecs="avc1.42E01E,mp4a.40.2"','video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus'];
  const mime=formats.find(f=>MediaRecorder.isTypeSupported(f));
  if(!mime)throw Error('No audiovisual recording codec supported');
  const chunks=[];
  const recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:4000000,audioBitsPerSecond:128000});
  recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
  recorder.onerror=e=>S.errors.push(String(e.error));
  const stopped=new Promise(resolve=>recorder.onstop=resolve);
  S.media={mime,videoTracks:stream.getVideoTracks().length,audioTracks:stream.getAudioTracks().length,
           audioSampleRate:ctx.sampleRate,initialMute:g.mute};
  const originalUpdate=globalThis.recordOriginalUpdate||registry.Main.prototype.update;
  const originalPost=g.onpostrender;
  let captureAfterUpdate=false;
  registry.Main.prototype.update=function(dt){
    if(!S.armed&&options.startMode==='before-first-update')return;
    if(this===g&&S.done)return;
    if(this===g&&S.restartRequested){
      // Dispatch the real R callback at the update boundary. Its synchronous
      // reset update is this frame's physics step, followed by native rendering.
      S.restartRequested=false;nativeInputUp.call(g,'reset');return;
    }
    // A two-reset recording shows one preparatory reset transition, then waits
    // for the second real R key release. This is outside the model episode.
    if(this===g&&S.phase==='restart-ready')return;
    if(this!==g||!this.firstClick||this.gameEnded)return originalUpdate.call(this,dt);
    if(S.phase==='warmup'){
      // O is held through the real keyboard input path, without model control.
      originalUpdate.call(this,dt);S.warmupFrames++;
      const state=snapshot();delete state.obs;
      const mask=[...'QWOP'].reduce((value,key,i)=>value|((+g[key+'Down'])<<i),0);
      S.warmupRows.push({...state,frame:S.warmupFrames,mask,dt});
      captureAfterUpdate='warmup';
      if(g.gameEnded){S.phase='warmup-ended';S.warmupEnd=state;}
      return;
    }
    const insideNativeReset=S.phase==='native-reset';
    if(insideNativeReset){
      refreshBodies();S.nativeResetFrames++;
      if(S.nativeResetFrames<options.resetCount){
        originalUpdate.call(this,dt);S.preparationFrames++;
        const state=snapshot();delete state.obs;
        S.preparationRows.push({...state,frame:1,mask:0,source:'preparatory-native-reset',dt});
        captureAfterUpdate='preparation';S.phase='restart-ready';return;
      }
      if(options.resetControl==='after-reset'){
        originalUpdate.call(this,dt);S.frame++;S.uncontrolledResetFrames++;
        const state=snapshot();delete state.obs;
        S.rows.push({...state,action:null,mask:0,source:'native-reset',wallSeconds:0,dt});
        return;
      }
      // Observe the newly created bodies and choose the first action BEFORE
      // the original reset update advances physics. No state/clock is changed.
      S.resetObservation=snapshot();S.phase='model';
    }
    let prediction=S.prediction;
    if(options.inference==='browser'){
      const current=snapshot(),started=performance.now(),logits=predict(current.obs);
      let action=0;for(let j=1;j<logits.length;j++)if(logits[j]>logits[action])action=j;
      prediction={frame:S.frame,action,mask:options.masks[action]};
      S.inferenceRows.push({...prediction,obs:current.obs,logits,inference_ms:performance.now()-started});
    }
    if(!prediction||prediction.frame!==S.frame){
      S.missed.push({frame:S.frame,wall:performance.now()});return;
    }
    S.prediction=null;
    for(const [bit,key] of [...'QWOP'].entries())
      if(prediction.mask&(1<<bit))g.oninputdown(key);else g.oninputup(key);
    const wall=performance.now();if(S.startWall===undefined)S.startWall=wall;
    originalUpdate.call(this,dt);S.frame++;S.modelFrames++;
    const state=snapshot();delete state.obs;
    S.rows.push({...state,action:prediction.action,mask:prediction.mask,insideNativeReset,
      wallSeconds:(wall-S.startWall)/1000,dt});
    captureAfterUpdate='model';
    for(const analyser of ctx.__recordAnalysers){
      const data=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(data);
      const rms=Math.sqrt(data.reduce((v,x)=>v+x*x,0)/data.length);
      S.audioRmsMax=Math.max(S.audioRmsMax,rms);
    }
    if(g.gameEnded||S.frame>=options.maxFrames){S.done=true;S.endWall=wall;}
    else if(options.inference==='torch')void infer();
  };
  g.onpostrender=function(){
    originalPost.call(this);
    if(captureAfterUpdate){
      track.requestFrame();
      if(captureAfterUpdate==='model'){S.capturedPhysicsFrames++;S.recordedFrames.push(S.frame);}
      else if(captureAfterUpdate==='warmup')S.warmupCapturedFrames++;
      else S.preparationCapturedFrames++;
      captureAfterUpdate=false;
    }
  };
  let introTimer=setInterval(()=>{if(!g.firstClick||S.done||S.phase==='warmup-ended')track.requestFrame();},1000/30);
  if(options.inference==='torch')await infer();
  else for(let i=0;i<100;i++)predict(snapshot().obs);
  recorder.start(1000);S.recordStart=performance.now();track.requestFrame();
  globalThis.finishNativeRecording=async()=>{
    await new Promise(resolve=>setTimeout(resolve,3000));
    recorder.stop();await stopped;clearInterval(introTimer);S.recordEnd=performance.now();
    const blob=new Blob(chunks,{type:mime});
    // Validate that the saved container has audible native sound, not just an empty track.
    const decoded=await ctx.decodeAudioData(await blob.arrayBuffer());
    let sum=0,peak=0;
    for(let c=0;c<decoded.numberOfChannels;c++)for(const x of decoded.getChannelData(c)){sum+=x*x;peak=Math.max(peak,Math.abs(x));}
    S.audioValidation={duration:decoded.duration,channels:decoded.numberOfChannels,
      rms:Math.sqrt(sum/(decoded.length*decoded.numberOfChannels)),peak};
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);
    a.download='qwop_native.'+(mime.startsWith('video/mp4')?'mp4':'webm');a.click();
    S.downloadBytes=blob.size;
  };
  globalThis.startNativeEpisode=()=>{
    // Start before the first update instead of clearing/changing physical state.
    // Native-wait mode remains available to diagnose normal intro waiting behavior.
    const before=g.head._components.get('physicsBody').body.m_torque;
    g.onmousedown({pos:{x:320,y:200}});
    S.armed=true;
    S.startMethod={inputs:['native start click'],mode:options.startMode,headTorqueBeforeStart:before};
  };
  // Native game UI, rather than a DOM/video overlay; rendering owns the stop time.
  installQWOPPlayTimer(g,registry);
  const nativeInputUp=g.oninputup;
  g.oninputup=function(key){
    if(key==='reset'&&options.protocol==='o-death-reset'&&
        options.resetControl==='before-first-update'&&['warmup-ended','restart-ready'].includes(S.phase)){
      S.restartRequested=true;S.resetRequestWall=performance.now();return;
    }
    return nativeInputUp.call(this,key);
  };
  const timedReset=g.reset;
  g.reset=function(...args){
    if(options.protocol!=='o-death-reset'||!['warmup-ended','restart-ready'].includes(S.phase))return timedReset.apply(this,args);
    S.phase='native-reset';S.startWall=performance.now();
    const result=timedReset.apply(this,args);
    refreshBodies();
    if(S.phase!=='restart-ready'){
      S.resetCompletionObservation=snapshot();S.phase='model';
      if(options.resetControl==='after-reset')S.resetObservation=S.resetCompletionObservation;
    }
    if(S.nativeResetFrames===1)S.startMethod.inputs.push('hold O until native death','release O');
    S.startMethod.inputs.push(S.phase==='restart-ready'?'native R key restart; one preparatory no-key update':'native R key restart; live model from first update');
    S.startMethod.protocol=options.protocol;
    S.startMethod.resetControl=options.resetControl;
    S.startMethod.resetCount=options.resetCount;
    if(S.resetRequestWall!==undefined)S.startMethod.resetDispatchDelayMs=S.startWall-S.resetRequestWall;
    return result;
  };
  return S.media;
}
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-frames',type=int,default=7500)
    parser.add_argument('--inference',choices=('browser','torch'),default='browser',
                        help='Browser executes the saved network and checks every action against Torch after capture')
    parser.add_argument('--start-mode',choices=('before-first-update','native-wait'),default='before-first-update')
    parser.add_argument('--protocol',choices=('o-death-reset','direct'),default='o-death-reset')
    parser.add_argument('--reset-control',choices=('before-first-update','after-reset'),default='before-first-update',
                        help='Choose the first model action before the native reset physics step (default)')
    parser.add_argument('--reset-count',type=int,choices=(1,2),default=1,
                        help='Native R resets after O death; 2 uses one preparatory reset to recover the first-start contact orientation')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if args.protocol=='o-death-reset' and args.inference!='browser':
        parser.error('o-death-reset requires synchronous browser inference')
    if args.reset_count==2 and (args.protocol!='o-death-reset' or args.reset_control!='before-first-update'):
        parser.error('--reset-count 2 requires o-death-reset and before-first-update')
    torch.set_num_threads(1)
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    env=checkpoint_env_config(ckpt);masks=list(range(16))
    model=build_model(ckpt['config']);model.load_state_dict(ckpt['model_state_dict']);model.eval()
    for _ in range(10):
        with torch.no_grad():model(torch.zeros(1,len(env.qwop_observation_features)))
    layers=[]
    for layer in [*model.linear.children(),model.final]:
        if isinstance(layer,torch.nn.Linear):layers.append(dict(kind='linear',weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist()))
        elif isinstance(layer,torch.nn.LayerNorm):layers.append(dict(kind='norm',eps=layer.eps,weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist()))
        elif isinstance(layer,torch.nn.ReLU):layers.append(dict(kind='relu'))
        elif not isinstance(layer,(torch.nn.Flatten,torch.nn.Identity)):raise TypeError('Unsupported native recording layer: '+str(type(layer)))
    fast=adapter_source();parts_text=fast[fast.index('const PARTS='):fast.index('const body=')]
    source=resource_path('RL/RL/assets/qwop/QWOP.min.js').read_text(encoding='utf8')
    boot='globalThis.registry=i;'
    if args.start_mode=='before-first-update':
        boot+='globalThis.recordOriginalUpdate=i.Main.prototype.update;i.Main.prototype.update=function(t){};'
    source=source.replace('u.main()',boot+'u.main();globalThis.app=u')
    howler=resource_path('RL/measurements/qwop_timing_20261005/howler.js').read_bytes()
    bundle=resource_path('RL/RL/assets/qwop/assetbundle.parcel').read_bytes()
    html=b'<html><head><style>html,body{margin:0;padding:0;overflow:hidden}</style></head><body><div id="gameContent"></div><script src="/howler.js"></script><script src="/QWOP.min.js"></script></body></html>'
    predictions=[];prediction_lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def reply(self,data,kind='application/json',status=200):
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            routes={'/':(html,'text/html'),'/howler.js':(howler,'text/javascript'),
                    '/QWOP.min.js':(source.encode(),'text/javascript'),
                    '/assets/assetbundle.parcel':(bundle,'application/octet-stream'),'/config.json':(b'{}','application/json')}
            value=routes.get(self.path.split('?')[0])
            if value:self.reply(*value)
            else:self.reply(b'{}',status=404)
        def do_POST(self):
            try:
                if self.path!='/infer':raise ValueError('Unsupported endpoint')
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                obs=torch.tensor([data['obs']],dtype=torch.float32)
                if obs.shape!=(1,len(env.qwop_observation_features)) or not torch.isfinite(obs).all():raise ValueError('Invalid observation')
                started=time.perf_counter()
                with prediction_lock,torch.no_grad():
                    logits=model(obs);action=int(logits.argmax(1)[0]);result=dict(frame=data['frame'],action=action,mask=masks[action])
                    predictions.append(dict(**result,obs=data['obs'],logits=logits[0].tolist(),inference_ms=(time.perf_counter()-started)*1000))
                self.reply(json.dumps(result).encode())
            except Exception as error:self.reply(json.dumps({'error':repr(error)}).encode(),status=500)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel='chrome',headless=True,args=[
                '--use-angle=swiftshader','--enable-unsafe-swiftshader','--no-proxy-server',
                '--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling',
                '--disable-renderer-backgrounding','--host-resolver-rules=MAP localhost 127.0.0.1'])
            page=browser.new_page(viewport={'width':640,'height':400},accept_downloads=True)
            errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.add_init_script(AUDIO_TAP)
            page.goto(f'http://localhost:{server.server_port}/',wait_until='domcontentloaded')
            page.wait_for_function('globalThis.app?._game?.doneLoading',timeout=60000)
            page.evaluate(resource_path('envs/qwop/html/native_state.js').read_text(encoding='utf8')+'\n'+parts_text+'\n globalThis.captureParts=PARTS;globalThis.captureJoints=JOINTS;void 0;')
            indices=[qwop_state.NATIVE_FEATURES.index(n) for n in env.qwop_observation_features]
            names=page.evaluate('({parts:captureParts,joints:captureJoints})')
            page.evaluate(resource_path('games/qwop/html/runtimes/play_timer.js').read_text(encoding='utf8'))
            media=page.evaluate(CONTROLLER,dict(**names,indices=indices,maxFrames=args.max_frames,layers=layers,inference=args.inference,masks=masks,startMode=args.start_mode,protocol=args.protocol,resetControl=args.reset_control,resetCount=args.reset_count))
            timer_initial=page.evaluate('recordGame.playTimer.snapshot()')
            assert not timer_initial['started'] and timer_initial['realSeconds']==0, 'Timer started before input'
            print('Native audiovisual recording ready '+json.dumps(media),flush=True)
            page.screenshot(path=str(args.output/'intro.png'))
            page.wait_for_timeout(2000)
            if args.protocol=='o-death-reset':
                page.keyboard.down('o')
            page.evaluate('startNativeEpisode()')
            if args.protocol=='o-death-reset':
                page.wait_for_function('recordState.phase==="warmup-ended"',timeout=60000)
                warmup=page.evaluate('({frames:recordState.warmupFrames,final:recordState.warmupEnd,timer:recordGame.playTimer.snapshot()})')
                assert warmup['final']['ended'] and warmup['final']['fallen'] and not warmup['final']['landed'], 'O did not produce a native death'
                print('O-only death confirmed '+json.dumps(warmup),flush=True)
                page.screenshot(path=str(args.output/'o_death.png'))
                page.wait_for_timeout(1500)
                page.keyboard.up('o')
                for reset_index in range(args.reset_count):
                    page.keyboard.press('r')
                    if reset_index<args.reset_count-1:
                        page.wait_for_function('recordState.phase==="restart-ready" && recordState.preparationCapturedFrames===recordState.preparationFrames',timeout=3000)
                        page.screenshot(path=str(args.output/'preparatory_reset.png'))
                page.wait_for_function('recordState.phase==="model"',timeout=3000)
                print('Native R restart; live model control started',flush=True)
            last=time.monotonic()
            deadline=time.monotonic()+400
            while not page.evaluate('recordState.done'):
                if time.monotonic()>deadline:raise TimeoutError('Native game recording exceeded time limit')
                page.wait_for_timeout(1000)
                if time.monotonic()-last>10:
                    print(json.dumps(page.evaluate('({frame:recordState.frame,latest:recordState.rows.at(-1),missed:recordState.missed.length,errors:recordState.errors})')),flush=True);last=time.monotonic()
            with page.expect_download(timeout=30000) as download:
                page.evaluate('finishNativeRecording()')
            extension='mp4' if media['mime'].startswith('video/mp4') else 'webm'
            output=args.output/f'qwop_native_audio.{extension}'
            download.value.save_as(str(output))
            state=page.evaluate('recordState')
            timer_final=page.evaluate('recordGame.playTimer.snapshot()')
            page.wait_for_timeout(150)
            timer_later=page.evaluate('recordGame.playTimer.snapshot()')
            page.screenshot(path=str(args.output/'finish.png'))
            if args.inference=='browser':predictions=state['inferenceRows']
            checks=[]
            for start in range(0,len(predictions),128):
                batch=predictions[start:start+128]
                with torch.no_grad():reference=model(torch.tensor([x['obs'] for x in batch],dtype=torch.float32))
                deployed=torch.tensor([x['logits'] for x in batch],dtype=torch.float32)
                checks.append(dict(count=len(batch),argmax_matches=int((reference.argmax(1)==deployed.argmax(1)).sum()),max_abs_logits=float((reference-deployed).abs().max())))
            validation=dict(samples=sum(c['count'] for c in checks),argmax_matches=sum(c['argmax_matches'] for c in checks),max_abs_logits=max(c['max_abs_logits'] for c in checks))
            report=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                        original_source_sha256=hashlib.sha256(resource_path('RL/RL/assets/qwop/QWOP.min.js').read_bytes()).hexdigest(),
                        frames=state['frame'],nominal_seconds=state['frame']/30,final=state['rows'][-1],
                        protocol=args.protocol,reset_control=args.reset_control,reset_count=args.reset_count,model_controlled_frames=state['modelFrames'],
                        native_reset_frames=state['nativeResetFrames'],uncontrolled_reset_frames=state['uncontrolledResetFrames'],
                        preparatory_reset=dict(frames=state['preparationFrames'],captured_frames=state['preparationCapturedFrames'],rows=state['preparationRows']),
                        warmup=dict(frames=state['warmupFrames'],captured_frames=state['warmupCapturedFrames'],final=state.get('warmupEnd')),
                        reset_observation=state.get('resetObservation'),
                        reset_completion_observation=state.get('resetCompletionObservation'),
                        native_update_wall_seconds=state['rows'][-1]['wallSeconds'],
                        captured_physics_frames=state['capturedPhysicsFrames'],missed_predictions=state['missed'],
                        media=state['media'],audio_validation=state['audioValidation'],audio_rms_max=state['audioRmsMax'],
                        browser_errors=errors,controller_errors=state['errors'],video=str(output.resolve()),bytes=output.stat().st_size,
                        inference_backend=args.inference,torch_validation=validation,start_method=state.get('startMethod'),
                        play_timer=dict(initial=timer_initial,final=timer_final,
                            frozen_after_end=timer_final==timer_later,
                            source_sha256=hashlib.sha256(resource_path('games/qwop/html/runtimes/play_timer.js').read_bytes()).hexdigest()),
                        qualification='Original renderer/audio. Hold O to native death, release O, native R restart(s). reset_count=2 includes one preparatory reset with one no-key update, captured before the second real R input. Default reset-control observes new bodies and applies the model action before the final reset update advances physics. R callback is dispatched at a native update boundary so this first controlled step is rendered/captured once. Every model action is checked against Torch. Intro, O death, R restart(s) and model result are continuous. No collision-ID changes, physics-state/clock injection, action replay, forced mute or synthetic audio.')
            (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
            (args.output/'trajectory.json').write_text(json.dumps(state['rows']),encoding='utf8')
            (args.output/'warmup_trajectory.json').write_text(json.dumps(state['warmupRows']),encoding='utf8')
            (args.output/'predictions.json').write_text(json.dumps(predictions),encoding='utf8')
            print(json.dumps({k:v for k,v in report.items() if k not in ('reset_observation','reset_completion_observation')}),flush=True)
            assert not errors and not state['errors'], 'Native game/controller errors'
            assert state['capturedPhysicsFrames']==state['modelFrames'], 'Missed model-controlled physics frame capture'
            assert state['audioValidation']['rms']>1e-5, 'Native soundtrack is silent'
            assert validation['samples']==state['modelFrames'] and validation['argmax_matches']==state['modelFrames'], 'Deployment actions differ from Torch model'
            assert state['frame']==state['modelFrames']+state['uncontrolledResetFrames'], 'Episode frame accounting mismatch'
            if args.protocol=='o-death-reset':
                assert state['nativeResetFrames']==args.reset_count and state['warmupCapturedFrames']==state['warmupFrames'], 'Native reset/warmup capture mismatch'
                assert state['preparationFrames']==args.reset_count-1 and state['preparationCapturedFrames']==state['preparationFrames'], 'Preparatory reset capture mismatch'
                assert all(row['mask']==4 for row in state['warmupRows']), 'Warmup was not O-only'
                if args.reset_control=='before-first-update':
                    assert state['uncontrolledResetFrames']==0 and predictions[0]['frame']==0, 'First reset update lacked model control'
                    assert state['rows'][0]['insideNativeReset'], 'Model was not applied inside native reset'
                    assert predictions[0]['obs']==state['resetObservation']['obs'], 'First model input was not the reset initial state'
            assert not state['missed'], 'Inference missed a native update deadline; recording clock was delayed'
            if state['rows'][-1]['ended']:
                assert timer_final['stoppedOnRender'] and timer_final==timer_later, 'Timer did not freeze on result render'
                assert abs(timer_final['gameSeconds']-state['rows'][-1]['scoreTime'])<1e-9, 'Timer game clock mismatch'
            if args.start_mode=='before-first-update':
                assert state['startMethod']['headTorqueBeforeStart']==0, 'Unexpected pre-start torque'
            browser.close()
    finally:server.shutdown()


if __name__=='__main__':main()
