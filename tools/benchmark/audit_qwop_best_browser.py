"""Closed-loop best policy in original Chrome QWOP, with contact telemetry."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import hashlib
import json
import threading
import time
import io
import subprocess
from dataclasses import replace
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from playwright.sync_api import sync_playwright
from models.mlp import build_model

ROOT = PROJECT_ROOT


class FrameVideo:
    """Encode one original renderer screenshot per physics frame at 30 fps."""
    def __init__(self, path, ffmpeg, label='PPO best', codec='libopenh264'):
        self.path = path
        self.label = label
        self.count = 0
        self.log = path.with_suffix('.ffmpeg.log').open('wb')
        self.process = subprocess.Popen([
            str(ffmpeg), '-y', '-hide_banner', '-loglevel', 'warning',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '640x432',
            '-r', '30', '-i', 'pipe:0', '-an', '-c:v', codec,
            '-b:v', '4000k', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            str(path)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=self.log)

    def write(self, png, game_frame):
        from PIL import Image, ImageDraw, ImageFont
        with Image.open(io.BytesIO(png)) as frame_image:
            canvas = Image.new('RGB', (640, 432), '#111111')
            canvas.paste(frame_image.convert('RGB').crop((8, 8, 648, 408)), (0, 0))
            draw = ImageDraw.Draw(canvas)
            font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
            draw.text((8, 407), f'{self.label} | Controlled replay at 30 fps | Frame time: {game_frame / 30:.2f}s',
                      font=font, fill='white')
            self.process.stdin.write(canvas.tobytes())
        self.count += 1

    def close(self):
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        self.log.close()
        if code:
            raise RuntimeError(f'Video encoder exited with {code}; see {self.path.with_suffix(".ffmpeg.log")}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dt', type=float, default=1/30)
    parser.add_argument('--realtime', action='store_true')
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--native-policy', action='store_true')
    parser.add_argument('--reference-backend', choices=('embedded','chrome'), default='embedded')
    parser.add_argument('--max-frames', type=int, default=7500)
    parser.add_argument('--frame-video', type=Path,
                        help='MP4: one screenshot per controlled game frame, encoded at 30fps')
    parser.add_argument('--ffmpeg', type=Path)
    parser.add_argument('--video-codec', choices=('libopenh264', 'libx264'), default='libopenh264')
    args = parser.parse_args()
    if args.frame_video and (args.realtime or args.native_policy or not args.ffmpeg):
        parser.error('--frame-video requires --ffmpeg and controlled stepping')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    from training.checkpoints import checkpoint_env_config
    from envs.qwop.html import state as qwop_state
    saved_env = checkpoint_env_config(checkpoint)
    action_key_masks = tuple(range(16))
    observation_indices = [qwop_state.NATIVE_FEATURES.index(name)
                           for name in saved_env.qwop_observation_features]
    algorithm = checkpoint.get('algorithm', checkpoint['config'].get('algorithm', 'ppo'))
    if algorithm in ('fasttd3_keys', 'flashsac_discrete'):
        from algorithms.off_policy import FastConfig, build_fast_actor
        model = build_fast_actor(FastConfig(**checkpoint['config']))
    else:
        model = build_model(checkpoint['config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    source = (resource_path('RL/RL/assets/qwop/QWOP.min.js')).read_text(encoding='utf-8')
    source = source.replace('u.main()', 'globalThis.registry=i;globalThis.nativeUpdate=i.Main.prototype.update;'
        'globalThis.nativeDts=[];i.Main.prototype.update=function(t){if(nativeDts.length<120)nativeDts.push(t);};'
        'u.main();globalThis.app=u')
    howler = (resource_path('RL/measurements/qwop_timing_20261005/howler.js')).read_bytes()
    bundle = (resource_path('RL/RL/assets/qwop/assetbundle.parcel')).read_bytes()
    html = b'<html><body><div id="gameContent"></div><script src="/howler.js"></script><script src="/QWOP.min.js"></script></body></html>'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            routes = {'/': (html, 'text/html'), '/howler.js': (howler, 'text/javascript'),
                      '/QWOP.min.js': (source.encode(), 'text/javascript'),
                      '/assets/assetbundle.parcel': (bundle, 'application/octet-stream'),
                      '/config.json': (b'{}', 'application/json')}
            if self.path.split('?')[0] not in routes:
                self.send_error(404)
                return
            data, kind = routes[self.path.split('?')[0]]
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    from games.qwop.html.runtimes import adapter_source
    fast = adapter_source()
    parts = fast[fast.index('const PARTS='):fast.index('const body=')]
    observer = fast[fast.index('function observe('):fast.index('let games,')]
    video = None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True,
                args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-proxy-server',
                      '--host-resolver-rules=MAP localhost 127.0.0.1'])
            page = browser.new_page(viewport={'width':960, 'height':640},
                record_video_dir=str(args.output/'video') if args.native_policy else None,
                record_video_size={'width':960,'height':640} if args.native_policy else None)
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.goto(f'http://localhost:{server.server_port}/', wait_until='domcontentloaded')
            page.wait_for_function('globalThis.app?._game?.doneLoading', timeout=30000)
            page.wait_for_timeout(1000)
            page.evaluate('indices => {globalThis.policyObservationIndices=indices;}', observation_indices)
            native_observer = resource_path('envs/qwop/html/native_state.js').read_text(encoding='utf-8')
            page.evaluate(native_observer+'\n'+parts+observer+'''
              globalThis.g=app._game;
              globalThis.bodyNames=PARTS;globalThis.jointNames=JOINTS;
              g.fastBodies=PARTS.map(n=>g[n]._components.get('physicsBody').body);
              g.fastJoints=JOINTS.map(n=>g[n]);
              // Use the native start click so the intro overlay is removed too.
              g.onmousedown({pos:{x:320,y:200}});
              g.firstClick=true;g.mute=true;globalThis.frame=0;
              globalThis.contactEvents=[];
              const bc=g.beginContact;
              g.beginContact=function(c){
                const a=c.getFixtureA().getBody().getUserData();
                const b=c.getFixtureB().getBody().getUserData();
                const before={jumped:this.jumped,landed:this.jumpLanded,fallen:this.fallen};
                const result=bc.call(this,c);
                if(this.fastBodies[0].getPosition().x/10>95 || before.jumped!==this.jumped)
                  contactEvents.push({frame:frame+1,a,b,before,after:{jumped:this.jumped,landed:this.jumpLanded,fallen:this.fallen}});
                return result;
              };
              globalThis.snapshot=()=>{
                const obs=new Float32Array(288);observe(g,obs,0,frame,7500);
                const touching=[];
                for(let c=g.m_world.m_contactList;c;c=c.m_next)if(c.isTouching()){
                  const a=c.getFixtureA().getBody().getUserData(),b=c.getFixtureB().getBody().getUserData();
                  if(a==='track'||b==='track')touching.push([a,b]);
                }
                const feet={};for(const n of ['leftFoot','rightFoot']){
                  const b=g[n]._components.get('physicsBody').body,p=b.getWorldCenter(),v=b.getLinearVelocity();
                  feet[n]={x:p.x/10,y:p.y/10,vx:v.x,vy:v.y,ground:touching.some(c=>c.includes(n))};
                }
                return {obs:policyObservationIndices.map(i=>obs[i]),frame,distance:g.fastBodies[0].getPosition().x/10,
                  score:g.score,scoreTime:g.scoreTime,jumped:!!g.jumped,landed:!!g.jumpLanded,
                  ended:!!g.gameEnded,fallen:!!g.fallen,feet,touching};
              };
              globalThis.advance=({action,dt})=>{
                for(const [bit,key] of [...'QWOP'].entries())if(action&(1<<bit))g.oninputdown(key);else g.oninputup(key);
                nativeUpdate.call(g,dt);frame++;return snapshot();
              };void 0;
            ''')
            page.wait_for_timeout(100)
            page.screenshot(path=str(args.output/'start.png'))
            initial = page.evaluate('snapshot()')
            dts = page.evaluate('nativeDts')
            print(json.dumps({'native_callback_dts': dts[:8], 'count':len(dts)}), flush=True)
            state = initial
            if args.frame_video:
                args.frame_video.parent.mkdir(parents=True, exist_ok=True)
                video = FrameVideo(args.frame_video, args.ffmpeg, label=f'{algorithm} best', codec=args.video_codec)
                video.write((args.output/'start.png').read_bytes(), 0)
            page.evaluate('masks=>{globalThis.policyKeyMasks=masks;}', list(action_key_masks))
            rows = []
            milestones = []
            reference = None
            comparisons = []
            if args.native_policy:
                layers=[]
                for layer in [*model.linear.children(), model.final]:
                    if isinstance(layer, torch.nn.Linear):
                        layers.append(dict(kind='linear',width=layer.in_features,weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist()))
                    elif isinstance(layer, torch.nn.LayerNorm):
                        layers.append(dict(kind='norm',eps=layer.eps,weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist()))
                    elif isinstance(layer, torch.nn.ReLU):
                        layers.append(dict(kind='relu'))
                page.evaluate('''layers=>{
                  globalThis.policyLayers=layers.map(l=>l.kind==='linear'?{...l,weight:l.weight.map(r=>Float32Array.from(r))}:l);
                  globalThis.predict=x=>{
                    let v=Float32Array.from(x);
                    for(const l of policyLayers){
                      if(l.kind==='linear'){
                        const y=new Float32Array(l.bias.length);
                        for(let j=0;j<y.length;j++){let z=l.bias[j];const w=l.weight[j];for(let k=0;k<v.length;k++)z+=w[k]*v[k];y[j]=z;}
                        v=y;
                      }else if(l.kind==='norm'){
                        let mean=0;for(const z of v)mean+=z;mean/=v.length;
                        let variance=0;for(const z of v)variance+=(z-mean)*(z-mean);variance/=v.length;
                        const inv=1/Math.sqrt(variance+l.eps);
                        v=Float32Array.from(v,(z,j)=>(z-mean)*inv*l.weight[j]+l.bias[j]);
                      }else v=Float32Array.from(v,z=>Math.max(0,z));
                    }return Array.from(v);
                  };void 0;
                }''', layers)
                # Validate deployment arithmetic on 256 actual browser observations.
                validation_path=args.output.parent/'controlled/trajectory.jsonl'
                actions=([json.loads(x)['action'] for x in validation_path.read_text().splitlines()]
                         if validation_path.exists() else None)
                sample=page.evaluate('''actions=>{
                  const rows=[];for(let i=0;i<(actions?.length||7500);i++){
                    if(g.gameEnded){
                      g.firstClick=false;g.reset();
                      g.fastBodies=bodyNames.map(n=>g[n]._components.get('physicsBody').body);
                      g.fastJoints=jointNames.map(n=>g[n]);g.firstClick=true;frame=0;
                    }
                    let action=actions?.[i];
                    if(action===undefined){
                      const q=predict(snapshot().obs);action=0;
                      for(let j=1;j<q.length;j++)if(q[j]>q[action])action=j;
                      action=policyKeyMasks[action];
                    }
                    const s=advance({action,dt:1/30});
                    if(i%29===0&&rows.length<256)rows.push({obs:s.obs,q:predict(s.obs)});
                    if(rows.length===256)break;
                  }return rows;
                }''', actions)
                with torch.no_grad():
                    py=model(torch.tensor([r['obs'] for r in sample],dtype=torch.float32)).numpy()
                js=np.array([r['q'] for r in sample])
                validation=dict(samples=len(sample),max_abs_q_error=float(np.max(np.abs(py-js))),argmax_matches=int(np.sum(py.argmax(1)==js.argmax(1))))
                (args.output/'inference_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
                assert validation['argmax_matches']==len(sample), validation
                # Fresh original start, not an injected pose. Rebuild references after native reset.
                page.evaluate('''() => {
                  g.firstClick=false;g.reset();
                  g.fastBodies=bodyNames.map(n=>g[n]._components.get('physicsBody').body);
                  g.fastJoints=jointNames.map(n=>g[n]);g.firstClick=true;frame=0;
                  contactEvents=[];globalThis.nativeRows=[];globalThis.inferenceTimes=[];
                  globalThis.startWall=performance.now();
                  registry.Main.prototype.update=function(t){
                    if(!this.firstClick||this.gameEnded)return nativeUpdate.call(this,t);
                    const started=performance.now(),s=snapshot(),q=predict(s.obs);
                    let action=0;for(let i=1;i<q.length;i++)if(q[i]>q[action])action=i;
                    action=policyKeyMasks[action];
                    inferenceTimes.push(performance.now()-started);
                    for(const [bit,key] of [...'QWOP'].entries())if(action&(1<<bit))g.oninputdown(key);else g.oninputup(key);
                    nativeUpdate.call(g,t);frame++;const row=snapshot();delete row.obs;row.action=action;
                    row.wallSeconds=(performance.now()-startWall)/1000;nativeRows.push(row);
                  };void 0;
                }''')
                while True:
                    state=page.evaluate('snapshot()')
                    for mark in [95,98.9,100,105,110,115,120]:
                        if state['distance']>=mark and mark not in milestones:
                            milestones.append(mark)
                            page.screenshot(path=str(args.output/f'at_{mark}m.png'))
                    print(json.dumps({'frame':state['frame'],'distance':state['distance'],'ended':state['ended']}),flush=True)
                    if state['ended'] or state['frame']>=7500:
                        break
                    page.wait_for_timeout(15000)
                rows=page.evaluate('nativeRows')
                page.screenshot(path=str(args.output/'finish.png'))
                first100=next((r for r in rows if r['distance']>=100),None)
                after=[r for r in rows if first100 and r['frame']>=first100['frame']]
                times=page.evaluate('inferenceTimes')
                report=dict(final=rows[-1],first100=first100,frames=rows[-1]['frame'],wall_seconds=rows[-1]['wallSeconds'],
                    inference_validation=validation,max_inference_ms=max(times),mean_inference_ms=float(np.mean(times)),
                    after100=dict(frames=len(after),left_ground=sum(r['feet']['leftFoot']['ground'] for r in after),
                      right_ground=sum(r['feet']['rightFoot']['ground'] for r in after),
                      both_ground=sum(all(r['feet'][n]['ground'] for n in ['leftFoot','rightFoot']) for r in after)),
                    qualification='Original native update loop and timing; same checkpoint weights deployed as browser float32 MLP, action selected before every original physics update; fresh native reset, no state injection.')
                for name,data in [('report.json',report),('native_trajectory.json',rows),('contact_events.json',page.evaluate('contactEvents'))]:
                    (args.output/name).write_text(json.dumps(data,indent=2),encoding='utf-8')
                print(json.dumps(report),flush=True)
                browser.close()
                return
            if args.reference:
                from envs.qwop.html.env import VectorQWOPEnv
                from configs.schema import EnvConfig
                reference = VectorQWOPEnv(1, replace(saved_env,
                    qwop_backend=args.reference_backend), 'cpu')
                reference_obs = reference.reset()[0].numpy()
                comparisons.append(dict(frame=0, max_abs=float(np.max(np.abs(reference_obs-np.array(initial['obs']))))))
            if args.realtime:
                page.evaluate('''() => {
                  globalThis.nativeRows=[];globalThis.startWall=performance.now();
                  registry.Main.prototype.update=function(t){
                    if(!this.firstClick||this.gameEnded)return nativeUpdate.call(this,t);
                    nativeUpdate.call(this,t);frame++;
                    const s=snapshot();delete s.obs;s.wallSeconds=(performance.now()-startWall)/1000;
                    nativeRows.push(s);
                  };void 0;
                }''')
            last_progress = time.monotonic()
            with (args.output/'trajectory.jsonl').open('w', encoding='utf-8') as stream, torch.no_grad():
                for _ in range(args.max_frames):
                    obs = torch.tensor([state['obs']], dtype=torch.float32)
                    policy_action = int(model(obs).argmax(1)[0])
                    action = action_key_masks[policy_action]
                    if args.realtime:
                        state = page.evaluate('''a=>{
                          for(const [bit,key] of [...'QWOP'].entries())if(a&(1<<bit))g.oninputdown(key);else g.oninputup(key);
                          return snapshot();
                        }''', action)
                    else:
                        state = page.evaluate('advance', {'action':action, 'dt':args.dt})
                    if video:
                        video.write(page.screenshot(), state['frame'])
                    if reference is not None:
                        result = reference.step(torch.tensor([policy_action]))
                        reference_obs = result.final_obs[0].numpy() if (result.terminated[0] or result.truncated[0]) else result.obs[0].numpy()
                        expected = np.array(state['obs'], dtype=np.float32)
                        error = np.abs(expected-reference_obs)
                        index = int(error.argmax())
                        comparisons.append(dict(frame=state['frame'],max_abs=float(error[index]),index=index,
                                                browser=float(expected[index]),reference=float(reference_obs[index])))
                        if result.terminated[0]:
                            reference.close()
                            reference = None
                    row = {k:v for k,v in state.items() if k!='obs'}
                    row['action'] = action
                    rows.append(row)
                    stream.write(json.dumps(row)+'\n')
                    for mark in [95,98.9,100,105,110,115,120]:
                        if state['distance']>=mark and mark not in milestones:
                            milestones.append(mark)
                            page.wait_for_timeout(35)
                            page.screenshot(path=str(args.output/f'at_{mark}m.png'))
                    if time.monotonic()-last_progress>=15:
                        print(json.dumps({'frame':state['frame'],'distance':state['distance'],'feet':state['feet']}),flush=True)
                        stream.flush()
                        last_progress=time.monotonic()
                    if state['ended']:
                        break
                    if args.realtime and state['frame']>=7500:
                        break
                    if args.realtime:
                        # Wait only when no new native physics frame is available.
                        while page.evaluate('frame')<=state['frame'] and not page.evaluate('g.gameEnded'):
                            page.wait_for_timeout(2)
            if args.realtime:
                rows=page.evaluate('nativeRows')
                (args.output/'native_trajectory.json').write_text(json.dumps(rows),encoding='utf-8')
            if reference is not None:
                reference.close()
            (args.output/'backend_comparison.json').write_text(json.dumps(comparisons,indent=2),encoding='utf-8')
            page.wait_for_timeout(200)
            page.screenshot(path=str(args.output/'finish.png'))
            if video:
                # Keep the original result screen readable after the last frame.
                final_png = (args.output/'finish.png').read_bytes()
                for _ in range(90):
                    video.write(final_png, state['frame'])
                video.close()
            events=page.evaluate('contactEvents')
            (args.output/'contact_events.json').write_text(json.dumps(events,indent=2),encoding='utf-8')
            first100 = next((r for r in rows if r['distance']>=100), None)
            after = [r for r in rows if first100 and r['frame']>=first100['frame']]
            report = dict(checkpoint=str(args.checkpoint),checkpoint_step=checkpoint['global_step'],
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                browser=browser.version,errors=errors,frames=state['frame'],final=rows[-1],first100=first100,
                after100=dict(frames=len(after),left_ground=sum(r['feet']['leftFoot']['ground'] for r in after),
                    right_ground=sum(r['feet']['rightFoot']['ground'] for r in after),
                    both_ground=sum(all(r['feet'][n]['ground'] for n in ['leftFoot','rightFoot']) for r in after),
                    neither_ground=sum(not any(r['feet'][n]['ground'] for n in ['leftFoot','rightFoot']) for r in after)),
                dt=args.dt,native_callback_dts=dts,nominal_30fps_seconds=state['frame']/30,
                nominal_60fps_seconds=state['frame']/60,
                realtime=args.realtime,wall_seconds=rows[-1].get('wallSeconds'),
                policy_action_key_masks=list(action_key_masks),
                video=dict(path=str(args.frame_video),fps=30,encoded_frames=video.count,
                           trailing_result_seconds=3,mode='Original renderer, controlled physics frames; silent') if video else None,
                qualification='Original-start Chrome game, original sprites/Box2D/Main.update/contact/endGame; automatic Main.update paused, policy uses actual browser observations each frame. Controlled frame stepping is not a valid wall-clock speedrun.')
            (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(json.dumps(report,ensure_ascii=False),flush=True)
            browser.close()
    finally:
        if video and not video.process.stdin.closed:
            video.close()
        server.shutdown()


if __name__=='__main__':
    main()
