"""Reproduce a saved CUDA loss as a diagnostic trace, not a faithful game video.

The optional legacy sprite renderer omits native audio, effects and scoring
presentation. Gameplay recordings must use the original renderer/controller/audio;
see the recorded original-presentation workflow in docs/comparisons.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def capture(root, output):
    import numpy as np
    import torch
    plan=json.loads((root/'measurements/pikachu_cuda_selfplay_run.json').read_text())
    group=Path(plan['group']);run=Path(plan['output'])
    manifest=json.loads(Path(plan['manifest']).read_text())
    # Use the same frozen simulator/model source as the original evaluation.
    sys.path.insert(0,manifest['jobs'][0]['source_root'])
    from models.registry import build_model
    from runtime.model_hash import model_hash
    from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator
    torch.set_num_threads(1)
    evaluation=json.loads((run/'evaluations26.jsonl').read_text().splitlines()[-1])
    target=min((r for r in evaluation['episodes'] if r['side']=='left' and r['loss']),
               key=lambda r:(r['points_for']-r['points_against'],r['points_for']))
    checkpoint=run/'pre_eval_left.pt'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert ck['iteration']==evaluation['iteration']
    model=build_model(ck['config']).to('cuda').eval();model.load_state_dict(ck['model_state_dict'])
    assert model_hash(model)==ck['model_sha256']
    suite=json.loads((Path(manifest['jobs'][0]['source_root'])/'games/pikachu_volleyball/assets/duckll_levels.json').read_text())
    profiles=[p['id'] for p in suite['profiles']];index=profiles.index(target['opponent'])
    seeds=np.random.default_rng(evaluation['seed']).integers(1,2**32,size=1,dtype=np.uint64).tolist()
    assert seeds[0]==target['seed']
    sim=DuckLLCudaSimulator(len(profiles),'cuda',side=0,
        limit=manifest['evaluation_configs']['left']['eval_max_steps'],autoreset=False,jitter=False)
    obs=sim.reset_matches(seeds*len(profiles),list(range(len(profiles))),
        [int(target['initial_serve']=='right')]*len(profiles))
    count=target['frames'];states=torch.empty((count+1,96),dtype=torch.float64,device='cuda')
    scores=torch.empty((count+1,8),dtype=torch.int32,device='cuda')
    recorded_actions=torch.empty(count,dtype=torch.uint8,device='cuda')
    states[0].copy_(sim.state[index]);scores[0].copy_(sim.match_stats[index])
    start=time.perf_counter()
    with torch.inference_mode():
        for frame in range(count):
            actions=model(obs).argmax(-1)
            recorded_actions[frame]=actions[index]
            obs,stats=sim.step_matches(actions,winning_score=15)
            if frame%4==3:sim.detect_repetition(actions)
            states[frame+1].copy_(sim.state[index]);scores[frame+1].copy_(stats[index])
            if frame%4096==4095:
                print(f'capture {frame+1}/{count}, score={stats[index,:2].tolist()}',flush=True)
    states=states.cpu().numpy();scores=scores.cpu().numpy();final=scores[-1].tolist()
    assert final[0]==target['points_for'] and final[1]==target['points_against'],(final,target)
    assert final[2]==count and final[3]==target['rallies'] and final[4]==1 and final[5]==0 and final[6]==1,final
    assert not scores[:-1,4].any(),'Match finished earlier than recorded evaluation'
    recorded_actions=recorded_actions.cpu().numpy()
    np.savez_compressed(output/'trace.npz',states=states,stats=scores,actions=recorded_actions)
    states.tofile(output/'states.f64');scores.tofile(output/'stats.i32');recorded_actions.tofile(output/'actions.u8')
    summary=dict(iteration=evaluation['iteration'],target=target,checkpoint=str(checkpoint),
        model_sha256=ck['model_sha256'],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        evaluation_file=str(run/'evaluations26.jsonl'),frozen_source=manifest['jobs'][0]['source_root'],
        seed=evaluation['seed'],matched_original_score_frames_rallies=True,
        physical_fps=25,game_seconds=count/25,capture_seconds=time.perf_counter()-start,
        scope='Deterministic re-creation from saved evaluation checkpoint; not a recording made during training',
        no_training_updates=True,trace_sha256=hashlib.sha256((output/'trace.npz').read_bytes()).hexdigest())
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('capture_verified',json.dumps(summary),flush=True)
    return states,scores,summary


def render(root,output,states,stats,summary):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    assets=root/'games/pikachu_volleyball/human_play'
    atlas=json.loads((assets/'sprite_sheet.json').read_text())['frames']
    sheet=Image.open(assets/'sprite_sheet.png').convert('RGBA')
    sprites={name:sheet.crop((v['frame']['x'],v['frame']['y'],v['frame']['x']+v['frame']['w'],v['frame']['y']+v['frame']['h'])) for name,v in atlas.items()}
    flipped={name:im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for name,im in sprites.items()}
    bg=Image.new('RGB',(432,368),'#111a25')
    d=ImageDraw.Draw(bg);d.rectangle((0,48,431,351),fill='#71b7ef')
    def paste(im,name,x,y,flip=False,center=False):
        s=(flipped if flip else sprites)[name]
        if center:x-=s.width//2;y-=s.height//2
        im.paste(s,(int(x),int(y)+48),s)
    paste(bg,'objects/cloud.png',65,60);paste(bg,'objects/cloud.png',294,84)
    paste(bg,'objects/mountain.png',0,188)
    for x in range(0,432,16):
        paste(bg,'objects/ground_red.png',x,248)
        paste(bg,'objects/ground_line'+('_leftmost' if x==0 else '_rightmost' if x==416 else '')+'.png',x,264)
        paste(bg,'objects/ground_yellow.png',x,280);paste(bg,'objects/ground_yellow.png',x,296)
    paste(bg,'objects/net_pillar_top.png',213,176)
    for y in range(184,280,8):paste(bg,'objects/net_pillar.png',213,y)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',12)
    bold=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',16)
    def frame(k,speed):
        state=states[k];st=stats[k];im=bg.copy();draw=ImageDraw.Draw(im)
        draw.text((10,5),f'LEFT POLICY (iter {summary["iteration"]})',font=small,fill='white')
        draw.text((258,5),'DuckLL '+summary['target']['opponent'],font=small,fill='#f6d85e')
        draw.text((10,22),f'{st[0]:02d}',font=bold,fill='white');draw.text((392,22),f'{st[1]:02d}',font=bold,fill='#f6d85e')
        seconds=int(st[2]/25);draw.text((125,24),f'{seconds//60:02d}:{seconds%60:02d} game time | {speed}x',font=small,fill='#b5ccdf')
        for offset,side in [(0,0),(32,1)]:
            p=state[offset:offset+32];x,y=p[18:20];s,f=int(p[22]),int(p[23]);f=min(f,0 if s==4 else 1 if s==3 else 4)
            paste(im,'objects/shadow.png',x,273,center=True)
            flip=p[2]==-1 if s in (3,4) else side==1
            paste(im,f'pikachu/pikachu_{s}_{f}.png',x,y,flip=flip,center=True)
        b=state[64:86];paste(im,'objects/shadow.png',b[0],273,center=True)
        rotation=int(b[5]);name='ball/ball_hyper.png' if rotation==5 else f'ball/ball_{rotation}.png'
        paste(im,name,b[0],b[1],center=True)
        draw.text((10,352),f'Rallies: {st[3]} | Saved evaluation replay | 25 game FPS',font=small,fill='#bdccdd')
        if st[4]:
            draw.rectangle((85,154,347,214),fill='#111a25',outline='#f6d85e',width=2)
            draw.text((110,165),f'FINAL  {st[0]} : {st[1]}',font=bold,fill='white')
            draw.text((110,188),'DuckLL '+summary['target']['opponent']+' wins',font=font,fill='#f6d85e')
        return im.tobytes()
    tools=root/'measurements/pikachu_recording_tools'
    binary=list(tools.rglob('ffmpeg*.exe'))
    if not binary:
        wheel=next(tools.glob('*.whl'))
        with zipfile.ZipFile(wheel) as z:
            name=next(n for n in z.namelist() if n.endswith('.exe') and '/binaries/' in n)
            z.extract(name,tools)
        binary=list(tools.rglob('ffmpeg*.exe'))
    for speed in (1,):
        path=output/f'left_vs_L8serve_{speed}x.mp4'
        command=[str(binary[0]),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','432x368','-r','25','-i','-',
            '-an','-vf','scale=864:736:flags=neighbor','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        with (output/f'encode_{speed}x.log').open('wb') as log:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log)
            encoded=0
            try:
                for k in range(0,len(states),speed):
                    process.stdin.write(frame(k,speed));encoded+=1
                    if encoded%2500==0:print(f'encode {speed}x: {encoded} video frames',flush=True)
                last=frame(len(states)-1,speed)
                for _ in range(75):process.stdin.write(last);encoded+=1
            finally:
                process.stdin.close()
            assert process.wait()==0,(output/f'encode_{speed}x.log').read_text()
        summary[f'video_{speed}x']=dict(path=str(path.resolve()),frames=encoded,duration_seconds=encoded/25,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
        print(f'video_ready {speed}x {path}',flush=True)
    Image.frombytes('RGB',(432,368),frame(len(states)-1,1)).resize((864,736),Image.Resampling.NEAREST).save(output/'poster.png')
    summary['presentation_fidelity']='Legacy diagnostic sprite render; no native audio/effects/scoring presentation'
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--render-only',action='store_true')
    p.add_argument('--diagnostic-render',action='store_true',help='Explicitly opt into the simplified, silent diagnostic renderer')
    args=p.parse_args()
    if args.render_only and not args.diagnostic_render:
        p.error('--render-only requires --diagnostic-render; this is not a faithful gameplay recorder')
    root=Path(__file__).resolve().parents[2];output=Path(args.output).resolve()
    if args.render_only:
        import numpy as np
        trace=np.load(output/'trace.npz');states,stats=trace['states'],trace['stats'];summary=json.loads((output/'summary.json').read_text())
    else:
        output.mkdir(parents=True,exist_ok=False);states,stats,summary=capture(root,output)
    if args.diagnostic_render:
        render(root,output,states,stats,summary)


if __name__=='__main__':main()
