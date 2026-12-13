"""Record a frame-mask replay with the original Ruffle renderer and PCM mixer.

The browser RAF/audio completion clock advances at ideal 45 Hz, independent of
encoding speed. No game physics, timelines, effects, or sound assets are replaced.
Each state trace is checked against the JS reference on the exact same SWF.
"""
import argparse
import base64
import hashlib
import json
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image
import numpy as np

from games.dadnme.ruffle_trace import RUFFLE_WEB
from games.dadnme.runtime import ROOT

def _ffmpeg():
    """ffmpeg from the FFMPEG environment variable or PATH; no machine-specific default."""
    import os, shutil
    return Path(os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg')


FFMPEG = _ffmpeg()
FPS=45


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int);p.add_argument('--tail',type=int,default=270)
    a=p.parse_args();out=a.output.resolve();meta=json.loads((out/'episode.json').read_text())
    target=a.frames or (meta['mask_frames']-1+a.tail)
    node=os.environ.get('FLASHGAME_NODE') or 'node'
    result=subprocess.run([node,str(ROOT/'run_engine.cjs'),str(out/'replay.swf'),str(target+2),str(meta['seed']),str(out/'masks.json'),'ruffle'],capture_output=True,check=True)
    expected=result.stdout.decode().splitlines()[:target]
    (out/'js_trace.txt').write_text('\n'.join(expected)+'\n',encoding='utf-8',newline='\n')
    files={'/movie.swf':((out/'replay.swf').read_bytes(),'application/x-shockwave-flash')}
    for f in RUFFLE_WEB.iterdir():
        if f.suffix in ('.js','.wasm'):files['/ruffle/'+f.name]=(f.read_bytes(),'application/wasm' if f.suffix=='.wasm' else 'text/javascript')
    options=dict(url='/movie.swf',autoplay='on',unmuteOverlay='hidden',splashScreen=False,letterbox='off',contextMenu='off',
                 openUrlMode='deny',publicPath='/ruffle/',polyfills=False,logLevel='info',maxExecutionDuration=120,frameRate=FPS,
                 preferredRenderer='wgpu-webgl')
    html=('<!doctype html><html><head><meta charset="utf-8"><script src="/ruffle/ruffle.js"></script></head>'
          '<body style="margin:0;background:black"><script>window.player=RufflePlayer.newest().createPlayer();'
          'player.style.width="640px";player.style.height="480px";document.body.appendChild(player);'
          f'player.ruffle().load({json.dumps(options)});</script></body></html>')
    files['/']=(html.encode(),'text/html')
    class Files(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            data,kind=files.get(self.path.split('?')[0],(b'','text/plain'))
            self.send_response(200 if data else 404);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    http=ThreadingHTTPServer(('127.0.0.1',0),Files);threading.Thread(target=http.serve_forever,daemon=True).start()
    from playwright.sync_api import sync_playwright
    trace=[];console=[];frames=0;first_ms=None;last_ms=0;encoder=None;audio_count=0
    raw=out/'ruffle_mixer.f32';video=out/'video_only.mp4';started=time.perf_counter()
    try:
        with raw.open('w+b') as pcm,sync_playwright() as pw:
            browser=pw.chromium.launch(channel='chrome',headless=True,args=['--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling','--disable-renderer-backgrounding'])
            tab=browser.new_page(viewport=dict(width=640,height=480),device_scale_factor=1)
            tab.add_init_script(path=str(Path(__file__).with_name('dadnme_capture_clock.js')))
            def on_console(message):
                m=re.search(r'(S\d+,\S*)',message.text)
                if m:trace.append(m[1])
                elif len(console)<300:console.append(message.text)
            tab.on('console',on_console);tab.on('pageerror',lambda e:console.append('PAGEERROR '+str(e)))
            tab.goto(f'http://127.0.0.1:{http.server_port}/')
            tab.wait_for_function('window.rlRaf.size>0',polling=50,timeout=90000)
            encoder=subprocess.Popen([str(FFMPEG),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r',str(FPS),'-i','-',
                                      '-c:v','h264_nvenc','-preset','p4','-cq','18','-pix_fmt','yuv420p',str(video)],stdin=subprocess.PIPE)
            for iteration in range(target+1000):
                before=len(trace)
                packet=tab.evaluate('''() => {rlAdvance(1000/45+0.00001);return rlRead(true);}''')
                last_ms=packet['clock']
                for ch in packet['audio']:
                    if ch['rate']!=44100:raise AssertionError('Unexpected audio rate')
                    pcm.seek(round(ch['time']*44100)*8);pcm.write(base64.b64decode(ch['pcm']));audio_count+=1
                if len(trace)==before:
                    if first_ms is not None:raise AssertionError(f'No Flash frame at capture iteration {iteration}, trace={len(trace)}')
                    if iteration%50==0:tab.wait_for_timeout(20)
                    continue
                if len(trace)!=before+1:raise AssertionError(f'Skipped Flash frame: {before} -> {len(trace)}')
                index=len(trace)-1
                if index<len(expected) and trace[index]!=expected[index]:raise AssertionError(f'Trace mismatch frame {index+1}:\n{expected[index]}\n{trace[index]}')
                if first_ms is None:first_ms=packet['clock']-1000/FPS
                if not packet['png']:raise AssertionError('No renderer canvas')
                png=base64.b64decode(packet['png'])
                if frames in (0,44,449,target-1):(out/f'frame_{frames:05d}.png').write_bytes(png)
                encoder.stdin.write(Image.open(BytesIO(png)).convert('RGB').tobytes());frames+=1
                if frames%450==0:print(f'frames {frames}/{target} game {frames/FPS:.1f}s wall {time.perf_counter()-started:.1f}s audio chunks {audio_count}',flush=True)
                if frames>=target:break
            browser.close()
    finally:
        http.shutdown()
        if encoder:encoder.stdin.close();encoder.wait()
        (out/'ruffle_trace.txt').write_text('\n'.join(trace)+'\n',encoding='utf-8',newline='\n')
        (out/'console.txt').write_text('\n'.join(console),encoding='utf-8')
    if frames!=target:raise AssertionError(f'Incomplete video: {frames}/{target}')
    final=out/'dadnme_clear_original.mp4'
    samples=np.fromfile(raw,dtype='<f4').reshape(-1,2)
    audio_peak=float(np.abs(samples).max())
    first_sample=round(first_ms/1000*44100);sample_count=round(frames/FPS*44100)
    trimmed=np.zeros((sample_count,2),np.float32)
    part=samples[first_sample:first_sample+sample_count];trimmed[:len(part)]=part
    wav=out/'original_audio.wav'
    with wave.open(str(wav),'wb') as w:
        w.setnchannels(2);w.setsampwidth(2);w.setframerate(44100);w.writeframes((np.clip(trimmed,-1,1)*32767).astype('<i2').tobytes())
    subprocess.run([str(FFMPEG),'-hide_banner','-loglevel','error','-y','-i',str(video),
                    '-i',str(wav),'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k',
                    '-t',str(frames/FPS),'-movflags','+faststart',str(final)],check=True)
    report=dict(video=str(final),seed=meta['seed'],policy_global_step=meta['policy_global_step'],policy_sha256=meta['policy_sha256'],
                frames=frames,fps=FPS,seconds=frames/FPS,trace_frames=len(trace),trace_exact=trace[:target]==expected,
                audio_chunks=audio_count,audio_peak=audio_peak,audio='PCM output of original Ruffle web 0.6.0 audio mixer on an ideal clock; reconstructed scheduling, not live device capture',
                start_audio_offset_seconds=first_ms/1000,wall_seconds=time.perf_counter()-started)
    report['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      (ROOT/'assets/DadNMe.swf',out/'replay.swf',out/'masks.json',out/'js_trace.txt',out/'ruffle_trace.txt',final)}
    (out/'recording.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
