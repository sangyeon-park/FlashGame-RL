"""Download the original SWF and add a synchronous training bridge.

The embedded Box2D classes, physical display symbols, contact handlers, and
Athletics.everyFrame remain the original bytecode. Only the controller class
and event names used to schedule World/Body/Joint are recompiled.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://www.foddy.net/athletics.swf'
SHA256 = '7ee17224e0e3377f79c5ffc49e8a95f66e700bcba6a427ea79b8b8d108d70e1f'


def method_span(text, signature):
    start = text.index(signature)
    opening = text.index('{', start)
    depth = 1
    i = opening + 1
    while depth:
        depth += (text[i] == '{') - (text[i] == '}')
        i += 1
    return opening, i


def build(*, tools=None):
    from runtime.paths import PROJECT_ROOT
    tools = Path(tools or PROJECT_ROOT/'.proof-deps/ffdec')
    java = next((tools/'jre').glob('**/bin/java.exe'))
    assets = ROOT/'assets'
    assets.mkdir(exist_ok=True)
    original = assets/'athletics.swf'
    if not original.exists():
        request = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
        original.write_bytes(urllib.request.urlopen(request, timeout=60).read())
    if hashlib.sha256(original.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError('Official Flash SWF changed; inspect before patching')
    exported = assets/'original'
    if not (exported/'scripts/wck/Athletics.as').exists():
        subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-export',
                        'script', str(exported), str(original)], check=True)
    patches = assets/'bridge_sources'
    (patches/'wck').mkdir(parents=True, exist_ok=True)
    controller = (exported/'scripts/wck/Athletics.as').read_text(encoding='utf-8')
    opening, end = method_span(controller, 'public function Athletics()')
    constructor = '''{
         super();
         worldScale = 40;
         SandPitAt = 40000;
         hurdleLocation = 20000;
         GlobalVars.vars = {Muted:true,highScore:0,HSDistance:0,timeElapsed:0,lastBallTime:0,SandPitAt:40000};
         initView("view1");
         rlTemplate = view.transform.matrix.clone();
         Secure = true;
         cofchannel = new COF().play(0,9999999,new SoundTransform(0));
         cofchannel.stop();
         initialize(null);
         view.world.paused = false;
         view.visible = false;
         rlSetup();
      }'''
    controller = controller[:opening] + constructor + controller[end:]
    # No wall-clock physics or UI keyboard callbacks in a synchronous batch.
    controller = controller.replace('addEventListener(Event.ENTER_FRAME,everyFrame,false,0,true);', '')
    for line in ('stage.addEventListener(MouseEvent.CLICK,getfocus,false,0,true);',
                 'stage.addEventListener(KeyboardEvent.KEY_DOWN,kd);',
                 'stage.addEventListener(KeyboardEvent.KEY_UP,ku);'):
        controller = controller.replace(line, '')
    # Original gameplay/motor mutations still run; skip drawing the result panel.
    controller = controller.replace('stage.addChild(HZ);', 'if(rlHeadless) { return; }\n         stage.addChild(HZ);')
    # The generated bridge is inserted inside the original class, so all native
    # Body/Joint/World references and methods retain their original types.
    insertion = controller.rfind('   }')
    controller = controller[:insertion] + (ROOT/'bridge.as').read_text(encoding='utf-8') + '\n' + controller[insertion:]
    controller = controller.replace('   import flash.text.*;',
        '   import flash.text.*;\n   import flash.utils.ByteArray;\n   import flash.utils.Endian;\n   import flash.geom.Matrix;')
    (patches/'wck/Athletics.as').write_text(controller, encoding='utf-8')
    for name in ('World', 'Body', 'Joint'):
        source = (exported/f'scripts/wck/{name}.as').read_text(encoding='utf-8')
        source = source.replace('Event.ENTER_FRAME', '"rlFrame"')
        (patches/f'wck/{name}.as').write_text(source, encoding='utf-8')
    output = assets/'training.swf'
    subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-importScript',
                    str(original), str(output), str(patches)], check=True)
    metadata = dict(url=URL, original_sha256=SHA256,
                    training_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    bridge_sha256=hashlib.sha256((ROOT/'bridge.as').read_bytes()).hexdigest(),
                    modified_classes=['wck.Athletics','wck.World','wck.Body','wck.Joint'],
                    engine='original embedded ActionScript Box2D bytecode',
                    runtime='Ruffle; not Adobe Flash Player')
    (assets/'provenance.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tools', type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
