"""Pin the official CLOP SWF and add a synchronous original-engine bridge.

Only scheduling, input transport, observation access and delayed UI callbacks
are patched. Nape, PhysicsData, Effector and Horse.update stay original bytecode.
Downloaded and generated assets are local and are never redistributed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://www.foddy.net/legacy/CLOP.swf'
SHA256 = 'd99b9109f1c9a18573c9593d6b330db15708faa1367ff3b97a0af80aa30c2bc0'


def insert(source, addition):
    position = source.rfind('   }')
    if position < 0:
        raise ValueError('Missing class closing brace')
    return source[:position] + addition + '\n' + source[position:]


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Expected exactly one source anchor: {old}')
    return source.replace(old, new, 1)


def build(*, tools=None):
    from runtime.paths import PROJECT_ROOT
    tools = Path(tools or PROJECT_ROOT / '.proof-deps/ffdec')
    java = next((tools / 'jre').glob('**/bin/java.exe'), None)
    if java is None or not (tools / 'ffdec.jar').exists():
        raise RuntimeError('FFDec and its JRE are required; pass --tools PATH')
    assets = ROOT / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    original = assets / 'CLOP.swf'
    if not original.exists():
        request = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError('Official CLOP SWF changed; inspect before building')
        original.write_bytes(data)
    if hashlib.sha256(original.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError('CLOP original SHA-256 mismatch')
    exported = assets / 'original'
    scripts = exported / 'scripts'
    with (assets / 'build.log').open('w', encoding='utf-8') as log:
        if not (scripts / 'PlayState.as').exists():
            subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-export',
                            'script', str(exported), str(original)], check=True, stdout=log, stderr=log)
        patches = assets / 'bridge_sources'
        paths = ('org/flixel/FlxGame.as', 'org/flixel/system/input/Input.as', 'PlayState.as', 'Horse.as')
        for relative in paths:
            source = (scripts / relative).read_text(encoding='utf-8')
            if relative.endswith('FlxGame.as'):
                source = source.replace('   import flash.utils.getTimer;',
                    '   import flash.utils.getTimer;\n   import flash.net.Socket;\n'
                    '   import flash.utils.ByteArray;\n   import flash.utils.Endian;\n   import flash.utils.getDefinitionByName;')
                source = replace_once(source, 'addEventListener(Event.ENTER_FRAME,this.onEnterFrame);', 'rlSetup();')
                # No personal keyboard/mouse/focus events or wall-clock stepping.
                import re
                source = re.sub(r'(?m)^\s*stage.addEventListener\([^;]+;', '', source)
                source = insert(source, (ROOT/'bridge.as').read_text(encoding='utf-8'))
            elif relative.endswith('Input.as'):
                source = insert(source, '''
      public function rlMask(mask:int, previous:int):void {
         reset();
         var codes:Array = [72,74,75,76];
         for(var i:int=0;i<4;i++) {
            var down:Boolean = (mask & (1 << i)) != 0;
            var before:Boolean = (previous & (1 << i)) != 0;
            var key:Object = _map[codes[i]];
            this[key.name] = down;
            key.current = down ? (before ? 1 : 2) : (before ? -1 : 0);
            key.last = 0;
         }
      }
''')
            elif relative == 'PlayState.as':
                source = source.replace('   import flash.utils.getDefinitionByName;',
                    '   import flash.utils.getDefinitionByName;\n   import flash.utils.ByteArray;')
                source = replace_once(source, 'TweenNano.delayedCall(2,this.reset);', '// Reset is owned by the learner after its terminal observation.')
                source = replace_once(source, 'TweenNano.delayedCall(0.5,this.showEndGame);', 'rlSuccess = true;')
                source = insert(source, (ROOT/'state_bridge.as').read_text(encoding='utf-8'))
            else:
                source = insert(source, '''
      public function rlBodies():Array { return bodyArray; }
      public function rlStandTimers():Array { return _standTimers; }
''')
            target = patches / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding='utf-8')
        output = assets / 'training.swf'
        subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-importScript',
                        str(original), str(output), str(patches)], check=True, stdout=log, stderr=log)
    metadata = dict(url=URL, original_sha256=SHA256,
        training_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        modified_classes=list(paths), engine='Original embedded Nape ActionScript bytecode',
        runtime='Ruffle; Adobe Flash Player equivalence not established',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'build.py', ROOT/'bridge.as', ROOT/'state_bridge.as')})
    (assets/'provenance.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tools', type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
