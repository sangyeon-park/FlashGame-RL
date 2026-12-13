"""Build a pinned historical Nape source with Flash numerical semantics.

No modern Nape replacement is used. Equivalence remains a validation claim,
not an assumption from the release name. Downloaded sources stay local.
"""
from runtime.paths import node_executable
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request
import zipfile

from .build import ROOT, SHA256

NAPE_URL = 'https://haxelib-files.haxe.org/files/nape-m10,1-r8.zip'
NAPE_SHA256 = 'de49ed87288c7c0949434c238163d03cb8e2f75f023bacbcee9eab6beaa3bce6'
HAXE_URL = 'https://github.com/HaxeFoundation/haxe/releases/download/v2-10/haxe-2.10-win.zip'
HAXE_SHA256 = '89011e6961f40892d66c90bda71b335b022ad0d27ce0ac7705d1a994212e3832'


def fetch(url, digest, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request=urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(request, timeout=90) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise RuntimeError(f'Download checksum mismatch: {url}')
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise RuntimeError(f'Local dependency checksum mismatch: {path}')


def ensure_koffi(project_root):
    destination=ROOT/'assets/koffi'
    if not (destination/'package.json').exists():
        existing=project_root/'games/qwop/flash/assets/koffi'
        if (existing/'package.json').exists():
            shutil.copytree(existing,destination,dirs_exist_ok=True)
        else:
            npm=shutil.which('npm.cmd') or shutil.which('npm')
            if not npm:raise RuntimeError('npm is required to prepare pinned Koffi 3.3.3')
            runtime=ROOT/'assets/node_runtime'
            subprocess.run([npm,'install','--prefix',str(runtime),'--ignore-scripts',
                '--no-audit','--no-fund','koffi@3.3.3'],check=True)
            destination=runtime/'node_modules/koffi'
    metadata=json.loads((destination/'package.json').read_text(encoding='utf-8'))
    if metadata.get('version')!='3.3.3':raise RuntimeError('Direct CLOP requires pinned Koffi 3.3.3')
    bindings=list(destination.rglob('*.node'))
    if not bindings:
        raise RuntimeError('Koffi prebuilt native binding is missing')
    return dict(version='3.3.3',package_sha256=hashlib.sha256((destination/'package.json').read_bytes()).hexdigest(),
        binding_sha256={p.relative_to(destination).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in bindings})


def prepare():
    from runtime.paths import PROJECT_ROOT
    original=ROOT/'assets/CLOP.swf'
    if not original.exists() or hashlib.sha256(original.read_bytes()).hexdigest()!=SHA256:
        raise RuntimeError('Build the pinned original first: python -m games.clop.build')
    koffi=ensure_koffi(PROJECT_ROOT)
    nape_zip=ROOT/'assets/nape_reference/m10.1-r8.zip'
    haxe_zip=PROJECT_ROOT/'.proof-deps/haxe210/haxe.zip'
    fetch(NAPE_URL,NAPE_SHA256,nape_zip);fetch(HAXE_URL,HAXE_SHA256,haxe_zip)
    nape_root=nape_zip.with_suffix('')
    if not (nape_root/'nape/space/Space.hx').exists():
        with zipfile.ZipFile(nape_zip) as archive:archive.extractall(nape_root)
    haxe_root=haxe_zip.parent/'runtime'
    haxe=haxe_root/'haxe-2.10-win/haxe.exe'
    if not haxe.exists():
        with zipfile.ZipFile(haxe_zip) as archive:archive.extractall(haxe_root)
    work=ROOT/'assets/nape_worksrc'
    shutil.copytree(nape_root,work,dirs_exist_ok=True)
    # Haxe 2.10 JS loses parentheses around an if-expression used as a condition.
    # A named temporary preserves that same AST and its evaluation order.
    collision=work/'zpp_nape/geom/Collide.hx'
    source=collision.read_text(encoding='utf-8')
    start=source.index('if(if(dt<=')
    i=start+3;depth=1;quote=None
    while depth:
        char=source[i]
        if quote:
            if char=='\\':i+=1
            elif char==quote:quote=None
        elif char in ('"', "'"):quote=char
        elif char=='(':depth+=1
        elif char==')':depth-=1
        i+=1
    expression=source[start+3:i-1]
    source=source[:start]+'var clop_inside=('+expression+'); if(clop_inside)'+source[i:]
    collision.write_text(source,encoding='utf-8')
    math_path=work/'zpp_nape/util/Math.hx'
    source=math_path.read_text(encoding='utf-8')
    old='#if flash10 return if(x==0.0)0.0 else 1/invsqrt(x);\n        #else return Math.sqrt(x);\n        #end'
    if source.count(old)!=1:raise RuntimeError('Unexpected historical sqrt source')
    source=source.replace(old,'return if(x==0.0)0.0 else 1/invsqrt(x);')
    start=source.index('        #if flash10 Memory.setFloat(0,x);')
    end=source.index('        #end',start)+len('        #end')
    source=source[:start]+'        return untyped __js__("clopInvSqrt")(x);'+source[end:]
    math_path.write_text(source,encoding='utf-8')
    classes=[p.relative_to(nape_root).with_suffix('').as_posix().replace('/','.')
        for p in sorted((nape_root/'nape').rglob('*.hx'))
        if '/util/' not in p.as_posix() and re.search(r'\bclass\s+'+p.stem+r'\b',p.read_text(encoding='utf-8'))]
    main='class NapeBridge { public static var types:Dynamic; static function main() { types={'+','.join(c.split('.')[-1]+':'+c for c in classes)+'}; #if js untyped __js__("module.exports=NapeBridge.types;"); #end } }'
    (ROOT/'assets/NapeBridge.hx').write_text(main,encoding='utf-8')
    args=[str(haxe),'-cp',str(work),'-cp',str(ROOT/'assets'),'-main','NapeBridge','-D','NAPE_RELEASE_BUILD']
    subprocess.run([*args,'-js',str(ROOT/'assets/nape_fixed.cjs')],check=True)
    # Read field declarations from the original SWF. These restore AVM2's typed
    # zero/false/null defaults absent from historical JavaScript output.
    defaults=[]
    original_sources=ROOT/'assets/original/scripts'
    for folder in ('nape','zpp_nape'):
        for path in sorted((original_sources/folder).rglob('*.as')):
            text=path.read_text(encoding='utf-8')
            package=re.search(r'package\s+([\w.]+)',text)
            cls=re.search(r'\bclass\s+(\w+)',text)
            if not package or not cls:continue
            for static,name,typ in re.findall(r'public\s+(static\s+)?var\s+(\w+)\s*:\s*([\w.*]+)\s*;',text):
                defaults.append([package[1]+'.'+cls[1],name,typ,bool(static)])
    (ROOT/'assets/nape_defaults.json').write_text(json.dumps(defaults),encoding='utf-8')
    from .transpile_game import build
    game=build()
    node=node_executable()
    if not node:raise RuntimeError('Node.js is required to prepare CLOP controller tables')
    script="const {ClopScene}=require(process.argv[1]);const s=new ClopScene();process.stdout.write(JSON.stringify({front:s.horse._frontPositions,back:s.horse._backPositions}));s.dispose();"
    tables=subprocess.check_output([node,'-e',script,str(ROOT/'direct_scene.cjs')],text=True)
    (ROOT/'assets/control_tables.json').write_text(tables,encoding='utf-8')
    files=['nape_fixed.cjs','nape_defaults.json','direct_game.cjs','control_tables.json']
    metadata=dict(original_swf_sha256=SHA256,nape_url=NAPE_URL,nape_sha256=NAPE_SHA256,
        compiler_url=HAXE_URL,compiler_sha256=HAXE_SHA256,
        koffi=koffi,
        engine='historical Nape m10.1-r8 source, compiled with pinned Haxe 2.10, Flash numeric compatibility',
        compatibility=['AVM2 typed field defaults','Flash inverse square root bit hack','Flash finite infinity constants',
            'Windows CRT transcendental functions','Haxe conditional-expression precedence workaround'],
        generated_sha256={name:hashlib.sha256((ROOT/'assets'/name).read_bytes()).hexdigest() for name in files},
        game_translation=game,
        owned_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (ROOT/'prepare_direct.py',ROOT/'transpile_game.py',ROOT/'native_math.cjs',ROOT/'direct_support.cjs',ROOT/'direct_scene.cjs',
             ROOT/'direct_worker.cjs',ROOT/'cuda_controls.py')},
        scope='Candidate original-source execution; run parity validation before use')
    (ROOT/'assets/direct_provenance.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    return metadata


if __name__=='__main__':
    print(json.dumps(prepare(),indent=2))
