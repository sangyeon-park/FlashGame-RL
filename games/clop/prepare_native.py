"""Build the pinned native Nape/CLOP worker with the direct backend's Flash numerics."""
import concurrent.futures
import filecmp
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from .prepare_direct import fetch

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'games/clop/assets/native'
DEPS=ROOT/'.proof-deps/clop-native'
COMMIT='05554a3dd27983a086fe5957f8c903e473fa5634'
HX=DEPS/'hxcpp'/('hxcpp-'+COMMIT)
GCC=DEPS/'w64devkit/w64devkit/bin/g++.exe'
HAXE=ROOT/'.proof-deps/haxe210/runtime/haxe-2.10-win/haxe.exe'
SOURCES=ROOT/'games/clop/native'
EXECUTABLE=BASE/'ClopNative.exe'
OWNED=['compat.h','compat.cpp','io.cpp','ClopNative.hx.txt','generate_native.py','export_scene.cjs','sweep_broadphase.hx.txt']
DEPENDENCIES=[('hxcpp-source.zip','https://codeload.github.com/HaxeFoundation/hxcpp/zip/'+COMMIT,'ac3d35d1051a5f7d156ed9a2c8c1b171fa938c2c9353e913ddb5f7785b10a898','hxcpp'),('w64devkit.zip','https://github.com/skeeto/w64devkit/releases/download/v1.20.0/w64devkit-1.20.0.zip','4d3d364f40d16b4634b741d137f2c9ebd66361c7930f5fe5a59dc3730a0faeb4','w64devkit')]

def patch(path,old,new):
 s=path.read_text()
 if new in s:return
 if s.count(old)!=1:raise RuntimeError(f'Unexpected source for native patch: {path}')
 path.write_text(s.replace(old,new))

def node():
 found=os.environ.get('FLASHGAME_NODE') or shutil.which('node')
 if not found:raise RuntimeError('Node.js is required to export the CLOP scene')
 return found

def sweep_broadphase():
 """Apply the direct backend's validated sweep_fast.cjs candidate culling to the C++ source."""
 path=BASE/'src/zpp_nape/space/SweepPhase.hx'
 patch(path,'    public var shape:ZPP_Shape;\n    public var aabb:ZPP_AABB;\n',
  '    public var shape:ZPP_Shape;\n    public var aabb:ZPP_AABB;\n    public var clopRank:Int;\n    public var clopNextDynamic:ZPP_SweepData;\n')
 # Pooled sweep data must not keep a cleared world's shapes alive.
 patch(path,'        prev=null;\n        shape=null;\n        aabb=null;\n','        prev=null;\n        shape=null;\n        aabb=null;\n        clopNextDynamic=null;\n')
 s=path.read_text()
 if 'clopOrder' not in s:
  start=s.index('    public override function broadphase(){');end=s.index('    public override function clear(){')
  s=s[:start]+(SOURCES/'sweep_broadphase.hx.txt').read_text()+s[end:]
  s=s.replace('    public override function clear(){\n','    public override function clear(){\n        if(clopOrder!=null)for(i in 0...clopOrder.length)clopOrder[i]=null;\n',1)
  path.write_text(s)

def gc_budget():
 """Collect on an allocation budget, not whenever no empty block remains.

 hxcpp 2012 counts fragmented holes as free space, so an aged heap stops growing
 and each block refill during world construction triggers another full mark.
 Collection timing never changes Nape values (no weak references/finalizers)."""
 path=HX/'src/hx/GCInternal.cpp'
 patch(path,'   size_t mTotalAfterLastCollect;\n','   size_t mTotalAfterLastCollect;\n   size_t mBlocksSinceCollect;\n')
 patch(path,'      mTotalAfterLastCollect = 1<<20;\n','      mTotalAfterLastCollect = 1<<20;\n      mBlocksSinceCollect = 0;\n')
 patch(path,'            result = GetEmptyBlock(pass==0);\n      }\n','            result = GetEmptyBlock(pass==0);\n      }\n      if (result)\n         mBlocksSinceCollect++;\n')
 patch(path,'         int want_more = 0;\n         if (inTryCollect)\n','         int want_more = 0;\n         // Allocate at least half the live heap between collections, within 3x live.\n         if (inTryCollect && (((size_t)mBlocksSinceCollect<<IMMIX_BLOCK_BITS) >= mTotalAfterLastCollect/2 ||\n             ((size_t)mAllBlocks.size()<<IMMIX_BLOCK_BITS) > 3*mTotalAfterLastCollect))\n')
 patch(path,'      mTotalAfterLastCollect = MemUsage();\n','      mTotalAfterLastCollect = MemUsage();\n      mBlocksSinceCollect = 0;\n')

def prepare():
 os.chdir(ROOT);BASE.mkdir(exist_ok=True,parents=True)
 if not (ROOT/'games/clop/assets/nape_worksrc').exists():raise RuntimeError('Build direct CLOP first: python -m games.clop.prepare_direct')
 for name,url,digest,dest in DEPENDENCIES:
  archive=DEPS/name;fetch(url,digest,archive)
  if not (DEPS/dest).exists():
   with zipfile.ZipFile(archive) as z:z.extractall(DEPS/dest)
 # Same historical Nape source and Flash sqrt correction as direct.
 shutil.copytree(ROOT/'games/clop/assets/nape_worksrc',BASE/'src',dirs_exist_ok=True)
 math=BASE/'src/zpp_nape/util/Math.hx'
 # An untyped call is monomorphic in Haxe 2.10. Unannotated, C++ infers Int and
 # truncates every invsqrt/sqrt result; JavaScript has no integer type to expose it.
 patch(math,'return untyped __js__("clopInvSqrt")(x);','var clop_r:Float=untyped __global__.clopInvSqrt(x); return clop_r;')
 for name in ('sqrt','invsqrt'):patch(math,'function '+name+'(x:Float){','function '+name+'(x:Float):Float{')
 const=BASE/'src/zpp_nape/Const.hx';const.write_text(const.read_text().replace('Math.POSITIVE_INFINITY','1.79e308').replace('Math.NEGATIVE_INFINITY','-1.79e308'))
 sweep_broadphase()
 # Compatibility fix for old hxcpp with current GCC headers; Windows CRT math as direct.
 patch(HX/'src/hx/StdLibs.cpp','__int64 big_int = __int64(x);','__int64 big_int = static_cast<__int64>(x);')
 gc_budget()
 p=HX/'include/hxMath.h';s=p.read_text()
 for name in ['sin','cos','tan','asin','acos','atan','atan2','exp','log']:s=s.replace('return ::'+name+'(', 'return clop_'+name+'(')
 p.write_text(s)
 for name in ['compat.h','compat.cpp','io.cpp']:shutil.copyfile(SOURCES/name,BASE/name)
 subprocess.run([node(),str(SOURCES/'export_scene.cjs'),str(BASE/'scene.json')],check=True,env=dict(os.environ,CLOP_SWEEP_OPT='0'))
 import runpy;generate=runpy.run_path(str(SOURCES/'generate_native.py'))['generate']
 layout=generate(BASE/'scene.json',BASE/'ClopNative.hx')
 # Haxe 2.10 invokes `haxelib path hxcpp` even for code generation only.
 shim=BASE/'shim';shim.mkdir(exist_ok=True)
 (shim/'haxelib.cmd').write_text('@echo off\nif "%1 %2"=="path hxcpp" (echo '+str(HX)+') else (exit /b 1)\n')
 env=os.environ.copy();env['PATH']=str(shim)+os.pathsep+env['PATH']
 stage=BASE/'cpp_stage';shutil.rmtree(stage,ignore_errors=True)
 subprocess.run([str(HAXE),'-cp',str(BASE/'src'),'-cp',str(BASE),'-main','ClopNative','-D','NAPE_RELEASE_BUILD','-D','no-compilation','-cpp',str(stage)],env=env,check=True)
 # Copy only changed generated files so unchanged objects stay valid.
 cpp=BASE/'cpp'
 for p in stage.rglob('*'):
  if p.is_file():
   q=cpp/p.relative_to(stage)
   if not q.exists() or not filecmp.cmp(p,q,shallow=False):q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
 for p in list(cpp.rglob('*')):
  if p.is_file() and not (stage/p.relative_to(cpp)).exists():p.unlink()
 shutil.rmtree(stage)
 return compile_native(layout)

def compile_native(layout=None):
 cpp=BASE/'cpp';obj=BASE/'obj';obj.mkdir(exist_ok=True)
 files=[BASE/'compat.cpp',BASE/'io.cpp']+[p for p in (cpp/'src').rglob('*.cpp') if p.name!='__lib__.cpp']
 xml=ET.fromstring(re.sub(r'<!--.*?-->','',(HX/'build-tool/BuildCommon.xml').read_text(),flags=re.S))
 files += [HX/f.attrib['name'] for fs in xml.findall('files') if fs.attrib.get('id')=='runtime' for f in fs.findall('file') if f.attrib.get('if')!='static']
 env=os.environ.copy();env['PATH']=str(GCC.parent)+os.pathsep+env['PATH']
 flags=['-std=gnu++11','-O2','-ffp-contract=off','-fno-fast-math','-fpermissive','-Wno-deprecated','-DHX_WINDOWS','-DHXCPP_M64','-DHXCPP_VISIT_ALLOCS','-DHXCPP_GC_MOVING','-Dhaxe_210','-I'+str(HX/'include'),'-I'+str(cpp/'include'),'-include',str(BASE/'compat.h')]
 signature=hashlib.sha256((' '.join(flags)).encode())
 # The generated worker classes are included only by their own translation units.
 for p in sorted(list((HX/'include').rglob('*.h'))+list((cpp/'include').rglob('*.h'))+[BASE/'compat.h']):
  if p.stem not in ('ClopNative','ClopWorld'):signature.update(p.read_bytes())
 stamp=obj/'signature.txt';changed=not stamp.exists() or stamp.read_text()!=signature.hexdigest()
 def one(p):
  o=obj/(str(p.relative_to(ROOT)).replace('\\','_').replace('/','_')+'.o')
  if not changed and o.exists() and o.stat().st_mtime>p.stat().st_mtime:return o
  r=subprocess.run([str(GCC),*flags,'-c',str(p),'-o',str(o)],env=env,capture_output=True,text=True)
  if r.returncode:raise RuntimeError(str(p)+'\n'+r.stderr)
  return o
 with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:objects=list(pool.map(one,files))
 rsp=BASE/'link.rsp';rsp.write_text('\n'.join('"'+p.as_posix()+'"' for p in objects))
 subprocess.run([str(GCC),'@'+str(rsp),'-o',str(EXECUTABLE),'-lws2_32','-lwinmm','-static-libgcc','-static-libstdc++'],env=env,check=True)
 stamp.write_text(signature.hexdigest())
 direct=json.loads((ROOT/'games/clop/assets/direct_provenance.json').read_text())
 report={'scope':'Native original-source CLOP worker; run games.clop.validate_native before use','hxcpp_commit':COMMIT,'dependencies':DEPENDENCIES,'flags':flags,
  'compiler':subprocess.check_output([str(GCC),'--version'],env=env,text=True).splitlines()[0],'layout':layout,
  'compatibility':direct['compatibility']+['Haxe 2.10 C++ Float typing of the untyped Flash invsqrt'],
  'broadphase':'sweep_fast.cjs mode 2 candidate culling, original candidate order',
  'gc':'hxcpp collection after an allocation budget of half the live heap',
  'direct_generated_sha256':direct['generated_sha256'],
  'owned_source_sha256':{name:hashlib.sha256((SOURCES/name).read_bytes()).hexdigest() for name in OWNED},
  'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [EXECUTABLE,BASE/'scene.json',BASE/'ClopNative.hx',BASE/'src/zpp_nape/util/Math.hx']}}
 (BASE/'build_provenance.json').write_text(json.dumps(report,indent=2));print('Native build complete',flush=True);return report

if __name__=='__main__':prepare()
