"""Compile pinned, unmodified upstream C++ with a local portable C++ toolchain."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def build(zig):
    vendor=HERE/'vendor';deps=vendor/'third_party/pybind11/include'
    output=vendor/'bin/_running_env.cp310-win_amd64.pyd'
    if sys.version_info[:2]!=(3,10):raise RuntimeError('The upstream API requires CPython3.10')
    cmd=[str(zig),'c++','-target','x86_64-windows-gnu','-std=c++20','-O2','-ffp-contract=off',
         '-shared','-static','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',
         '-I'+str(Path(sys.prefix)/'include'),'-I'+str(deps),'-I'+str(vendor/'src')]
    cmd += [str(vendor/'src'/n) for n in ['course_rules.cpp','physics_backend_loader.cpp','reward_profiles.cpp','training_env.cpp','python_module.cpp']]
    cmd += [str(Path(sys.prefix)/'libs/python310.lib'),'-o',str(output)]
    env=dict(os.environ,ZIG_LOCAL_CACHE_DIR=str(ROOT/'measurements/qwop_lyihub_build_20261020/zig_local'),
             ZIG_GLOBAL_CACHE_DIR=str(ROOT/'measurements/qwop_lyihub_build_20261020/zig_global'))
    print(subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,check=True,env=env,stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=sys.stderr)
    report=dict(compiler=str(zig),compiler_version=subprocess.check_output([str(zig),'version'],text=True).strip(),
                command=cmd,original_upstream_sources=True,fast_math=False,output=str(output),
                extension_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (HERE/'build_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--zig',type=Path)
    a=p.parse_args()
    choices=[ROOT/'measurements/qwop_lyihub_build_20261020/deps/ziglang/zig.exe',*Path(tempfile.gettempdir()).glob('pip-target-*/lib/python/ziglang/zig.exe')]
    compiler=a.zig or next((x for x in choices if x.exists()),None)
    if compiler is None:raise RuntimeError('Install the pinned local ziglang compiler first')
    build(compiler)
