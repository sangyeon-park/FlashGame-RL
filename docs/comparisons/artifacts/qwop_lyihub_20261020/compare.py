import ctypes as c,json,subprocess,hashlib,math,sys,xml.etree.ElementTree as ET
from pathlib import Path
import argparse
p=argparse.ArgumentParser()
p.add_argument('--checkout',type=Path,required=True)
p.add_argument('--workspace',type=Path,required=True)
p.add_argument('--node',required=True)
a=p.parse_args()
script_dir=Path(__file__).parent
root=a.checkout
repo=a.workspace
node=a.node
class Course(c.Structure):
 _fields_=[('struct_size',c.c_uint32),('game_mode',c.c_uint32)]
class Body(c.Structure):
 _fields_=[(k,c.c_float) for k in ('x','y','angle_degrees','velocity_x','velocity_y')]
class Frame(c.Structure):
 _fields_=[('struct_size',c.c_uint32),('body_count',c.c_uint32),('bodies',Body*12)]+[(k,c.c_float) for k in ('score','sim_time','view_target_x','hurdle_location','long_jump_distance','long_jump_landing_body_x')]+[('active_hurdle_count',c.c_uint32)]+[(k,c.c_uint8) for k in ('failed','jumped','jump_landed','race_finished','left_foot_grounded','right_foot_grounded','long_jump_landing_started','long_jump_exited_sand')]
dll=c.CDLL(str(root/'bin'/'running_physics.dll'))
for name,args in [('rg_create',[c.POINTER(c.c_void_p)]),('rg_reset',[c.c_void_p,c.POINTER(Course)]),('rg_step',[c.c_void_p,c.c_uint8]),('rg_read_frame',[c.c_void_p,c.POINTER(Frame)]),('rg_destroy',[c.c_void_p]),('rg_last_error',[c.c_void_p])]:
 getattr(dll,name).argtypes=args
dll.rg_last_error.restype=c.c_char_p
slots={'leftFoot':3,'torso':5,'head':10,'rightFoot':11}
h=c.c_void_p()
def check(code):
 if code: raise RuntimeError((code,dll.rg_last_error(h)))
def sample(index):
 f=Frame();f.struct_size=c.sizeof(f);check(dll.rg_read_frame(h,c.byref(f)))
 assert f.body_count==12
 return dict(frame=index,bodies={name:{k:getattr(f.bodies[i],k) for k,_ in Body._fields_} for name,i in slots.items()},score=f.score,sim_time=f.sim_time,failed=bool(f.failed),finished=bool(f.race_finished or f.jump_landed))
cases={name:[mask]*300 for name,mask in [('none',0),('Q',1),('W',2),('O',4),('P',8),('QO',5),('WP',10)]}
cases['alternating_QO_WP_10']=[5 if (i//10)%2==0 else 10 for i in range(300)]
(root/'action_cases.json').write_text(json.dumps(cases),encoding='utf-8')
official=json.loads(subprocess.check_output([node,str(script_dir/'official_trace.cjs'),str(repo/'games/qwop/runtimes/engine.cjs'),str(root/'action_cases.json')],encoding='utf-8'))
native={}
for name,actions in cases.items():
 check(dll.rg_create(c.byref(h)))
 try:
  check(dll.rg_reset(h,c.byref(Course(c.sizeof(Course),0))))
  frames=[sample(0)];failed_at=None
  for i,mask in enumerate(actions,1):
   check(dll.rg_step(h,mask));frames.append(sample(i))
   if frames[-1]['failed']:
    failed_at=i;break
  native[name]=dict(failed_at=failed_at,frames=frames)
 finally: dll.rg_destroy(h)
xml=ET.parse(root/'official-athletics.xml')
placements={}
for item in xml.iter('item'):
 if item.get('name') in ('cbody','chead','clfoot','crfoot'):
  matrix=item.find('matrix')
  if matrix is not None:
   a=matrix.attrib
   placements[item.get('name')]=dict(x=int(a.get('translateX',0))/20,y=int(a.get('translateY',0))/20,angle_degrees=math.degrees(math.atan2(float(a.get('rotateSkew0',0)),float(a.get('scaleX',1)))),matrix=a)
summary={}
for name in cases:
 n=native[name];o=official[name];last_common=min(len(n['frames']),len(o['frames']))-1
 summary[name]=dict(native_failure_frame=n['failed_at'],html5_failure_frame=o['failed_at'],samples={str(i):dict(native_torso=n['frames'][i]['bodies']['torso'],html5_torso=o['frames'][i]['bodies']['torso']) for i in (0,1,10,30,60) if i<=last_common})
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'bin/running_physics.dll',root/'official-QWOP.min.js',root/'official-legacy-assetbundle.parcel',root/'official-athletics.swf')}
result=dict(repository_commit='a8b29747c03e297f115975f60b8ba11157a1634f',sources={'html5_js':'https://www.foddy.net/legacy/QWOP.min.js','html5_assets':'https://www.foddy.net/legacy/assets/assetbundle.parcel','flash_swf':'https://www.foddy.net/athletics.swf'},hashes=hashes,flash_placements=placements,summary=summary,native=native,html5=official)
(root/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(dict(flash_placements=placements,summary=summary,hashes=hashes),indent=2))
