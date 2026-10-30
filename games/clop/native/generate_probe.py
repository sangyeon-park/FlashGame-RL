"""Generate a standalone native CLOP physics parity probe from an original scene export."""
import json
from pathlib import Path
base=Path('games/clop/assets/native');d=json.loads((base/'scene.json').read_text())
def val(x):
 if isinstance(x,bool):return str(x).lower()
 if x is None:return 'Math.NaN'
 if isinstance(x,int) and x>2147483647:x-=4294967296
 return repr(x)
def vec(v):return 'new Vec2('+','.join(map(val,v))+')'
imports='''import nape.space.Space;import nape.space.Broadphase;import nape.geom.Vec2;import nape.phys.Body;import nape.phys.BodyType;import nape.phys.Material;import nape.phys.FluidProperties;import nape.shape.Shape;import nape.shape.Polygon;import nape.shape.Circle;import nape.dynamics.InteractionFilter;import nape.constraint.Constraint;import nape.constraint.MotorJoint;import nape.constraint.PivotJoint;import nape.constraint.AngleJoint;import nape.constraint.WeldJoint;import nape.callbacks.CbType;import nape.callbacks.OptionType;import nape.callbacks.CbEvent;import nape.callbacks.InteractionType;import nape.callbacks.InteractionListener;import nape.callbacks.InteractionCallback;
'''
chunks=[];init=[]
for i,b in enumerate(d['bodies']):
 lines=[f'var b=new Body(BodyType.{b["type"]},{vec(b["position"])});b.zpp_inner.id={b["id"]};b.userData.name={json.dumps(b["name"])};bs.push(b);']
 for k in ['rotation','angularVel','allowMovement','allowRotation','gravMassScale']:lines.append(f'b.{k}={val(b[k])};')
 lines.append(f'b.velocity={vec(b["velocity"])};')
 # Adding shapes prepends to Nape's list. Preserve the exported order.
 for j,s in enumerate(reversed(b['shapes'])):
  mat='new Material('+','.join(val(s['material'][k]) for k in ['elasticity','dynamicFriction','staticFriction','density','rollingFriction'])+')'
  filt='new InteractionFilter('+','.join(val(s['filter'][k]) for k in ['collisionGroup','collisionMask','sensorGroup','sensorMask','fluidGroup','fluidMask'])+')'
  geom='['+','.join(vec(v) for v in s['vertices'])+']' if s['type']=='Polygon' else val(s['radius'])+','+vec(s['localCOM'])
  lines.append('{var s=new '+s['type']+'('+geom+','+mat+','+filt+');s.zpp_inner.id='+str(s['id'])+';')
  if s['fluidEnabled']:lines.append('s.fluidEnabled=true;s.fluidProperties=new FluidProperties('+val(s['fluid']['density'])+','+val(s['fluid']['viscosity'])+');')
  lines.append('b.shapes.add(s);}')
 lines.append('space.bodies.add(b);')
 chunks.append('function body'+str(i)+'(){'+'\n'.join(lines)+'}')
 init.append('body'+str(i)+'();')
for c in d['constraints']:
 args=[f'bs[{c["b1"]}]',f'bs[{c["b2"]}]']
 if c['type'] in ['PivotJoint','WeldJoint']:args+=[vec(c['anchor1']),vec(c['anchor2'])]
 if c['type']=='WeldJoint':args+=[val(c['phase'])]
 if c['type']=='AngleJoint':args+=[val(c['jointMin']),val(c['jointMax'])]
 if c['type']=='MotorJoint':args+=[val(c['rate']),val(c['ratio'])]
 lines=['{var c=new '+c['type']+'('+','.join(args)+');c.zpp_inner.id='+str(c['id'])+';']
 for k in ['active','stiff','frequency','damping','maxForce','maxError','breakUnderForce','breakUnderError','removeOnBreak','ignore']:lines.append(f'c.{k}={val(c[k])};')
 if c['type']=='AngleJoint':lines.append('c.ratio='+val(c['ratio'])+';')
 lines.append('space.constraints.add(c);')
 if c['id'] in d['motorIds']:lines.append('motors['+str(d['motorIds'].index(c['id']))+']=c;')
 lines.append('}');init.extend(lines)
init.append('named=['+','.join('bs['+str(i)+']' for i in d['named'])+'];')
body=Path('games/clop/native/ProbeBody.hx.txt').read_text()
source=imports+'class NativeProbe {\n'+body.replace('/*INIT*/','\n'.join(init)).replace('/*FRONT*/',json.dumps(d['front'])).replace('/*BACK*/',json.dumps(d['back']))+'\n'+'\n'.join(chunks)+'\n}'
(base/'NativeProbe.hx').write_text(source)
