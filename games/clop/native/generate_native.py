"""Generate the native CLOP worker source from an exported original scene."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMPORTS = '''import nape.space.Space;import nape.space.Broadphase;import nape.geom.Vec2;import nape.phys.Body;import nape.phys.BodyType;import nape.phys.Material;import nape.phys.FluidProperties;import nape.shape.Shape;import nape.shape.Polygon;import nape.shape.Circle;import nape.dynamics.InteractionFilter;import nape.constraint.Constraint;import nape.constraint.MotorJoint;import nape.constraint.PivotJoint;import nape.constraint.AngleJoint;import nape.constraint.WeldJoint;import nape.callbacks.CbType;import nape.callbacks.OptionType;import nape.callbacks.CbEvent;import nape.callbacks.InteractionType;import nape.callbacks.InteractionListener;import nape.callbacks.InteractionCallback;import zpp_nape.phys.Interactor;import zpp_nape.constraint.Constraint;import zpp_nape.util.Lists;
'''
BODY_FIELDS = ('rotation', 'angularVel', 'allowMovement', 'allowRotation', 'gravMassScale')
CONSTRAINT_FIELDS = ('active', 'stiff', 'frequency', 'damping', 'maxForce', 'maxError',
                     'breakUnderForce', 'breakUnderError', 'removeOnBreak', 'ignore')


def value(x):
    if isinstance(x, bool): return str(x).lower()
    if x is None: return 'Math.NaN'
    # AVM2 uint filter masks share int32 bits with Haxe Int.
    if isinstance(x, int) and x > 2147483647: x -= 4294967296
    return repr(x)


def vec(v):
    return 'new Vec2(' + ','.join(map(value, v)) + ')'


def generate(scene, output):
    d = json.loads(Path(scene).read_text())
    ids = [b['id'] for b in d['bodies']] + [s['id'] for b in d['bodies'] for s in b['shapes']] + [c['id'] for c in d['constraints']]
    stride = 1
    while stride <= max(ids): stride <<= 1
    functions, init = [], []
    for i, b in enumerate(d['bodies']):
        lines = [f'var b=new Body(BodyType.{b["type"]},{vec(b["position"])});b.zpp_inner.id=o+{b["id"]};b.userData.name={json.dumps(b["name"])};bs.push(b);']
        lines += [f'b.{k}={value(b[k])};' for k in BODY_FIELDS]
        lines.append(f'b.velocity={vec(b["velocity"])};')
        # Adding a shape prepends to Nape's list; add in reverse to keep the exported order.
        for s in reversed(b['shapes']):
            material = 'new Material(' + ','.join(value(s['material'][k]) for k in ('elasticity', 'dynamicFriction', 'staticFriction', 'density', 'rollingFriction')) + ')'
            interaction = 'new InteractionFilter(' + ','.join(value(s['filter'][k]) for k in ('collisionGroup', 'collisionMask', 'sensorGroup', 'sensorMask', 'fluidGroup', 'fluidMask')) + ')'
            geometry = ('[' + ','.join(vec(v) for v in s['vertices']) + ']' if s['type'] == 'Polygon'
                        else value(s['radius']) + ',' + vec(s['localCOM']))
            lines.append('{var s=new ' + s['type'] + '(' + geometry + ',' + material + ',' + interaction + ');s.zpp_inner.id=o+' + str(s['id']) + ';')
            if s['fluidEnabled']:
                lines.append('s.fluidEnabled=true;s.fluidProperties=new FluidProperties(' + value(s['fluid']['density']) + ',' + value(s['fluid']['viscosity']) + ');')
            lines.append('b.shapes.add(s);}')
        lines.append('space.bodies.add(b);')
        functions.append(f' function body{i}(o:Int){{' + '\n'.join(lines) + '}')
        init.append(f'body{i}(o);')
    for c in d['constraints']:
        args = [f'bs[{c["b1"]}]', f'bs[{c["b2"]}]']
        if c['type'] in ('PivotJoint', 'WeldJoint'): args += [vec(c['anchor1']), vec(c['anchor2'])]
        if c['type'] == 'WeldJoint': args.append(value(c['phase']))
        if c['type'] == 'AngleJoint': args += [value(c['jointMin']), value(c['jointMax'])]
        if c['type'] == 'MotorJoint': args += [value(c['rate']), value(c['ratio'])]
        lines = ['{var c=new ' + c['type'] + '(' + ','.join(args) + ');c.zpp_inner.id=o+' + str(c['id']) + ';']
        lines += [f'c.{k}={value(c[k])};' for k in CONSTRAINT_FIELDS]
        if c['type'] == 'AngleJoint': lines.append('c.ratio=' + value(c['ratio']) + ';')
        lines.append('space.constraints.add(c);')
        if c['id'] in d['motorIds']: lines.append(f'motors[{d["motorIds"].index(c["id"])}]=c;')
        lines.append('}')
        init.extend(lines)
    template = (HERE / 'ClopNative.hx.txt').read_text()
    fills = {'/*INIT*/': '\n'.join(init), '/*NAMED*/': ','.join(f'bs[{i}]' for i in d['named']),
             '/*FRONT*/': json.dumps(d['front']), '/*BACK*/': json.dumps(d['back']),
             '/*SPEEDS*/': '[' + ','.join(value(float(p[2])) for p in d['phase']) + ']',
             '/*STRIDE*/': str(stride), '/*MAX_SLOTS*/': str((1 << 30) // stride), '/*BODIES*/': '\n'.join(functions)}
    for key, text in fills.items():
        if template.count(key) != 1: raise RuntimeError(f'Template placeholder {key} must occur once')
        template = template.replace(key, text)
    if any(p[0] != 0 or p[1] != 0 for p in d['phase']) or any(d['timers']):
        raise RuntimeError('Exported controller state differs from the zero start assumed by ClopWorld')
    Path(output).write_text(IMPORTS + template)
    return dict(id_stride=stride, bodies=len(d['bodies']), constraints=len(d['constraints']))


if __name__ == '__main__':
    import sys
    print(generate(sys.argv[1], sys.argv[2]))
