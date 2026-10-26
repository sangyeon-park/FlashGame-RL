"""Generate the mechanical part of the pinned DuckLL CUDA port.

Developer-only dependency: esprima==4.0.1. The training runtime does not import it.
Unknown syntax fails closed; JavaScript arithmetic is emitted as double and
bitwise operators explicitly coerce to int32. Predictions are provided by the
hand-written lazy trajectory implementation in duckll_support.cuh.
"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'games/pikachu_volleyball/assets/duckll_upstream/physics.js'
PLAYER_FIELDS = ['isPlayer2','isComputer','divingDirection','lyingDownDurationLeft',
    'isWinner','gameEnded','computerWhereToStandBy','tactics','goodtime','attackX',
    'direction','fancy','secondattack','secondX','secondjump','juke','cooldown',
    'frontfram','x','y','yVelocity','isCollisionWithBallHappened','state','frameNumber',
    'normalStatusArmSwingDirection','delayBeforeNextFrame','computerBoldness']
BALL_FIELDS = ['x','y','xVelocity','yVelocity','expectedLandingPointX','rotation',
    'fineRotation','punchEffectX','punchEffectY','previousX','previousPreviousX',
    'previousY','previousPreviousY','punchEffectRadius','isPowerHit','frame','isPlayer2Serve']


class Generator:
    def __init__(self, tree):
        self.functions={n['id']['name']:n for n in tree['body'] if n['type']=='FunctionDeclaration'}

    def expr(self,n):
        t=n['type']
        if t=='Identifier':
            return 'ctx.'+n['name'] if n['name'] in ('capability','delay','defense') else n['name']
        if t=='Literal':
            if isinstance(n['value'],bool):return str(n['value']).lower()
            if isinstance(n['value'],(float,int)):return repr(n['value'])+'.0' if isinstance(n['value'],int) else repr(n['value'])
            raise ValueError(n)
        if t=='MemberExpression':
            obj=self.expr(n['object'])
            return obj+'[(int)('+self.expr(n['property'])+')]' if n['computed'] else obj+'.'+n['property']['name']
        if t in ('BinaryExpression','LogicalExpression'):
            a,b=self.expr(n['left']),self.expr(n['right']);op=n['operator']
            if op=='%':return 'dmod(('+a+'),('+b+'))'
            if op in ('|','&','^','<<','>>'):return '((int)('+a+')'+op+'(int)('+b+'))'
            op={'===':'==','!==':'!='}.get(op,op)
            return '(('+a+')'+op+'('+b+'))'
        if t=='UnaryExpression':return '('+n['operator']+'('+self.expr(n['argument'])+'))'
        if t=='ConditionalExpression':return '('+self.expr(n['test'])+'?'+self.expr(n['consequent'])+':'+self.expr(n['alternate'])+')'
        if t=='AssignmentExpression':return self.expr(n['left'])+n['operator']+self.expr(n['right'])
        if t=='UpdateExpression':return (n['operator']+self.expr(n['argument'])) if n['prefix'] else (self.expr(n['argument'])+n['operator'])
        if t=='CallExpression':
            c=n['callee'];args=[self.expr(x) for x in n['arguments']]
            if c['type']=='Identifier':
                name=c['name']
                if name in self.functions or name in ('rand','true_rand'):args=['ctx']+args
                return name+'('+','.join(args)+')'
            if c['type']=='MemberExpression':
                if c['object'].get('name')=='Math':return {'abs':'dabs','min':'dmin','max':'dmax','floor':'dfloor'}[c['property']['name']]+'('+','.join(args)+')'
                if c['property'].get('name')=='executeMove':return 'serve_move(ctx,player.serve,'+','.join(args)+')'
            raise ValueError(n)
        raise ValueError(n)

    def stmt(self,n):
        if n is None:return ''
        t=n['type']
        if t=='BlockStatement':return '{\n'+'\n'.join(self.stmt(x) for x in n['body'])+'\n}'
        if t=='ExpressionStatement':
            e=n['expression']
            if e['type']=='CallExpression' and e['callee']['type']=='MemberExpression' and e['callee']['object'].get('name')=='console':return ''
            if e['type']=='AssignmentExpression' and '.sound.' in self.member_path(e['left']):return ''
            return self.expr(e)+';'
        if t=='VariableDeclaration':
            result=[]
            for d in n['declarations']:
                name=d['id']['name'];init=d['init']
                if name in ('copyball','predictball','predict','org','safeball'):typ='auto'
                else:typ='double'
                result.append(typ+' '+name+('='+self.expr(init) if init else '')+';')
            return '\n'.join(result)
        if t=='IfStatement':return 'if('+self.expr(n['test'])+')'+self.stmt(n['consequent'])+('else '+self.stmt(n['alternate']) if n.get('alternate') else '')
        if t=='ForStatement':
            init=self.stmt(n['init']).rstrip(';') if n['init']['type']=='VariableDeclaration' else self.expr(n['init'])
            return 'for('+init+';'+self.expr(n['test'])+';'+self.expr(n['update'])+')'+self.stmt(n['body'])
        if t=='WhileStatement':return 'while('+self.expr(n['test'])+')'+self.stmt(n['body'])
        if t=='ReturnStatement':return 'return'+(' '+self.expr(n['argument']) if n.get('argument') else '')+';'
        if t in ('BreakStatement','ContinueStatement'):return t[:-9].lower()+';'
        if t=='EmptyStatement':return ';'
        raise ValueError(n)

    def member_path(self,n):
        if n['type']=='Identifier':return n['name']
        if n['type']=='MemberExpression':return self.member_path(n['object'])+'.'+n['property'].get('name','?')
        return ''

    def signature(self,n):
        name=n['id']['name'];params=[]
        for p in n['params']:
            key=p['name']
            typ=('DPlayer &' if key in ('player','player1','player2','otherPlayer','theOtherPlayer') else
                 'DBall &' if key=='ball' else 'DInput &' if key=='userInput' else
                 'const Trajectory &' if key=='predict' else 'const Point &' if key=='copyball' else 'double ')
            params.append(typ+key)
        ret='void' if name.startswith('process') or name=='letAIDecideUserInput' else 'double'
        if name=='processCollisionBetweenBallAndWorldAndSetBallPosition':ret='bool'
        if name.startswith(('isCollision','sameside','isBall','isTarget','areBall','can')):ret='bool'
        return '__device__ '+ret+' '+name+'(DCtx &ctx'+(' ,'+','.join(params) if params else '')+')'

    def generate(self):
        skip={'physicsEngine','calculateExpectedLandingPointXFor','calculateExpectedLandingPointXwithpredict'}
        nodes=[n for k,n in self.functions.items() if k not in skip]
        return '\n'.join(self.signature(n)+';' for n in nodes)+'\n'+ '\n'.join(
            '// Upstream physics.js:'+str(n['loc']['start']['line'])+'\n'+self.signature(n)+self.stmt(n['body']) for n in nodes)


def generate():
    import esprima
    data=SOURCE.read_bytes()
    expected=json.loads((SOURCE.parent.parent/'duckll_provenance.json').read_text())['files']['physics.js']['sha256']
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Pinned DuckLL source hash mismatch')
    tree=esprima.parseModule(data.decode(),loc=True).toDict()
    gen=Generator(tree)
    header='// Generated from DuckLL/pikachu-volleyball commit21e32c13becec2a55fe24082d8720667b894cd76.\n'
    header+='// Source SHA256 '+expected+'. Do not edit; see tools/benchmark/generate_duckll_cuda.py.\n'
    target=ROOT/'games/pikachu_volleyball/duckll_generated.cuh'
    values={}
    def literal(n):
        t=n['type']
        if t=='Literal':return n['value']
        if t=='Identifier':return values[n['name']]
        if t=='ObjectExpression':return {x['key']['name']:literal(x['value']) for x in n['properties']}
        if t=='ArrayExpression':return [literal(x) for x in n['elements']]
        if t=='MemberExpression':return literal(n['object'])[literal(n['property']) if n['computed'] else n['property']['name']]
        if t=='CallExpression' and n['callee']['property']['name']=='slice':return literal(n['callee']['object']).copy()
        raise ValueError(n)
    for n in tree['body']:
        if n['type']=='VariableDeclaration':
            for d in n['declarations']:
                if d['id']['name'] in ('actionType','player1Formula','player2Formula','noserve'):values[d['id']['name']]=literal(d['init'])
    tables='\n'
    for name in ('player1Formula','player2Formula','noserve'):
        rows=values[name] if name!='noserve' else [values[name]]
        padded=[r+[dict(action=0,frames=0)]*(6-len(r)) for r in rows]
        tables+='__device__ __constant__ int '+name+'['+str(len(rows))+'][6][2]={' + ','.join('{'+','.join('{'+str(x['action'])+','+str(x['frames'])+'}' for x in r)+'}' for r in padded)+'};\n'
        tables+='__device__ __constant__ int '+name+'Length['+str(len(rows))+']={'+','.join(str(len(r)) for r in rows)+'};\n'
    target.write_text(header+tables+gen.generate()+'\n',encoding='utf-8')
    print(target)


if __name__=='__main__':generate()
