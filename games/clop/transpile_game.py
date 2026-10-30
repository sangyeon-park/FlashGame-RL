"""Translate the pinned game's AS3 controller classes, preserving arithmetic.

Nape is built separately from the historical source and validated against SWF.
Generated original code stays in assets/ and is not redistributed.
"""
import hashlib
import json
import re
from .build import ROOT
from games.qwop_flash.transpile_physics import parse, closing


def build():
    originals = ROOT/'assets/original/scripts'
    inputs = ['Horse.as', 'PhysicsData.as', 'Effector.as']
    directory = ROOT/'assets/game_transpile'
    directory.mkdir(exist_ok=True)
    classes = []
    for filename in inputs:
        source = (originals/filename).read_text(encoding='utf-8')
        for match in re.finditer(r'\bclass\s+(\w+)(?:\s+extends\s+(\w+))?', source):
            opening = source.index('{', match.end())
            path = directory/(match[1]+'.as')
            path.write_text('package { public '+source[match.start():closing(source, opening)+1]+' }', encoding='utf-8')
            classes.append(parse(path))
    by_name = {c['name']:c for c in classes}
    def members(c):
        result = members(by_name[c['parent']]) if c['parent'] in by_name else {
            n:'this' for n in ('add', 'makeGraphic', 'alpha', 'exists', 'width', 'height', 'x', 'y')}
        result.update({f['name']:(c['name'] if f['static'] else 'this') for f in c['fields']+c['methods'] if f['name'] != c['name']})
        return result
    def convert(s, c, local=()):
        while match := re.search(r'\s+as\s+(\w+)', s):
            end = match.start()
            start = end-1
            while start >= 0:
                if s[start] in ')]':
                    closer=s[start]
                    opening='(' if closer==')' else '['
                    depth=1;start-=1
                    while depth:
                        if s[start]==closer:depth+=1
                        elif s[start]==opening:depth-=1
                        start-=1
                elif s[start].isalnum() or s[start] in '_.$':
                    start-=1
                else:
                    break
            start+=1
            s=s[:start]+'$as('+s[start:end]+','+match[1]+')'+s[match.end():]
        s = re.sub(r'for each\s*\(\s*(\w+)\s+in\s+([^\n]+)\)', r'for(\1 of \2)', s)
        s = re.sub(r'for\(\s*(\w+)\s+in\s+([^\n]+)\)', r'for(\1 of Object.keys(\2))', s)
        scope = members(c)
        def qualify(m):
            word = m[0]
            before = s[:m.start()].rstrip()
            if word not in local and word in scope and not before.endswith('.'):
                return scope[word]+'.'+word
            return word
        # Keep string literals intact; names inside strings are data.
        return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b[A-Za-z_$][\w$]*\b',
            lambda m: m[0] if m[0].startswith(('"', "'")) else qualify(m), s)
    defaults = {'Number':'NaN','int':'0','uint':'0','Boolean':'false','*':'undefined'}
    out = ["'use strict';", "const {nape,Math,FlxGroup,FlxSprite,FlxPoint,FlxSound,FlxG,Assets,Sprite,Dictionary}=require('../direct_support.cjs');",
        'const {'+','.join(re.findall(r'(\w+):nape\.', (ROOT/'assets/NapeBridge.hx').read_text()))+'}=nape;',
        'const int=x=>x>>0,uint=x=>x>>>0,$as=(x,T)=>x instanceof T?x:null;']
    statics = []
    for c in classes:
        name = c['name']
        out.append('class '+name+(' extends '+c['parent'] if c['parent'] else '')+' {')
        for field in c['fields']:
            value = 'null' if field['type'] == 'Class' else convert(field['value'],c) if field['value'] is not None else defaults.get(field['type'], 'null')
            if field['static']:
                statics.append(name+'.'+field['name']+'='+value+';')
            else:
                out.append(field['name']+'='+value+';')
        for method in c['methods']:
            params = re.sub(r':\s*(?:\w+|\*)', '', method['params'])
            local = dict(re.findall(r'\bvar\s+(\w+)\s*:\s*(\w+|\*)', method['body']))
            local.update(dict(re.findall(r'\b(\w+)\s*:\s*(\w+|\*)', method['params'])))
            body = re.sub(r'(\bvar\s+\w+)\s*:\s*(\w+|\*)', r'\1', method['body'])
            if not c['parent']:
                body = body.replace('super();', '')
            elif method['name'] == name:
                call = re.search(r'\bsuper\([^;]*\);', body)
                if call:
                    body = call[0] + body[:call.start()] + body[call.end():]
            body = convert(body, c, local)
            methodname = 'constructor' if method['name'] == name else method['name']
            out.append(('static ' if method['static'] else '')+(method['kind']+' ' if method['kind'] else '')+methodname+'('+params+'){'+body+'}')
        out.append('}')
    out += statics
    out.append('module.exports={'+','.join(by_name)+'};')
    destination = ROOT/'assets/direct_game.cjs'
    destination.write_text('\n'.join(out), encoding='utf-8')
    metadata = dict(source_sha256={f:hashlib.sha256((originals/f).read_bytes()).hexdigest() for f in inputs},
        generated_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        scope='Game AS3 source translation; requires parity validation')
    (ROOT/'assets/direct_game_manifest.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return metadata


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
