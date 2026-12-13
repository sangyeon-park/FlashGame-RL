"""Translate the extracted, decompiled Box2D subset to plain JavaScript.

This deliberately accepts only the syntax present in the pinned SWF. It keeps
method bodies, arithmetic order, integer casts, inheritance, and accessors.
It is a build tool, not a general ActionScript compiler.
"""
from pathlib import Path
import hashlib
import json
import re
from .build import ROOT


def closing(s, start):
    level = 0
    for i in range(start, len(s)):
        if s[i] == '{': level += 1
        elif s[i] == '}':
            level -= 1
            if not level: return i
    raise ValueError('Unbalanced source')


def casts(s):
    while match := re.search(r'\s+as\s+(\w+)', s):
        end = match.start()
        start = end - 1
        if s[start] == ']':
            depth = 1
            start -= 1
            while depth:
                if s[start] == ']': depth += 1
                elif s[start] == '[': depth -= 1
                start -= 1
        while start >= 0 and (s[start].isalnum() or s[start] in '_.$'): start -= 1
        start += 1
        s = s[:start] + '$as(' + s[start:end] + ',' + match[1] + ')' + s[match.end():]
    return s


def parse(path):
    s = path.read_text(encoding='utf-8')
    declaration = re.search(r'class\s+(\w+)(?:\s+extends\s+(\w+))?', s)
    name, parent = declaration.groups()
    s = s[s.index('{', declaration.end()) + 1:s.rfind('}')]
    fields, methods = [], []
    pattern = re.compile(r'(?:(?:override|public|private|protected|internal|static)\s+)+(?:var|const|function)\b')
    position = 0
    while m := pattern.search(s, position):
        static = 'static' in m[0].split()
        if m[0].endswith('function'):
            h = s.index('{', m.end()); end = closing(s, h)
            header = re.fullmatch(r'\s*(?:(get|set)\s+)?(\w+)\((.*?)\)\s*(?::\s*(\w+|\*))?\s*', s[m.end():h], re.S)
            if not header: raise ValueError(s[m.end():h])
            kind, method, params, result = header.groups()
            methods.append(dict(static=static,kind=kind,name=method,params=params,result=result,body=s[h+1:end]))
            position = end + 1
        else:
            end = s.index(';', m.end())
            f = re.fullmatch(r'\s*(\w+)\s*:\s*(\w+|\*)\s*(?:=\s*(.*))?', s[m.end():end], re.S)
            if not f: raise ValueError(s[m.end():end])
            fields.append(dict(static=static,name=f[1],type=f[2],value=f[3]))
            position = end + 1
    return dict(name=name,parent=parent,fields=fields,methods=methods,path=path)


def build():
    classes = [parse(p) for p in sorted((ROOT/'assets/original/scripts/Box2D').rglob('*.as'))]
    by_name = {c['name']:c for c in classes}
    ordered = []
    def visit(c):
        if c in ordered: return
        if c['parent']: visit(by_name[c['parent']])
        ordered.append(c)
    for c in classes: visit(c)
    def members(c):
        result = members(by_name[c['parent']]) if c['parent'] else {}
        result.update({f['name']:(c['name'] if f['static'] else 'this') for f in c['fields']+c['methods'] if f['name']!=c['name']})
        return result
    def convert(s, c, local=()):
        s = casts(s)
        scope = members(c)
        def qualify(m):
            word = m[0]
            before = s[:m.start()].rstrip()
            if word not in local and word in scope and not before.endswith('.'):
                return scope[word]+'.'+word
            return word
        return re.sub(r'\b[A-Za-z_$][\w$]*\b', qualify, s)
    defaults = {'Number':'NaN','int':'0','uint':'0','Boolean':'false','*':'undefined'}
    out = ["'use strict';", "const Math=require('../native_math.cjs');", 'const int=x=>x>>0, uint=x=>x>>>0;',
           'const $as=(x,T)=>x instanceof T?x:null;', 'class Sprite {}']
    statics = []
    for c in ordered:
        name = c['name']
        out.append('class '+name+(' extends '+c['parent'] if c['parent'] else '')+' {')
        for f in c['fields']:
            value = convert(f['value'],c) if f['value'] is not None else defaults.get(f['type'],'null')
            if f['type'] in ('int','uint'):
                # Typed integer storage also applies to assignments through another object.
                prefix = 'static ' if f['static'] else ''
                out += [prefix+'get '+f['name']+'(){return this.$'+f['name']+';}',
                        prefix+'set '+f['name']+'(v){this.$'+f['name']+'='+f['type']+'(v);}']
                if not f['static']: out.append('$'+f['name']+'='+value+';')
            elif not f['static']:
                out.append(f['name']+'='+value+';')
            if f['static']: statics.append(name+'.'+f['name']+'='+value+';')
        for method in c['methods']:
            params = re.sub(r':\s*(?:\w+|\*)', '', method['params'])
            locals_ = dict(re.findall(r'\bvar\s+(\w+)\s*:\s*(\w+|\*)', method['body']))
            parameters = dict(re.findall(r'\b(\w+)\s*:\s*(\w+|\*)', method['params']))
            locals_.update(parameters)
            s = re.sub(r'(\bvar\s+\w+)\s*:\s*(\w+|\*)',r'\1',method['body'])
            if not c['parent']: s = s.replace('super();','')
            for variable, typ in locals_.items():
                if typ in ('int','uint'):
                    s = re.sub(r'(?m)(\b'+re.escape(variable)+r'\s*=(?!=)\s*)([^;\n]+);',lambda m:m[1]+typ+'('+m[2]+');',s)
            if method['result'] in ('int','uint'):
                s = re.sub(r'\breturn\s+([^;]+);',lambda m:'return '+method['result']+'('+m[1]+');',s)
            coercions = '\n'.join(k+'='+v+'('+k+');' for k,v in parameters.items() if v in ('int','uint'))
            s = convert(s,c,locals_)
            method_name = 'constructor' if method['name']==name else method['name']
            out.append(('static ' if method['static'] else '')+(method['kind']+' ' if method['kind'] else '')+method_name+'('+params+'){'+coercions+s+'}')
        out.append('}')
    # AS3 initializes static properties lazily. These dependency groups are needed
    # before constructors used by other static scratch instances run.
    priority = ['b2Settings','b2Shape','b2Joint','b2Pair','b2Contact','b2Body','b2BroadPhase']
    statics.sort(key=lambda line:priority.index(line.split('.')[0]) if line.split('.')[0] in priority else len(priority))
    out += statics
    out.append('module.exports={'+','.join(c['name'] for c in classes)+'};')
    target = ROOT/'assets/plain_physics.cjs'
    target.write_text('\n'.join(out),encoding='utf-8')
    audit = dict(classes=len(classes),source_files={str(c['path'].relative_to(ROOT/'assets/original/scripts')):hashlib.sha256(c['path'].read_bytes()).hexdigest() for c in classes},
                 output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                 note='Decompiled AS3 subset translation; parity validation is required before training.')
    (ROOT/'assets/plain_physics_manifest.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(target)


if __name__ == '__main__': build()
