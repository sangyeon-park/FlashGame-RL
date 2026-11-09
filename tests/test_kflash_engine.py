"""Shared kflash engine: builtins and string decoding ported from Ruffle cac5c99 (checked on small AVM1 snippets)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
SWF8 = ROOT/'games/nunbit/assets/Nunbit1.swf'


def node():
    return os.environ.get('FLASHGAME_NODE') or shutil.which('node')


# Runs each snippet (built with the harness assembler) as a root frame action and returns `__r`.
EVAL = r"""
const fs = require('fs');
const { Player } = require('./games/kflash/engine/player.cjs');
const { parseSwf } = require('./games/kflash/engine/swf.cjs');
const { Asm } = require('./games/kflash/engine/swf_write.cjs');
const strings = require('./games/kflash/engine/strings.cjs');
const data = fs.readFileSync(process.argv[1]);
const p = new Player(parseSwf(data), { seed: 1, swfBytes: data.length });
p.runFrame();
const vm = p.vm;
const show = v => (v && v.props ? vm.toStr(vm.callMethod(v, 'join', ['|'])) : v === undefined ? '<undefined>' : v);
function run(build) {
  const a = new Asm();
  build(a);
  a.push('__r').op(0x4d).setVar();
  vm.runAction(p.root, a.build());
  return show(vm.getProp(p.root.obj, '__r'));
}
const call = (s, name, ...args) => a => a.push(...args.slice().reverse(), args.length, s).push(name).callMethod();
const out = {
  length: run(a => a.push('man_temae1_mc').push('length').getMember()),
  split: run(call('man_temae1_mc', 'split', '_')),
  splitLimit: run(call('a,b,c', 'split', ',', 2)),
  splitEmpty: run(call('abc', 'split', '')),
  splitNone: run(call('a,b', 'split')),
  substr: run(call('abcdef', 'substr', -3, 2)),
  substring: run(call('abcdef', 'substring', 4, 1)),
  slice: run(call('abcdef', 'slice', 1, -1)),
  charAt: run(call('abc', 'charAt', 5)),
  charCodeAtOut: run(call('abc', 'charCodeAt', 9)),
  lastIndexOf: run(call('a_b_c', 'lastIndexOf', '_')),
  upper: run(call('abé', 'toUpperCase')),
  concat: run(call('a', 'concat', 1, true)),
  fromCharCode: run(a => a.push(66, 65, 2, 'String').getVar().push('fromCharCode').callMethod()),
  stringFn: run(a => a.push(12, 1, 'String').callFunction()),
  numberFn: run(a => a.push('0x10', 1, 'Number').callFunction()),
  booleanNoArg: run(a => a.push(0, 'Boolean').callFunction()),
  newStringLength: run(a => { a.push('xyz', 1, 'String').op(0x40); a.push('length').getMember(); }),
  korean: (() => { strings.setStringVersion(8); const b = Buffer.from('라면_1', 'utf8'); return strings.decodeSwfString(b, 0, b.length); })(),
  cp1252: (() => { strings.setStringVersion(4); const b = Buffer.from([0x80, 0x41]); const s = strings.decodeSwfString(b, 0, 2); strings.setStringVersion(8); return s; })(),
};
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(SWF8.exists() and node(), 'Requires an SWF8 test movie (games/nunbit/assets) and Node.js')
class KFlashStringBuiltinTests(unittest.TestCase):
    def test_string_number_boolean_builtins_follow_ruffle(self):
        out = json.loads(subprocess.run([node(), '-e', EVAL, str(SWF8)], cwd=ROOT, check=True, capture_output=True,
                                        text=True, encoding='utf-8').stdout)
        self.assertEqual(out, {
            'length': 13, 'split': 'man|temae1|mc', 'splitLimit': 'a|b', 'splitEmpty': 'a|b|c', 'splitNone': 'a,b',
            'substr': 'de', 'substring': 'bcd', 'slice': 'bcde', 'charAt': '', 'charCodeAtOut': None,  # NaN -> null
            'lastIndexOf': 3, 'upper': 'ABÉ', 'concat': 'a1true', 'fromCharCode': 'AB', 'stringFn': '12',
            'numberFn': 16, 'booleanNoArg': '<undefined>', 'newStringLength': 3,
            'korean': '라면_1', 'cp1252': '€A',
        })


if __name__ == '__main__':
    unittest.main()
