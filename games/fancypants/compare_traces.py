"""Compare two harness trace files line by line and report the first mismatching fields.

Usage: python -m games.fancypants.compare_traces expected.txt actual.txt
"""
import sys
from pathlib import Path


def field_names():
    import json
    import subprocess
    from games.fancypants.runtime import node_executable
    script = "const h=require('./games/fancypants/harness.cjs');console.log(JSON.stringify(h.FIELDS.map(p=>p.join('.'))))"
    return ['tick'] + json.loads(subprocess.run([node_executable(), '-e', script], capture_output=True, text=True, check=True).stdout)


def compare(expected, actual, *, names=None, show=5):
    a = Path(expected).read_text(encoding='utf-8').splitlines()
    b = Path(actual).read_text(encoding='utf-8').splitlines()
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            fa, fb = a[i].split(','), b[i].split(',')
            diffs = [(k, x, y) for k, (x, y) in enumerate(zip(fa, fb)) if x != y]
            return dict(matched=i, compared=n, line=i, diffs=[
                dict(field=names[k] if names and k < len(names) else k, expected=x, actual=y) for k, x, y in diffs[:show]])
    return dict(matched=n, compared=n, line=None, diffs=[])


if __name__ == '__main__':
    result = compare(sys.argv[1], sys.argv[2], names=field_names())
    print(result)
