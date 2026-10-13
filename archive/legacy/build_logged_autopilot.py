"""Rebuild logging SWF from checked-in ActionScript using FFDec + Java."""
import argparse
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--java', required=True)
    parser.add_argument('--ffdec', required=True)
    parser.add_argument('--smoke-test', action='store_true',
                        help='Build a separate intentionally falling diagnostic SWF')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = root/'autopilot_scripts'
    name = 'bird_log_smoke.swf' if args.smoke_test else 'bird_autopilot_logged.swf'
    with tempfile.TemporaryDirectory(prefix='stork-build-') as tmp:
        if args.smoke_test:
            for path in source.rglob('*.as'):
                target = Path(tmp)/path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                text = path.read_text(encoding='utf-8')
                if 'enterFrame' in path.name:
                    text = text.replace('autoFrame++;', 'autoFrame++;\n      body._rotation = 81;')
                target.write_text(text, encoding='utf-8')
            source = Path(tmp)
        subprocess.run([args.java, '-jar', args.ffdec, '-importScript',
            str(root/'emulator/bird.swf'), str(root/'emulator'/name), str(source)], check=True)
    print(root/'emulator'/name)


if __name__ == '__main__':
    main()
