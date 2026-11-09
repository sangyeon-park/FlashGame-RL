"""Run an instrumented Fancy Pants SWF in Ruffle web 0.6.0 (headless Chrome) and save its trace lines.

Ruffle seeds AVM1 random() from the wall clock on first use (core/src/avm_rng.rs get_seed:
`timestamp_micros() as u32`). The page's argument-less `new Date` is pinned to `clock_ms`, so the
seed is `rng_seed(clock_ms)` and the headless engine reproduces the same random() sequence without
rewriting the game's (obfuscated) bytecode.
"""
import argparse
from pathlib import Path

from games.dadnme.ruffle_trace import collect as collect_dadnme

DEFAULT_CLOCK_MS = 1_700_000_000_000


def rng_seed(clock_ms):
    return (int(clock_ms) * 1000) & 0xffffffff


def clock_script(clock_ms):
    return ('(()=>{const R=Date,T=%d;class D extends R{constructor(...a){if(a.length)super(...a);else super(T);}'
            'static now(){return T;}}window.Date=D;})();' % int(clock_ms))


def collect(movie, frames, *, clock_ms=DEFAULT_CLOCK_MS, frame_rate=None, timeout=1800, log=None):
    return collect_dadnme(movie, frames, frame_rate=frame_rate, timeout=timeout, log=log,
                          init_script=clock_script(clock_ms), block_external=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie')
    parser.add_argument('frames', type=int)
    parser.add_argument('output')
    parser.add_argument('--clock-ms', type=int, default=DEFAULT_CLOCK_MS)
    parser.add_argument('--frame-rate', type=float)
    args = parser.parse_args()
    lines, other = collect(args.movie, args.frames, clock_ms=args.clock_ms, frame_rate=args.frame_rate,
                           log=args.output+'.console.txt')
    Path(args.output).write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    print(f'{len(lines)} trace lines; {len(other)} other console messages; rng seed {rng_seed(args.clock_ms)}')


if __name__ == '__main__':
    main()
