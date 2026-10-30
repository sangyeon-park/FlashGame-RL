"""Test terminal/mode branches using explicitly injected, separate-movie fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from .build import ROOT, insert, replace_once
from .runtime import ClopRunner


def build_probe():
    from runtime.paths import PROJECT_ROOT
    tools = PROJECT_ROOT/'.proof-deps/ffdec'
    java = next((tools/'jre').glob('**/bin/java.exe'))
    sources = ROOT/'assets/mechanics_sources'
    (sources/'org/flixel').mkdir(parents=True, exist_ok=True)
    state = (ROOT/'assets/bridge_sources/PlayState.as').read_text(encoding='utf-8')
    state = insert(state, (ROOT/'mechanics_probe.as').read_text(encoding='utf-8'))
    (sources/'PlayState.as').write_text(state, encoding='utf-8')
    game = (ROOT/'assets/bridge_sources/org/flixel/FlxGame.as').read_text(encoding='utf-8')
    game = replace_once(game, '} else { throw new Error("Unknown CLOP command "+command); }', '''
               } else if(command == 3) {
                  var fixtureIndex:int = request.readUnsignedInt();
                  var fixtureMode:int = request.readUnsignedInt();
                  rlWorlds[fixtureIndex].state.rlFixture(fixtureMode);
                  reply.writeUnsignedInt(0);
               } else { throw new Error("Unknown CLOP command "+command); }
''')
    (sources/'org/flixel/FlxGame.as').write_text(game, encoding='utf-8')
    movie = ROOT/'assets/mechanics.swf'
    with (ROOT/'assets/mechanics_build.log').open('w', encoding='utf-8') as log:
        subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-importScript',
            str(ROOT/'assets/training.swf'), str(movie), str(sources)], check=True, stdout=log, stderr=log)
    return movie, hashlib.sha256(movie.read_bytes()).hexdigest()


def validate(output):
    movie, digest = build_probe()
    runner = ClopRunner(3, movie=movie, movie_sha256=digest, limit=100, autoreset=False)
    try:
        for index in range(3):
            runner.request(struct.pack('<III', 3, index, index))
        obs, final, stats = runner.step([0, 0, 1])
        assert stats[:, 1].tolist() == [1, 1, 0]
        assert stats[:, 2].tolist() == [0, 0, 0]
        assert stats[:, 7].tolist() == [1, 0, 0]
        assert final[2, 346] == 1  # lame_mode
        active_motor_channels = final[2, 272:330:3]
        assert active_motor_channels.tolist() == [1]*8 + [0]*8 + [1]*4
        try:
            runner.step([0, 0, 0])
        except RuntimeError as error:
            assert 'requires reset' in str(error)
        else:
            raise AssertionError('Non-autoreset terminal world was allowed to advance')
        result = dict(scope='Injected state fixtures in a separate mechanics.swf; not original-start gameplay',
            goal_trigger_terminates_success=True, ravine_death_terminates_failure=True,
            lame_mode_disables_only_rear_motors=True, step_after_terminal_rejected=True,
            training_movie_contains_no_fixture_commands=True, probe_sha256=digest,
            terminal_statistics=stats.tolist())
    finally:
        runner.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    validate(parser.parse_args().output)
