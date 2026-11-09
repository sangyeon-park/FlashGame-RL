"""Print the last values of matching TensorBoard scalars of a run (quick progress check)."""
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main(run, pattern='', count=3):
    acc = EventAccumulator(str(Path(run)/'tensorboard'), size_guidance={'scalars': 0})
    acc.Reload()
    for tag in sorted(acc.Tags()['scalars']):
        if pattern in tag:
            rows = acc.Scalars(tag)[-count:]
            print(tag, [(r.step, round(r.value, 4)) for r in rows])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '', int(sys.argv[3]) if len(sys.argv) > 3 else 3)
