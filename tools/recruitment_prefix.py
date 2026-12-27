"""Read the common pre-step mechanics at the first differing sensory event."""
import numpy as np
from sensor6_recruitment import DEST, N, OUT


def prefix(segment):
    folder = OUT if segment == 3 else DEST / 'recruitment_a2'
    for file in sorted(folder.glob('seed?.npz')):
        with np.load(DEST/file.name) as baseline, np.load(file) as test:
            old, new = baseline['events'][:N], test['events']
            m = test['mech']
            diff = np.flatnonzero((old != new).any(axis=1))
            for y in (old, new):
                start = np.flatnonzero(y[:, segment+12])
                early = np.flatnonzero(y[:start[0] if start.size else N, segment+3])
                print(file.stem, segment, 'before' if start.size else 'censored', early)
            if not diff.size:
                continue
            t = int(diff[0])
            assert t > 0
            np.testing.assert_array_equal(np.flatnonzero(old[t] != new[t]), [segment+3])
            print(t, 'sensor old/new', old[t, segment+3], new[t, segment+3],
                  'a', m[t,9:], 'delta', m[t,9:]-m[t-1,9:],
                  'g', min(1.,1000*m[t,4]), 'new g', m[t,5],
                  'wall', m[t,7], 'forward', m[t,6])


if __name__ == '__main__':
    prefix(2)
    prefix(3)
