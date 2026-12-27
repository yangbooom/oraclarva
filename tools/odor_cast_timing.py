"""Paired PDM interventions on frozen histories, without motor feedback."""
from matched_odor_cross import DEST, ORDERS, ix, np, json, ThreadPoolExecutor, Path, subprocess, tempfile
from collections import Counter
from itertools import product


def classify(x, t):
    prefix = x[:t+1]
    for name, idx in [('recent', [1, 0]), ('earlier', [0, 1])]:
        if np.array_equal(prefix[:, 4:6], prefix[:, idx]):
            return name
    return 'mixed'


def run(exe, key):
    s, o, k, odor, donor, g = key
    def read(group):
        with np.load(DEST/f'{s}-{o}-{k}-{group}-{odor}-{donor}.npz') as z:
            return str(z['history']), z['events'][:, [0, 1, 4, 5, 6]].astype(np.int64)
    h, a = read(g)
    hb, b = read('omit')
    assert h == hb
    pair = np.stack([a, b], axis=1)
    flags = pair[:, :, 3] + 2*pair[:, :, 4]
    diff = np.flatnonzero(flags[:, 0] != flags[:, 1])
    t = int(diff[0]) if len(diff) else -1
    path = ix.base.ROOT/f'data/local/research98/seed{s}/cast'
    raw = subprocess.check_output([exe, path, str(max(0, t-499))], input=pair[:, :, :3].tobytes())
    x = np.frombuffer(raw, np.float64).reshape(20000, 8)
    np.testing.assert_array_equal(x[:, :2], flags)
    np.testing.assert_array_equal(x[:, 2:4], flags[:, ::-1])
    counts = pair[:, :, 3:].sum((0, 2))
    row = dict(key=key, first=t, casts=counts.tolist(), pdm=pair[:, :, 2].sum(0).tolist(),
               split='silent' if not flags.any() else 'same')
    if t >= 0:
        side = np.sign(pair[t, 0, 3:].sum()-pair[t, 1, 3:].sum())
        row.update(split=classify(x, t), gate=float(side*(x[t, 6]-x[t, 7])),
                   total=int(side*(a[:, 2].sum()-b[:, 2].sum())), lead=int(side))
    return row


if __name__ == '__main__':
    native = ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as pool:
        exe = Path(tmp)/'probe'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off',
                        *(native/f'{n}.cpp' for n in ('lif_core','mobile_cast','odor_cast_timing')),
                        '-o',exe], check=True)
        rows = list(pool.map(lambda k: run(exe, k), product(range(6), ORDERS, (-1,1), 'AB','AB',('A+','B+'))))
    assert len(rows)==192
    (DEST/'timing.json').write_text(json.dumps(rows))
    print(Counter(r['split'] for r in rows))
    print(Counter((r['lead'], np.sign(r['gate']), np.sign(r['total']), r['casts'][0]==r['casts'][1])
                  for r in rows if r['first']>=0))
