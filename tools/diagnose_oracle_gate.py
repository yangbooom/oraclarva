"""DIAGNOSTIC ONLY, not part of the model: replace the PDM-DN gate input with an
ideal odor-decrease signal (Poisson, rate = 2*clip(6.35 - K*dC/dt, 0, 100), dC/dt
low-passed 0.3 s) to test whether the body + cast generator can navigate at all.
Set K with ORACLE_K. Same body flags as run_brain_chemotaxis.py."""
import os, sys, json, numpy as np
from math import exp
sys.path.insert(0, 'tools'); sys.path.insert(0, 'src')
import run_brain_chemotaxis as rc, run_brain_odor_navigation as nav
from concurrent.futures import ProcessPoolExecutor

K = float(os.environ.get('ORACLE_K', '250'))
class OracleLoop(nav.BrainLoop):
    def descending(self, time_s, dt_s, fs):
        out = super().descending(time_s, dt_s, fs)
        c = 0.5 * (fs.left_intensity + fs.right_intensity)
        if not hasattr(self, '_c'):
            self._c, self._d, self._rng = c, 0.0, np.random.default_rng(self.seed + 99)
        a = 1.0 - exp(-dt_s / 0.3)
        d = (c - self._c) / dt_s; self._c = c
        self._d += a * (d - self._d)
        rate = 2 * min(100.0, max(0.0, 6.35 - K * self._d))
        n = int(self._rng.poisson(rate * dt_s))
        self.pdm_per_ms[-1] = n
        self.pending_side['gate'] = n
        if 'descending:SEZ-DN1' in self.pending:
            self.pending['descending:SEZ-DN1'] = n
        return out

def init(*a):
    os.environ['ORACLE_K'] = str(K)
    nav.BrainLoop = OracleLoop
    rc._setup(*a)

def main():
    argv = sys.argv[1:]
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--out'); p.add_argument('--fit'); p.add_argument('--bearings', nargs='+'); p.add_argument('--seeds', type=int, nargs='+'); p.add_argument('--duration-s', type=float); p.add_argument('--gradient', type=float)
    a, rest = p.parse_known_args(argv)
    q = argparse.ArgumentParser()
    for x in ('--steering-current-a', '--forward-current-a', '--mdn-current-a'): q.add_argument(x, type=float)
    q.add_argument('--pdm-input-gain', type=float); nav.add_body_args(q); b = q.parse_args(rest)
    params = dict(duration_s=a.duration_s, gradient=a.gradient, baseline=0.5, turn_gap_s=2.0, orn_max_hz=150.0, steering_current_a=b.steering_current_a, forward_current_a=b.forward_current_a, mdn_current_a=b.mdn_current_a)
    params.update(nav.body_params(b)); params['cast_body'] = True
    jobs = [(s, float(x), params) for x in a.bearings for s in a.seeds]
    with ProcessPoolExecutor(int(os.environ.get('ORACLE_WORKERS', '4')), initializer=init, initargs=(a.fit, 100.0, 6.0, b.pdm_input_gain)) as pool:
        rows = list(pool.map(rc.run_one, jobs))
    summ = rc.summarize(rows)
    json.dump({'K': K, 'summary': summ, 'runs': rows}, open(a.out, 'w'))
    ni = {k: v['navigation_index_mean'] for k, v in summ.items()}
    ni1 = {k: v.get('navigation_index_1s_mean') for k, v in summ.items()}
    print('K', K, 'NI', ni, 'mean %.3f' % (sum(ni.values()) / len(ni)), 'NI_1s', ni1,
          'up/down', summ.get('0.0', {}).get('turn_rate_up_per_min'), summ.get('180.0', {}).get('turn_rate_down_per_min'))
if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    main()
