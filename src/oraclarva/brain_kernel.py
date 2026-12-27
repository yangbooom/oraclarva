"""Compiled (numba) inner loop for ``brain_sim.simulate``.

Same dynamics as the numpy reference loop: Shiu LIF, g frozen while
refractory, delay ring buffer, Poisson inputs, background input and the
dopamine-gated KC->MBON rule.  Only the random-number stream differs, so runs
are statistically, not bitwise, equivalent to the reference engine.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def init_state(n, delay, v0, n_kc, n_dan, bg_prob, seed):
    """Fresh state; seeds the (process-global) numba RNG."""
    np.random.seed(seed)
    # Background Bernoulli(p) input per step is generated exactly via
    # geometric inter-event gaps, so no random draw is needed on quiet steps.
    bg_next = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    for i in range(n):
        if bg_prob[i] > 0.0:
            bg_next[i] = np.random.geometric(min(bg_prob[i], 1.0)) - 1
    return (
        np.full(n, v0), np.zeros(n), np.zeros(n, dtype=np.int32), np.zeros((delay, n)), bg_next,
        np.zeros(n_kc), np.zeros(n_dan),
    )


@njit(cache=True)
def indexed_draw(seed, step, neuron):
    """Host diagnostic, same upper 53 bits as native/probe_draw.hpp."""
    tag = seed | ((step >> 20) << 30)
    x = (np.uint64(tag) << np.uint64(32)) | (np.uint64(step & 0xfffff) << np.uint64(12)) | np.uint64(neuron)
    x += np.uint64(0x9e3779b97f4a7c15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return float((x ^ (x >> np.uint64(31))) >> np.uint64(11)) / (1 << 53)


@njit(cache=True)
def record_gate(probe, connected, dan_tr, kc_tr, threshold):
    """Read-only observer of DAN peaks at ticks eligible for KC depression."""
    for d in range(dan_tr.size):
        value = dan_tr[d]
        probe[0,d] = max(probe[0,d], value)
        if value > threshold:
            probe[1,d] += 1
        if value > probe[2,d]:
            for kc in range(kc_tr.size):
                if connected[d,kc] and kc_tr[kc] > 1e-12:
                    probe[2,d] = value
                    break


@njit(cache=True)
def apportion(out, kc, m, delta, trace, threshold, modulation, total):
    for d in range(trace.size):
        if trace[d] > threshold:
            out[d, kc, m] += delta * ((trace[d] - threshold) * modulation[d, m] / total)


@njit(cache=True)
def run_kernel(
    step0, step1, delay, refractory, decay_g, k_mbr, v0, v_th,
    indptr, indices, data,
    stim_neuron, stim_prob, stim_weight, stim_start, stim_stop,
    bg_prob, bg_weight,
    late_step, bin_steps,
    plastic, kc_local, dan_local, mbon_idx, km, modulation,
    eta_dt, da_threshold, kc_decay, dan_decay, learn,
    v, g, ref, ring, bg_next, kc_tr, dan_tr, counts, late, per_bin, indexed=None, timing_probe=None, replay_start=35000, gate_probe=None, credit_probe=None, kc_bins=None, voltage_probe=None,
):
    """Advance the state (modified in place) from absolute step0 to step1."""
    n = indptr.size - 1
    if timing_probe is not None:
        recording, shifting, origin, pulses, schedule = timing_probe
        width = pulses.shape[1]
        if (recording == shifting or origin not in (0, 70000) or
                replay_start not in (0, 35000, 70000) or
                step0 != 0 or step1 != 100000 or stim_neuron.size != 12+2*width or
                width not in (4, 10) or pulses.shape[0] != 20000 or schedule.shape != (step1, 1+(n+63)//64)):
            raise ValueError("invalid timing probe layout")
        for j in range(6, 6+2*width):
            onset = 0 if j < 6+width else 70000
            if (stim_start[j] != onset or stim_stop[j] != onset+20000 or
                    (stim_prob[j] > 0 and onset != origin) or
                    (width == 4 and onset == origin and stim_prob[j] <= 0) or
                    stim_neuron[j] != stim_neuron[6+(j-6)%width] or
                    stim_weight[j] != stim_weight[6+(j-6)%width]):
                raise ValueError("invalid timing probe stimulus")
    n_kc = km.shape[0]
    n_mb = km.shape[1]
    n_dan = modulation.shape[0]
    if kc_bins is not None:
        if not plastic or step0 != 0 or step1 != 100000 or kc_bins.shape != (200, n_kc):
            raise ValueError("invalid training KC bins")
    if credit_probe is not None:
        if not plastic or not learn or credit_probe.shape != (n_dan, n_kc, n_mb):
            raise ValueError("invalid credit probe")
    if voltage_probe is not None:
        cell, log = voltage_probe
        if (not plastic or not 0 <= cell < n or dan_local[cell] < 0
                or log.shape != (step1-step0, 4)):
            raise ValueError("invalid DAN voltage probe")
    if gate_probe is not None:
        if (not plastic or not learn or gate_probe[0].shape != (3, n_dan)
                or gate_probe[1].shape != (n_dan, n_kc)):
            raise ValueError("invalid learning gate probe")
    fired = np.empty(n, dtype=np.int64)

    for step in range(step0, step1):
        slot = step % delay
        for s in range(stim_neuron.size):
            if stim_start[s] <= step < stim_stop[s]:
                draw = (np.random.random() if indexed is None else
                        indexed_draw(indexed[0], step, stim_neuron[s]))
                if timing_probe is not None:
                    # Host diagnostic. Keep both original reinforcement windows.
                    record, shift, start, hits, audit = timing_probe
                    if 6 <= s < 6+2*hits.shape[1]:
                        if record and draw < stim_prob[s]:
                            hits[step-start, (s-6)%hits.shape[1]] = 1
                        if shift:
                            continue
                    elif draw < stim_prob[s]:
                        audit[step, 0] |= 1 << s
                if draw < stim_prob[s]:
                    g[stim_neuron[s]] += stim_weight[s]
        if timing_probe is not None:
            record, shift, start, hits, audit = timing_probe
            if shift and replay_start <= step < replay_start+20000:
                for j in range(hits.shape[1]):
                    if hits[step-replay_start,j]:
                        g[stim_neuron[6+j]] += stim_weight[6+j]
        nf = 0
        for i in range(n):
            g[i] += ring[slot, i]
            ring[slot, i] = 0.0
            if bg_next[i] <= step:
                if (indexed is None or indexed[1][i] == 1.0 or
                        indexed_draw(indexed[0] ^ 0x80000000, step, i) < indexed[1][i]):
                    g[i] += bg_weight
                if timing_probe is not None:
                    timing_probe[4][step,1+i//64] |= np.uint64(1) << np.uint64(i%64)
                bg_next[i] = step + np.random.geometric(min(bg_prob[i], 1.0))
            if ref[i] == 0:
                v[i] += k_mbr * (v0 - v[i] + g[i])
                g[i] *= decay_g
                if v[i] >= v_th:
                    v[i] = v0
                    g[i] = 0.0
                    ref[i] = refractory
                    fired[nf] = i
                    nf += 1
            else:
                ref[i] -= 1
        if nf:
            if per_bin.size:
                per_bin[min(step // bin_steps, per_bin.size - 1)] += nf
            for f in range(nf):
                j = fired[f]
                counts[j] += 1
                if step >= late_step:
                    late[j] += 1
                for k in range(indptr[j], indptr[j + 1]):
                    ring[slot, indices[k]] += data[k]
                if plastic:
                    kc = kc_local[j]
                    if kc >= 0:
                        for m in range(n_mb):
                            ring[slot, mbon_idx[m]] += km[kc, m]
                        kc_tr[kc] += 1.0
                        if kc_bins is not None:
                            kc_bins[step // 500, kc] += 1
                    d = dan_local[j]
                    if d >= 0:
                        dan_tr[d] += 1.0
        if plastic:
            if learn:
                if gate_probe is not None:
                    record_gate(gate_probe[0], gate_probe[1], dan_tr, kc_tr, da_threshold)
                any_da = False
                for d in range(n_dan):
                    if dan_tr[d] > da_threshold:
                        any_da = True
                        break
                if any_da:
                    da = np.zeros(n_mb)
                    for d in range(n_dan):
                        e = dan_tr[d] - da_threshold
                        if e > 0.0:
                            for m in range(n_mb):
                                da[m] += e * modulation[d, m]
                    for kc in range(n_kc):
                        if kc_tr[kc] > 1e-12:
                            for m in range(n_mb):
                                f = 1.0 - eta_dt * kc_tr[kc] * da[m]
                                if f < 0.0:
                                    f = 0.0
                                old = km[kc, m]
                                km[kc, m] *= f
                                if credit_probe is not None and km[kc, m] != old:
                                    apportion(credit_probe, kc, m, km[kc, m] - old,
                                              dan_tr, da_threshold, modulation, da[m])
            if voltage_probe is not None:
                cell, log = voltage_probe
                row = step-step0
                log[row,0] = v[cell]
                log[row,1] = ref[cell]
                log[row,2] = g[cell]
                log[row,3] = dan_tr[dan_local[cell]]
            for kc in range(n_kc):
                kc_tr[kc] *= kc_decay
            for d in range(n_dan):
                dan_tr[d] *= dan_decay
