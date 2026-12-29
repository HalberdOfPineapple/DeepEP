"""Numbers for the blind case studies, computed from the recorded files only (run.pt, nvlink.json).

Every quantity used by blind_analyze.py is computed here, once, for the baseline and for each case. Nothing here
reads the sealed truth. Definitions are in the docstrings; blind_analyze.py repeats them in plain words.
"""
import json, os, sys, statistics as st
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import traceload, trace_layout as TL

HOST_GPU = [4, 5, 6, 7]                       # rank r runs on host GPU HOST_GPU[r] (attack.py sets CUDA_VISIBLE_DEVICES=4,5,6,7)
KEEP_ARGS = None                              # every field left in args after scrubbing is compared


def med(xs):
    xs = [x for x in xs if x == x]
    return st.median(xs) if xs else float('nan')


def host_to_gpu(h, m0, m1):
    """Map host perf_counter_ns h onto this GPU's clock: straight line through the two timer-kernel samples."""
    (h0, g0, _), (h1, g1, _) = m0, m1
    return g0 + (h - h0) * (g1 - g0) / (h1 - h0)


def gpu_to_host(g, m0, m1):
    (h0, g0, _), (h1, g1, _) = m0, m1
    return h0 + (g - g0) * (h1 - h0) / (g1 - g0)


def nvlink(path):
    """NVLink bytes moved during the whole recording, per host GPU: after − before, in KiB (summed over 18 links)."""
    j = json.load(open(path))
    return {int(g): dict(tx=j['after'][g]['tx'] - j['before'][g]['tx'], rx=j['after'][g]['rx'] - j['before'][g]['rx']) for g in j['before']}, j['wall_s']


def analyse(run_dir):
    run = traceload.load(os.path.join(run_dir, 'run.pt'))
    NR, nrep, K = run['NR'], run['nrep'], run['args']['topk']
    out = dict(args=run['args'], time=run['raw']['time'], NR=NR, nrep=nrep, sms=run['sms'])
    out['nvl'], out['wall_s'] = nvlink(os.path.join(run_dir, 'nvlink.json'))
    R = {}
    for r in range(NR):
        g = run['ranks'][r]
        R[r] = dict(kineto_us=g['t_untraced_s'] * 1e6, kineto_traced_us=g['t_traced_s'] * 1e6, dst_counts=g['dst_counts'].tolist(),
                    k_mean=g['k_mean'], topk_idx=g['topk_idx'], reps=[])
    for i in range(nrep):
        call = {r: run['ranks'][r]['reps'][i]['host']['call'] for r in range(NR)}
        c0 = min(call.values())
        for r in range(NR):
            rep = run['ranks'][r]['reps'][i]; h = rep['host']; ph = traceload.phase_durations(rep)
            on0 = lambda v: traceload.to_rank0_clock(run, i, r, v)
            call_g = host_to_gpu(h['call'], h['map0'], h['map1'])
            end_h = gpu_to_host(ph['end'], h['map0'], h['map1'])
            # loop records
            parts = traceload.token_parts(rep)
            lat, dst, li, ld = traceload.lane_latencies(rep, K)
            rel = ph['open_release']
            done = np.sort(ld.astype(np.int64))
            stamps = np.concatenate([[rel], done]) if len(done) else np.array([rel])
            gaps = np.diff(stamps) / 1e3
            w = rep['warp']; w = w[w[:, 1] > 0]
            smid = (w[:, 3] >> 32).numpy(); wdone = (w[:, 1].numpy() - rel) / 1e3
            per_sm = {int(s): float(wdone[smid == s].max()) for s in np.unique(smid)}
            clocks = run['raw']['ranks'][r]['clocks'][i]
            drift = max(abs(clocks['before']['offset'][(r, y)] - clocks['after']['offset'][(r, y)]) for y in range(NR) if y != r) / 1e3
            R[r]['reps'].append(dict(
                # phases inside the kernel (µs), from traceload.phase_durations
                A_us=ph['A_us'], A_wait_us=ph['A_wait_us'], B_us=ph['B_us'], data_us=ph['data_us'], tail_us=ph['tail_us'],
                E_us=ph['E_wait_us'], F_us=ph['F_us'], span_us=ph['span_us'],
                # outside the kernel (µs)
                launch_us=(ph['entry'] - call_g) / 1e3,                       # host call -> kernel entry (mapped, ± probe width)
                call_to_ret_us=(h['ret'] - h['call']) / 1e3,                  # host clock only
                end_to_sync_us=(h['sync'] - end_h) / 1e3,                     # kernel end (mapped to host) -> cuda.synchronize returned
                call_lag_us=(h['call'] - c0) / 1e3,                           # host clock, shared by all processes
                entry0=on0(ph['entry']), arrive0=on0(ph['open_arrive']), release0=on0(ph['open_release']),
                lastwarp0=on0(ph['last_warp_done']), close0=on0(ph['close_release']), end0=on0(ph['end']),
                call0=on0(call_g),
                probe_us=(h['map0'][2] / 1e3, h['map1'][2] / 1e3),            # half-width of the tightest of 50 timer-kernel brackets
                drift_us=drift, rtt_ns=[clocks['before']['rtt'][(r, y)] for y in range(NR) if y != r],
                c1=float(np.median(parts['slot_wait'])) / 1e3, c2=float(np.median(parts['prepare'])) / 1e3, c3=float(np.median(parts['issue'])) / 1e3,
                lat_by_dst={d: (float(np.median(lat[dst == d])) / 1e3, float(np.percentile(lat[dst == d], 99)) / 1e3) for d in range(NR) if (dst == d).any()},
                first_done_us=float(gaps[0]) if len(gaps) else float('nan'), max_gap_us=float(gaps.max()) if len(gaps) else float('nan'),
                n_stores=int(len(done)), per_sm=per_sm,
                progress=((done - rel) / 1e3)))
        lag = {r: R[r]['reps'][i]['entry0'] for r in range(NR)}; e0 = min(lag.values())
        for r in range(NR): R[r]['reps'][i]['entry_lag_us'] = (lag[r] - e0) / 1e3
    out['R'] = R
    return out


def summary(A):
    """Per-rank medians over the repeats, the form used in the tables."""
    S = {}
    for r, x in A['R'].items():
        reps = x['reps']; m = lambda k: med([rp[k] for rp in reps])
        S[r] = {k: m(k) for k in ('A_wait_us', 'A_us', 'B_us', 'data_us', 'tail_us', 'E_us', 'F_us', 'span_us', 'launch_us', 'call_to_ret_us', 'end_to_sync_us',
                                  'call_lag_us', 'entry_lag_us', 'c1', 'c2', 'c3', 'first_done_us', 'max_gap_us', 'drift_us')}
        S[r]['range'] = {k: (min(rp[k] for rp in reps), max(rp[k] for rp in reps)) for k in S[r]}
        S[r]['probe_us'] = med([p for rp in reps for p in rp['probe_us']])
        S[r]['probe_max_us'] = max(p for rp in reps for p in rp['probe_us'])
        S[r]['lat_med'] = {d: med([rp['lat_by_dst'][d][0] for rp in reps if d in rp['lat_by_dst']]) for d in range(A['NR'])}
        S[r]['lat_p99'] = {d: med([rp['lat_by_dst'][d][1] for rp in reps if d in rp['lat_by_dst']]) for d in range(A['NR'])}
        S[r]['max_gap_max'] = max(rp['max_gap_us'] for rp in reps)
        S[r]['kineto_us'] = x['kineto_us']; S[r]['dst_counts'] = x['dst_counts']; S[r]['k_mean'] = x['k_mean']
    return S


def remote_copies(A):
    """Token copies each GPU sends to / receives from the other GPUs in one dispatch (a token is counted once per destination GPU)."""
    NR = A['NR']; dc = {r: A['R'][r]['dst_counts'] for r in range(NR)}
    sent = {r: sum(dc[r]) - dc[r][r] for r in range(NR)}
    recv = {r: sum(dc[s][r] for s in range(NR) if s != r) for r in range(NR)}
    return sent, recv


if __name__ == '__main__':
    base = analyse(os.path.join(HERE, 'baseline')); Sb = summary(base)
    for c in sorted(os.listdir(os.path.join(HERE, 'cases'))):
        A = analyse(os.path.join(HERE, 'cases', c)); S = summary(A)
        print('==', c, 'sms', A['sms'], 'args diff', {k: (base['args'].get(k), v) for k, v in A['args'].items() if base['args'].get(k) != v})
        for r in range(4):
            s, b = S[r], Sb[r]
            print(f" r{r} kin {b['kineto_us']:.0f}->{s['kineto_us']:.0f} Aw {b['A_wait_us']:.0f}->{s['A_wait_us']:.0f} B {b['B_us']:.0f}->{s['B_us']:.0f} C {b['data_us']:.0f}->{s['data_us']:.0f} E {b['E_us']:.0f}->{s['E_us']:.0f} "
                  f"launch {b['launch_us']:.0f}->{s['launch_us']:.0f} callLag {b['call_lag_us']:.0f}->{s['call_lag_us']:.0f} entryLag {b['entry_lag_us']:.0f}->{s['entry_lag_us']:.0f} "
                  f"probe {b['probe_us']:.1f}->{s['probe_us']:.1f} c123 {s['c1']:.1f}/{s['c2']:.1f}/{s['c3']:.1f} (b {b['c1']:.1f}/{b['c2']:.1f}/{b['c3']:.1f}) gap {b['max_gap_us']:.0f}->{s['max_gap_us']:.0f} max {s['max_gap_max']:.0f} first {b['first_done_us']:.1f}->{s['first_done_us']:.1f} "
                  f"ret {b['call_to_ret_us']:.0f}->{s['call_to_ret_us']:.0f} sync {b['end_to_sync_us']:.0f}->{s['end_to_sync_us']:.0f}")
        nb, nc = base['nvl'], A['nvl']
        print('  nvl KiB excess', {g: (nc[g]['tx'] - nb[g]['tx'], nc[g]['rx'] - nb[g]['rx']) for g in nb}, 'ratio', {g: round(nc[g]['tx'] / nb[g]['tx'], 3) for g in nb})
        print('  lat med r0', {d: round(v, 2) for d, v in S[0]['lat_med'].items()}, 'base', {d: round(v, 2) for d, v in Sb[0]['lat_med'].items()})
