"""Build report.html for E5 from results/*.pt.

E5 ran seven configurations (e5_sweep.py). They answer four separate questions, so the report has four test
sections. Test 2 and Test 3 use the same two runs (background on GPU 4 only) but ask different questions and use
different stamps. A test's section uses only that test's numbers; section 7 is the only place where the tests meet.
"""
import os, sys, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, traceload as TLD, trace_layout as TL
from viz import PALETTE, MUTED

# Process GPU index -> host GPU number. e5_sweep.py runs through common/sweep.py, whose default is
# CUDA_VISIBLE_DEVICES=4,5,6,7 (the variable is not stored in the .pt files).
HOST = [4, 5, 6, 7]
G = lambda r: f'GPU {HOST[r]}'
OTH = f'GPUs {HOST[1]}–{HOST[3]}'
K = 8
CASES = ['none', 'copy_all', 'gemm_all', 'copy_rank0', 'gemm_rank0', 'none_tok256', 'copy_all_tok256']

# Standalone time of one background kernel.
# - copy: measured inside every run with CUDA events (10 back-to-back copies, before the traced repeats); read from the .pt.
# - GEMM: the in-run measurement is not usable. It averages 10 calls that include the first cuBLAS call of the process
#   (handle creation and kernel selection), so it records 7.0-7.3 ms per GEMM. The value below was typed into the
#   script by hand; it is NOT stored in the results files. It agrees with an estimate (2*2048^3 FLOP at ~640 TFLOP/s).
GEMM_US_CONSTANT = 27.0


# =====================================================================================================
# Load every run into per-GPU, per-repeat numbers
# =====================================================================================================
def load_case(name):
    run = TLD.load(os.path.join(HERE, 'results', name + '.pt')); NR = run['NR']; raw = run['raw']
    ranks = {}
    for r in range(NR):
        d = dict(slot=[], prep=[], issue=[], iter=[], atomic=[], tok_lat=[], tok_has0=[], reps=[], n_lanes=0, n_self=0)
        for i, rep in enumerate(run['ranks'][r]['reps']):
            tp = TLD.token_parts(rep)
            d['slot'] += tp['slot_wait'].tolist(); d['prep'] += tp['prepare'].tolist(); d['issue'] += tp['issue'].tolist(); d['iter'] += tp['iteration'].tolist()
            d['atomic'] += TLD.atomic_latencies(rep, K).tolist()
            # store latency per lane = (wait return at the next loop top) - (store issue). All lanes of one token record the
            # same two stamps (checked below), so this is one number per token: we keep one value per token.
            rec = rep['tok']; li = rec[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + K].numpy(); ld = rec[:, TL.T_LANE_DONE:TL.T_LANE_DONE + K].numpy()
            dst = rec[:, TL.T_LANE_DST:TL.T_LANE_DST + K].numpy(); m = (li > 0) & (ld > 0)
            lat = np.where(m, ld - li, -1).astype(float)
            spread = np.where(m, lat, -np.inf).max(1) - np.where(m, lat, np.inf).min(1)
            assert (spread[m.any(1)] == 0).all(), 'lanes of one token disagree: the per-token simplification is invalid'
            d['n_lanes'] += int(m.sum()); d['n_self'] += int(((dst == r) & m).sum())
            ok = m.any(1); d['tok_lat'] += lat.max(1)[ok].tolist(); d['tok_has0'] += ((dst == 0) & m).any(1)[ok].tolist()
            ph = TLD.phase_durations(rep); h = raw['ranks'][r]['host_ts'][i]
            d['reps'].append(dict(span=ph['span_us'], data=ph['data_us'], open_w=ph['A_wait_us'], close_w=ph['E_wait_us'],
                                  ent_to_H=(ph['notify_h'] - ph['entry']) / 1e3, call=h['call'], ret=h['ret'], sync=h['sync']))
        g = raw['ranks'][r]
        d['kineto_us'] = g['t_untraced_s'] * 1e6; d['kineto_traced_us'] = g['t_traced_s'] * 1e6; d['bg'] = g['bg']
        ranks[r] = d
    a = run['args']
    return dict(name=name, NR=NR, T=run['T'], nrep=run['nrep'], ranks=ranks, args=a, time=raw['time'],
                bg=a['bg'], bg_ranks=a['bg_ranks'], bg_iters=a['bg_iters'], dst_counts=[run['ranks'][r]['dst_counts'].tolist() for r in range(NR)],
                k_mean=[run['ranks'][r]['k_mean'] for r in range(NR)])


C = {n: load_case(n) for n in CASES}
NR = C['none']['NR']; ALL = list(range(NR)); REST = [1, 2, 3]


def pool(c, key, ranks):
    xs = []
    for r in ranks: xs += c['ranks'][r][key]
    return xs


def P(c, key, ranks, p): return viz.pct(pool(c, key, ranks), p)
def reps(c, key, ranks): return [rp[key] for r in ranks for rp in c['ranks'][r]['reps']]
def med_rep(c, key, ranks): return statistics.median(reps(c, key, ranks))
def us(x): return x / 1e3
def ntok(c, ranks): return len(pool(c, 'iter', ranks))


# =====================================================================================================
# Setup numbers: background kernel time, Kineto reference, does the background outlast the dispatch?
# =====================================================================================================
copy_ms = [C[n]['ranks'][r]['bg']['ms_each'] * 1e3 for n in ('copy_all', 'copy_rank0', 'copy_all_tok256') for r in ALL if C[n]['ranks'][r]['bg']['on']]
gemm_ms = [C[n]['ranks'][r]['bg']['ms_each'] for n in ('gemm_all', 'gemm_rank0') for r in ALL if C[n]['ranks'][r]['bg']['on']]
kin = {n: [C[n]['ranks'][r]['kineto_us'] for r in ALL] for n in CASES}
kin_on = {n: [C[n]['ranks'][r]['kineto_traced_us'] for r in ALL] for n in CASES}
probe_cost = [(kin_on[n][r] / kin[n][r] - 1) * 100 for n in CASES for r in ALL]
sync_after_call = {n: [(rp['sync'] - rp['call']) / 1e3 for r in ALL for rp in C[n]['ranks'][r]['reps'] if C[n]['ranks'][r]['bg']['on'] or n.startswith('none')] for n in CASES}
setup_rows = []
for n in CASES:
    c = C[n]
    bgtxt = {'none': 'none', 'copy': '32 MB copy', 'gemm': '2048³ GEMM'}[c['bg']]
    where = '—' if c['bg'] == 'none' else ('all four GPUs' if c['bg_ranks'] == 'all' else f'{G(0)} only')
    setup_rows.append([n, f'{c["T"]:,}', bgtxt, where, '—' if c['bg'] == 'none' else str(c['bg_iters']), str(c['nrep']),
                       f'{min(kin[n]):.1f}–{max(kin[n]):.1f}', f'{min(sync_after_call[n]):.0f}–{max(sync_after_call[n]):.0f}', c['time'][11:16]])

# =====================================================================================================
# Test 1: background on all four GPUs, 4,096 tokens
# =====================================================================================================
T1 = ['none', 'copy_all', 'gemm_all']
T1N = {'none': 'no background', 'copy_all': 'copies on all GPUs', 'gemm_all': 'GEMMs on all GPUs'}
T1S = {'none': 'none', 'copy_all': 'copies', 'gemm_all': 'GEMMs'}
t1 = {n: dict(c1=us(P(C[n], 'slot', ALL, 50)), c2=us(P(C[n], 'prep', ALL, 50)), c3=us(P(C[n], 'issue', ALL, 50)), it=us(P(C[n], 'iter', ALL, 50)),
              c1_99=us(P(C[n], 'slot', ALL, 99)), c2_99=us(P(C[n], 'prep', ALL, 99)), c3_99=us(P(C[n], 'issue', ALL, 99)), it_99=us(P(C[n], 'iter', ALL, 99)),
              at=P(C[n], 'atomic', ALL, 50), at_99=P(C[n], 'atomic', ALL, 99), lat=us(P(C[n], 'tok_lat', ALL, 50)),
              data=med_rep(C[n], 'data', ALL), data_min=min(reps(C[n], 'data', ALL)), data_max=max(reps(C[n], 'data', ALL)),
              span=med_rep(C[n], 'span', ALL)) for n in T1}
def rat(n, k): return t1[n][k] / t1['none'][k]
t1_rows = [[T1N[n], f'{t1[n]["c1"]:.1f} / {t1[n]["c1_99"]:.1f}', f'{t1[n]["c2"]:.1f} / {t1[n]["c2_99"]:.1f}', f'{t1[n]["c3"]:.1f} / {t1[n]["c3_99"]:.1f}',
            f'{t1[n]["it"]:.1f}', f'{t1[n]["at"]:.0f} / {t1[n]["at_99"]:.0f}', f'{t1[n]["data"]:.0f} ({t1[n]["data_min"]:.0f}–{t1[n]["data_max"]:.0f})', f'{t1[n]["span"]:.0f}'] for n in T1]
t1_ratio_rows = [[T1N[n]] + [f'×{rat(n, k):.2f}' for k in ('c1', 'c2', 'c3', 'it', 'data')] for n in T1[1:]]

f, axs = viz.fig(9.4, 3.5, ncols=2, gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]; x = np.arange(3); w = 0.26
for k, (key, lab, col) in enumerate([('c1', 'C1 wait for previous stores', PALETTE[3]), ('c2', 'C2 load token', PALETTE[0]), ('c3', 'C3 issue stores', PALETTE[1])]):
    ys = [t1[n][key] for n in T1]
    ax.bar(x + (k - 1) * w, ys, w, color=col, label=lab)
    for xi, y in zip(x, ys): ax.annotate(f'{y:.1f}', (xi + (k - 1) * w, y), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels([T1S[n] for n in T1]); ax.set_ylabel('median per token (µs)'); ax.set_ylim(0, 19)
ax.set_title('(a) The three steps of one token'); ax.legend(fontsize=7.5, loc='upper left', ncol=1)
ax = axs[1]
for i, n in enumerate(T1):
    for r in ALL:
        ys = [rp['data'] for rp in C[n]['ranks'][r]['reps']]
        ax.scatter(np.full(len(ys), i) + (r - 1.5) * 0.12, ys, s=16, color=PALETTE[r], label=G(r) if i == 0 else None, zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels([T1S[n] for n in T1]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(450, 900)
ax.set_ylabel('data phase (µs)'); ax.set_title('(b) Data phase, every GPU and repeat'); ax.legend(fontsize=7.5, loc='upper right', ncol=2)
fig_t1 = viz.to_svg(f)

# =====================================================================================================
# Test 2: background on GPU 4 only, effect inside the kernel
# =====================================================================================================
T2 = ['none', 'copy_rank0', 'copy_all']
def grp(n, ranks): return dict(it=us(P(C[n], 'iter', ranks, 50)), c1=us(P(C[n], 'slot', ranks, 50)), c2=us(P(C[n], 'prep', ranks, 50)), c3=us(P(C[n], 'issue', ranks, 50)),
                               data=med_rep(C[n], 'data', ranks), close=med_rep(C[n], 'close_w', ranks))
t2 = {(n, g): grp(n, rk) for n in ('none', 'copy_rank0', 'copy_all', 'gemm_rank0', 'gemm_all') for g, rk in (('g0', [0]), ('rest', REST))}
T2N = {'none': 'no background', 'copy_rank0': f'copies on {G(0)} only', 'copy_all': 'copies on all GPUs', 'gemm_rank0': f'GEMMs on {G(0)} only', 'gemm_all': 'GEMMs on all GPUs'}
t2_rows = []
for n in ('none', 'copy_rank0', 'copy_all', 'gemm_rank0', 'gemm_all'):
    for g, gl in (('g0', G(0)), ('rest', OTH)):
        v = t2[(n, g)]
        t2_rows.append([T2N[n], gl, f'{v["c1"]:.1f}', f'{v["c2"]:.1f}', f'{v["c3"]:.1f}', f'{v["it"]:.1f}', f'{v["data"]:.0f}', f'{v["close"]:.0f}'])
# token store latency on GPUs 5-7: tokens that include GPU 4 among their destinations vs tokens that do not
def split(n):
    lat = np.array(pool(C[n], 'tok_lat', REST)); has = np.array(pool(C[n], 'tok_has0', REST), dtype=bool)
    return dict(w=us(viz.pct(lat[has], 50)), wo=us(viz.pct(lat[~has], 50)), w99=us(viz.pct(lat[has], 99)), wo99=us(viz.pct(lat[~has], 99)), nw=int(has.sum()), nwo=int((~has).sum()))
t2s = {n: split(n) for n in ('none', 'copy_rank0', 'gemm_rank0')}
t2s_rows = [[T2N[n], f'{t2s[n]["w"]:.1f} / {t2s[n]["w99"]:.1f}', f'{t2s[n]["wo"]:.1f} / {t2s[n]["wo99"]:.1f}', f'{t2s[n]["nw"]:,} / {t2s[n]["nwo"]:,}'] for n in t2s]
r_it = {(n, g): t2[(n, g)]['it'] / t2[('none', g)]['it'] for n in ('copy_rank0', 'copy_all', 'gemm_rank0', 'gemm_all') for g in ('g0', 'rest')}

# prediction figure: sender-side vs receiver-side, compared with the measurement (copies)
f, axs = viz.fig(9.6, 3.3, ncols=3, sharey=True)
bars = [('only 4\nbusy', 'g0', 'copy_rank0'), ('all\nbusy', 'g0', 'copy_all'),
        ('only 4\nbusy', 'rest', 'copy_rank0'), ('all\nbusy', 'rest', 'copy_all')]
SLOW = 1.42
pred_s = [SLOW, SLOW, 1.0, SLOW]
pred_r = [1.1, SLOW, 1.33, SLOW]
meas = [r_it[(n, g)] for _, g, n in bars]
cols = [PALETTE[1], PALETTE[1], PALETTE[0], PALETTE[0]]
for ax, ys, ttl in ((axs[0], pred_s, '(a) Prediction: sender side'),
                    (axs[1], pred_r, '(b) Prediction: receiver side'),
                    (axs[2], meas, '(c) Measured (copies)')):
    ax.bar(range(4), ys, 0.6, color=cols)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls='--')
    ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_title(ttl, fontsize=9.5)
for xi, y in enumerate(meas): axs[2].annotate(f'×{y:.2f}', (xi, y), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
axs[0].set_ylabel('token iteration time\n÷ no-background value'); axs[0].set_ylim(0.8, 1.75)
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=PALETTE[1], label=f'measured on {G(0)}'), Patch(color=PALETTE[0], label=f'measured on {OTH}')], fontsize=7.5, loc='upper left', ncol=1)
fig_t2_pred = viz.to_svg(f)

f, axs = viz.fig(9.4, 3.3, ncols=2)
cases2 = ['none', 'copy_rank0', 'gemm_rank0']; lab2 = ['none', f'copies on\n{G(0)}', f'GEMMs on\n{G(0)}']
for ax, key, ttl in ((axs[0], 'data', '(a) Data phase'), (axs[1], 'close', '(b) Wait at the closing barrier')):
    x = np.arange(3)
    for k, (g, gl, col) in enumerate((('g0', G(0), PALETTE[1]), ('rest', OTH + ' (median)', PALETTE[0]))):
        ys = [t2[(n, g)][key] for n in cases2]
        ax.bar(x + (k - 0.5) * 0.36, ys, 0.36, color=col, label=gl)
        for xi, y in zip(x, ys): ax.annotate(f'{y:.0f}', (xi + (k - 0.5) * 0.36, y), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(lab2, fontsize=8.5); ax.set_title(ttl); ax.set_ylabel('median over repeats (µs)')
axs[0].set_ylim(0, 900); axs[1].set_ylim(0, 230)
axs[0].legend(fontsize=7.5, loc='upper right')
fig_t2 = viz.to_svg(f)

# =====================================================================================================
# Test 3: background on GPU 4 only, the start of the kernel
# =====================================================================================================
t3 = []
for n in ('none', 'copy_rank0', 'gemm_rank0'):
    c = C[n]
    for i in range(c['nrep']):
        calls = [c['ranks'][r]['reps'][i]['call'] for r in ALL]
        lag = (calls[0] - statistics.median(calls[1:])) / 1e3
        ow = statistics.median(c['ranks'][r]['reps'][i]['open_w'] for r in REST)
        t3.append(dict(case=n, rep=i + 1, lag=lag, open=ow, diff=ow - lag))
t3_rows = [[{'none': 'no background', 'copy_rank0': f'copies on {G(0)}', 'gemm_rank0': f'GEMMs on {G(0)}'}[d['case']], str(d['rep']), f'{d["lag"]:+.0f}', f'{d["open"]:.0f}', f'{d["diff"]:+.0f}'] for d in t3]
enq = {n: statistics.median(d['lag'] for d in t3 if d['case'] == n) / C[n]['bg_iters'] for n in ('copy_rank0', 'gemm_rank0')}
diff_bg = [d['diff'] for d in t3 if d['case'] != 'none']; diff_none = [d['diff'] for d in t3 if d['case'] == 'none']
lag_none = [d['lag'] for d in t3 if d['case'] == 'none']
# first-repeat host anomaly: (ret - call) - (entry -> counts written), on GPUs that ran background
def host_extra(n, r, i):
    rp = C[n]['ranks'][r]['reps'][i]; return (rp['ret'] - rp['call']) / 1e3 - rp['ent_to_H']
base_extra = statistics.median(host_extra('none', r, i) for r in ALL for i in range(3))
anom = {n: ([host_extra(n, r, 0) for r in ALL if C[n]['ranks'][r]['bg']['on']], [host_extra(n, r, i) for r in ALL for i in (1, 2) if C[n]['ranks'][r]['bg']['on']])
        for n in ('copy_all', 'gemm_all', 'copy_rank0', 'gemm_rank0', 'copy_all_tok256')}

f, ax = viz.fig(6.4, 3.8)
mk = {'none': ('o', MUTED, 'no background'), 'copy_rank0': ('s', PALETTE[1], f'copies on {G(0)}'), 'gemm_rank0': ('^', PALETTE[0], f'GEMMs on {G(0)}')}
for n, (m_, col, lab) in mk.items():
    xs = [d['lag'] for d in t3 if d['case'] == n]; ys = [d['open'] for d in t3 if d['case'] == n]
    ax.scatter(xs, ys, marker=m_, color=col, s=34, label=lab, zorder=3)
lim = [-100, 2000]
ax.plot(lim, lim, color=MUTED, lw=1, ls='--', zorder=1)
ax.text(1150, 1000, 'wait = host lag', rotation=0, fontsize=8, color=MUTED, ha='left', va='top')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(f'host lag of {G(0)}: later call to dispatch (µs)'); ax.set_ylabel(f'opening-barrier wait,\n{OTH} (µs)')
ax.set_title('Each point is one repeat'); ax.legend(fontsize=8, loc='upper left')
fig_t3 = viz.to_svg(f)

# =====================================================================================================
# Test 4: 256 tokens, copies on all GPUs
# =====================================================================================================
T4 = ['none_tok256', 'copy_all_tok256']
T4N = {'none_tok256': 'no background', 'copy_all_tok256': 'copies on all GPUs'}
t4 = {n: dict(c1=us(P(C[n], 'slot', ALL, 50)), c2=us(P(C[n], 'prep', ALL, 50)), c3=us(P(C[n], 'issue', ALL, 50)),
              c2_99=us(P(C[n], 'prep', ALL, 99)), c3_99=us(P(C[n], 'issue', ALL, 99)), c1_99=us(P(C[n], 'slot', ALL, 99)),
              at=P(C[n], 'atomic', ALL, 50), at_99=P(C[n], 'atomic', ALL, 99), lat=us(P(C[n], 'tok_lat', ALL, 50)),
              data=med_rep(C[n], 'data', ALL), span=med_rep(C[n], 'span', ALL), open=med_rep(C[n], 'open_w', ALL),
              data_rng=(min(reps(C[n], 'data', ALL)), max(reps(C[n], 'data', ALL))), span_rng=(min(reps(C[n], 'span', ALL)), max(reps(C[n], 'span', ALL))),
              ntok=ntok(C[n], ALL)) for n in T4}
t4_rows = [[T4N[n], f'{t4[n]["c1"]:.1f} / {t4[n]["c1_99"]:.1f}', f'{t4[n]["c2"]:.1f} / {t4[n]["c2_99"]:.1f}', f'{t4[n]["c3"]:.1f} / {t4[n]["c3_99"]:.1f}',
            f'{t4[n]["at"]:.0f} / {t4[n]["at_99"]:.0f}', f'{t4[n]["data"]:.0f} ({t4[n]["data_rng"][0]:.0f}–{t4[n]["data_rng"][1]:.0f})',
            f'{t4[n]["open"]:.0f}', f'{t4[n]["span"]:.0f} ({t4[n]["span_rng"][0]:.0f}–{t4[n]["span_rng"][1]:.0f})'] for n in T4]
f, axs = viz.fig(9.4, 3.3, ncols=2)
for ax, key, ttl, yl in ((axs[0], 'span', '(a) Kernel span', (0, 140)), (axs[1], 'data', '(b) Data phase', (0, 75))):
    for i, n in enumerate(T4):
        for r in ALL:
            ys = [rp[key] for rp in C[n]['ranks'][r]['reps']]
            ax.scatter(np.full(len(ys), i) + (r - 1.5) * 0.1, ys, s=14, color=PALETTE[r], label=G(r) if i == 0 else None, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['no background', 'copies on all GPUs']); ax.set_xlim(-0.5, 1.5); ax.set_ylim(*yl)
    ax.set_ylabel('µs'); ax.set_title(ttl)
axs[0].legend(fontsize=7.5, loc='lower right', ncol=2)
fig_t4 = viz.to_svg(f)

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
kernel_svg = f'''<svg viewBox="0 0 880 386" role="img" aria-label="The parts of one dispatch kernel on one GPU and the timestamps used in this report: kernel entry, opening barrier, notify on SM 0 in parallel with the token loop of the dispatch warps, closing barrier, kernel end. Below, one token iteration of one warp with its three steps C1, C2 and C3.">
<defs><marker id="ka" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">One dispatch kernel on one GPU (16 SMs, each with 15 dispatch warps)</text>
<rect x="20" y="40" width="70" height="44" rx="6" class="box"/><text x="55" y="60" text-anchor="middle">entry</text><text x="55" y="76" text-anchor="middle" class="small">stamp</text>
<rect x="100" y="40" width="130" height="44" rx="6" class="box-warn"/><text x="165" y="60" text-anchor="middle">opening barrier</text><text x="165" y="76" text-anchor="middle" class="small">wait for all 4 GPUs</text>
<rect x="240" y="40" width="430" height="44" rx="6" class="box-acc"/><text x="455" y="60" text-anchor="middle">token loop (all dispatch warps) — the "data phase"</text><text x="455" y="76" text-anchor="middle" class="small">each warp sends its tokens, one after the other</text>
<rect x="240" y="92" width="170" height="30" rx="6" class="box-type"/><text x="325" y="112" text-anchor="middle" class="small">notify on SM 0: token counts</text>
<rect x="680" y="40" width="120" height="44" rx="6" class="box-warn"/><text x="740" y="60" text-anchor="middle">closing barrier</text><text x="740" y="76" text-anchor="middle" class="small">wait for all 4 GPUs</text>
<rect x="810" y="40" width="55" height="44" rx="6" class="box"/><text x="837" y="60" text-anchor="middle">end</text><text x="837" y="76" text-anchor="middle" class="small">stamp</text>
<path d="M100 140 L230 140" class="ln"/><path d="M100 134 L100 146 M230 134 L230 146" class="ln"/><text x="165" y="158" text-anchor="middle" class="small">opening wait</text>
<path d="M240 140 L670 140" class="ln"/><path d="M240 134 L240 146 M670 134 L670 146" class="ln"/><text x="455" y="158" text-anchor="middle" class="small">data phase: barrier released → last warp's last store complete</text>
<path d="M680 140 L800 140" class="ln"/><path d="M680 134 L680 146 M800 134 L800 146" class="ln"/><text x="740" y="158" text-anchor="middle" class="small">closing wait</text>
<path d="M20 174 L865 174" class="ln"/><path d="M20 168 L20 180 M865 168 L865 180" class="ln"/><text x="440" y="192" text-anchor="middle" class="small">kernel span: entry on SM 0 → end on the last SM</text>
<text x="20" y="228" class="head">One token iteration of one warp</text>
<rect x="20" y="240" width="250" height="56" rx="6" class="box-warn"/><text x="145" y="260" text-anchor="middle">C1 · wait for previous stores</text><text x="145" y="278" text-anchor="middle" class="mono">tma_store_wait()</text>
<rect x="290" y="240" width="270" height="56" rx="6" class="box-acc"/><text x="425" y="260" text-anchor="middle">C2 · load the token</text><text x="425" y="278" text-anchor="middle" class="small">14 KB from HBM into shared memory</text><text x="425" y="291" text-anchor="middle" class="small">(+ slot counter atomic, top-k reads)</text>
<rect x="580" y="240" width="285" height="56" rx="6" class="box-type"/><text x="722" y="260" text-anchor="middle">C3 · issue the stores</text><text x="722" y="278" text-anchor="middle" class="small">one bulk copy per destination GPU</text><text x="722" y="291" text-anchor="middle" class="small">(the instruction blocks if the SM's queue is full)</text>
<circle cx="20" cy="312" r="4" class="fill-ok"/><circle cx="270" cy="312" r="4" class="fill-ok"/><circle cx="560" cy="312" r="4" class="fill-ok"/><circle cx="865" cy="312" r="4" class="fill-ok"/>
<path d="M865 318 L865 338 L30 338 L30 322" class="ln-mut" marker-end="url(#ka)"/>
<text x="20" y="358" class="small">Green dots = timestamps (section 2.3 lists where each one is written). Dashed arrow: the next token's C1 is the wait for THIS token's stores;</text>
<text x="20" y="374" class="small">so "store latency" of a token = from its last green dot (stores issued) to the end of the next token's C1.</text>
</svg>'''

streams_svg = f'''<svg viewBox="0 0 880 300" role="img" aria-label="What happens in one traced repeat on a GPU that runs background work: the host waits at a barrier, enqueues 120 background kernels on a side stream, records the call time, calls dispatch, and records the return and sync times. On the GPU the side stream runs the background kernels one after another while the dispatch kernel runs on DeepEP's stream.">
<defs><marker id="sa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">Host thread of one GPU (one traced repeat)</text>
<rect x="20" y="36" width="120" height="44" rx="6" class="box"/><text x="80" y="55" text-anchor="middle">1. barrier</text><text x="80" y="71" text-anchor="middle" class="small">all 4 processes</text>
<rect x="155" y="36" width="210" height="44" rx="6" class="box-warn"/><text x="260" y="55" text-anchor="middle">2. enqueue 120 background</text><text x="260" y="71" text-anchor="middle" class="small">kernels (only on loaded GPUs)</text>
<rect x="380" y="36" width="110" height="44" rx="6" class="box-ok"/><text x="435" y="55" text-anchor="middle">3. stamp</text><text x="435" y="71" text-anchor="middle" class="mono">call</text>
<rect x="505" y="36" width="150" height="44" rx="6" class="box-acc"/><text x="580" y="55" text-anchor="middle">4. dispatch(...)</text><text x="580" y="71" text-anchor="middle" class="small">waits for the counts</text>
<rect x="670" y="36" width="90" height="44" rx="6" class="box-ok"/><text x="715" y="55" text-anchor="middle">5. stamp</text><text x="715" y="71" text-anchor="middle" class="mono">ret</text>
<rect x="775" y="36" width="90" height="44" rx="6" class="box-ok"/><text x="820" y="55" text-anchor="middle">6. sync,</text><text x="820" y="71" text-anchor="middle" class="mono">sync</text>
<path d="M140 58 L153 58 M365 58 L378 58 M490 58 L503 58 M655 58 L668 58 M760 58 L773 58" class="ln-mut" marker-end="url(#sa)"/>
<text x="20" y="120" class="head">GPU</text>
<text x="20" y="150" class="small">side stream</text>
<rect x="160" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="202" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="244" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="286" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="328" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="370" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="412" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="454" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="496" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="538" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="580" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="622" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="664" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="706" y="135" width="40" height="26" rx="3" class="box-warn"/><rect x="748" y="135" width="40" height="26" rx="3" class="box-warn"/>
<text x="795" y="153" class="small">… 120 in all</text>
<text x="20" y="196" class="small">DeepEP stream</text>
<rect x="520" y="180" width="200" height="28" rx="4" class="box-acc"/><text x="620" y="199" text-anchor="middle">dispatch kernel</text>
<text x="20" y="240" class="small">Background kernel = a 32 MB device-to-device copy (reads and writes HBM), or a 2048 × 2048 × 2048 BF16 matrix multiply (GEMM, uses the tensor cores).</text>
<text x="20" y="258" class="small">The dispatch kernel can only start on the GPU after step 4. The background kernels start as soon as step 2 enqueues them.</text>
<text x="20" y="276" class="small">The drawing is not to scale. Whether the side stream ever ran empty during the dispatch was not recorded (no GPU stamp on that stream).</text>
</svg>'''

t3_steps_svg = f'''<svg viewBox="0 0 880 250" role="img" aria-label="Test 3: on GPU 4 the host enqueues 120 background kernels before calling dispatch, so its call is later than the calls on GPUs 5 to 7. GPUs 5 to 7 start their kernels and wait at the opening barrier until GPU 4 arrives. Two quantities are compared: the host lag of GPU 4 and the opening-barrier wait on GPUs 5 to 7.">
<defs><marker id="ta" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">Time →   (host barrier exit at the left edge)</text>
<text x="20" y="62" class="head">{G(0)} host</text>
<rect x="130" y="44" width="330" height="30" rx="4" class="box-warn"/><text x="295" y="64" text-anchor="middle" class="small">enqueue 120 background kernels</text>
<circle cx="470" cy="59" r="5" class="fill-ok"/><text x="480" y="52" class="small">call</text>
<text x="20" y="112" class="head">{G(0)} GPU</text>
<rect x="490" y="96" width="250" height="28" rx="4" class="box-acc"/><text x="615" y="115" text-anchor="middle" class="small">dispatch kernel ({G(0)})</text>
<path d="M472 64 L492 94" class="ln-mut" marker-end="url(#ta)"/>
<text x="20" y="162" class="head">{OTH} host</text>
<circle cx="140" cy="157" r="5" class="fill-ok"/><text x="150" y="150" class="small">call (no background to enqueue)</text>
<text x="20" y="208" class="head">{OTH} GPU</text>
<rect x="160" y="192" width="20" height="28" rx="4" class="box"/>
<rect x="180" y="192" width="320" height="28" rx="4" class="box-bad"/><text x="340" y="211" text-anchor="middle" class="small">opening barrier: wait for {G(0)}</text>
<rect x="500" y="192" width="240" height="28" rx="4" class="box-acc"/><text x="620" y="211" text-anchor="middle" class="small">rest of the kernel</text>
<path d="M142 162 L162 190" class="ln-mut" marker-end="url(#ta)"/>
<path d="M140 84 L470 84" class="ln"/><path d="M140 78 L140 90 M470 78 L470 90" class="ln"/><text x="305" y="102" text-anchor="middle" class="small">host lag</text>
<text x="20" y="242" class="small">If the GPU itself delays the start of {G(0)}'s kernel (for example because the background holds the SMs), the wait is longer than the host lag by that delay.</text>
</svg>'''

# ---------- source-code pointers (line numbers resolved when the report is built) ----------
E5D = 'experiments/observability-exploration/h100x4/E5-compute-interference/'
CM = 'experiments/observability-exploration/h100x4/common/'
KER = CM + 'pkg/deep_ep/include/deep_ep/impls/ep/dispatch.cuh'      # the instrumented kernel that ran (baseline patch)
S5 = lambda pat, lab='': report.src(E5D + 'e5_analyze.py', pat, lab)
SW = lambda pat, lab='': report.src(E5D + 'e5_sweep.py', pat, lab)
RD = lambda pat, lab='': report.src(CM + 'run_dispatch.py', pat, lab)
TLs = lambda pat, lab='': report.src(CM + 'traceload.py', pat, lab)
KS = lambda pat, lab='': report.src(KER, pat, lab)
DE = 'deep_ep/include/deep_ep/'
SRC = {
 'setup': report.source_box([
    ('the seven configurations and the shared parameters', SW("base = ['--num-sms'") + ', ' + SW("('none', (), base")),
    ('sweep runner: applies the baseline probe patch, pins to CPU cores 52–103, runs each configuration', report.src(CM + 'sweep.py', 'def run_cases(')),
    ('Kineto timing without background (before the background is set up)', RD("t_off = bench_kineto(")),
    ('background kernels: GEMM, copy, and the standalone-time measurement', RD("def bg_kernel(): torch.matmul(A, B, out=C)") + ', ' + RD("def bg_kernel(): D.copy_(S)") + ', ' + RD('bg_ms_each = e0.elapsed_time(e1) / 10')),
    ('one traced repeat: barrier, enqueue the background, host stamps, dispatch, sync', RD("if sampler is not None: sampler.start()") + ', ' + RD('for _ in range(args.bg_iters): bg_kernel()') + ', ' + RD("hts['call'] = time.perf_counter_ns()") + ', ' + RD("torch.cuda.synchronize(); hts['sync']")),
    ('the GEMM constant used instead of the in-run GEMM measurement', S5('GEMM_US_CONSTANT = 27.0')),
    ('table of configurations below', S5('setup_rows = []')),
 ]),
 'stamps': report.source_box([
    ('probe patch that inserts all stamps', report.src(CM + 'apply_trace_patch.py', 'def main():')),
    ('kernel entry and end', KS('TR[trace::kSM + sm_idx * 32 + 0] = trace::now()') + ', ' + KS('TR[trace::kSM + sm_idx * 32 + 11] = trace::now()')),
    ('opening barrier arrive and release', KS('TR[trace::kSM + sm_idx * 32 + 1] = trace::now()') + ', ' + KS('TR[trace::kSM + sm_idx * 32 + 2] = trace::now()')),
    ('C1 start and end (around the wait for previous stores)', KS('if (tr_on) t_slot_wait_start = trace::now();') + ', ' + KS('TOKREC(token_idx)[1] = t_slot_wait_start')),
    ('slot atomic start and end', KS('const int64_t t_atomic_start = tr_on ? trace::now() : 0;') + ', ' + KS('TOKREC(token_idx)[40 + lane_idx]')),
    ('C2 end: token in shared memory', KS('if (tr_on and lane_idx == 0) TOKREC(token_idx)[5] = trace::now();')),
    ('C3 end: stores issued (same stamp for every lane)', KS('TOKREC(token_idx)[8 + lane_idx] = dst_ptr != nullptr ? t_issue : 0;')),
    ('store complete: wait return at the next loop top, or after the loop', KS('TOKREC(prev_token_idx)[16 + lane_idx] = t_done;   // per-lane') + ', ' + KS('if (lane_idx == 0) { TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('closing barrier arrive and release', KS('TR[trace::kSM + sm_idx * 32 + 9] = trace::now()') + ', ' + KS('TR[trace::kSM + sm_idx * 32 + 10] = trace::now()')),
    ('host counts written (end of notify, used in Test 3)', KS('if (tr_on and thread_idx == 0) TR[trace::kSM + 7] = trace::now();')),
    ('durations from the stamps', TLs('def phase_durations(') + ', ' + TLs('def token_parts(') + ', ' + TLs('def atomic_latencies(')),
 ]),
 't1': report.source_box([
    ('configurations none, copy_all, gemm_all', SW("('copy_all'") + ', ' + SW("('gemm_all'")),
    ('background enqueued on every GPU (bg_ranks = all)', RD("bg_on = args.bg != 'none'") + ', ' + RD('for _ in range(args.bg_iters): bg_kernel()')),
    ('per-token steps C1, C2, C3 and the iteration', TLs('def token_parts(')),
    ('data phase and kernel span', TLs('def phase_durations(')),
    ('pooling over GPUs, table and Figure 3', S5('# Test 1: background on all four GPUs')),
 ]),
 't2': report.source_box([
    ('configurations copy_rank0, gemm_rank0', SW("('copy_rank0'") + ', ' + SW("('gemm_rank0'")),
    ('which GPUs run the background (bg_ranks = 0)', RD("bg_on = args.bg != 'none'")),
    ('destination GPU of each lane, store issue and completion stamps', KS('TOKREC(token_idx)[24 + lane_idx] = stored_dst_rank_idx') + ', ' + KS('TOKREC(token_idx)[8 + lane_idx]') + ', ' + KS('TOKREC(prev_token_idx)[16 + lane_idx] = t_done;   // per-lane')),
    ('check that all lanes of a token record the same latency', S5("assert (spread[m.any(1)] == 0).all()")),
    ('closing-barrier wait (last warp done → barrier release)', TLs("E_wait_us=")),
    ('tables, prediction figure and Figure 5', S5('# Test 2: background on GPU 4 only')),
 ]),
 't3': report.source_box([
    ('host enqueues the background, then stamps the call', RD('for _ in range(args.bg_iters): bg_kernel()') + ', ' + RD("hts['call'] = time.perf_counter_ns()")),
    ('opening-barrier arrive and release stamps', KS('TR[trace::kSM + sm_idx * 32 + 1] = trace::now()') + ', ' + KS('TR[trace::kSM + sm_idx * 32 + 2] = trace::now()')),
    ('opening wait = latest release − arrive on SM 0', TLs("A_wait_us=")),
    ('dispatch is a cooperative launch', report.src('csrc/kernels/ep/dispatch.hpp', '.cooperative = true,')),
    ('host busy-waits for the counts (do_cpu_sync)', report.src('csrc/buffers/ep.hpp', '// Non-cached mode with sync')),
    ('host lag, table and Figure 7', S5('# Test 3: background on GPU 4 only, the start')),
 ]),
 't4': report.source_box([
    ('configurations none_tok256, copy_all_tok256 (30 background kernels, 5 repeats)', SW("('copy_all_tok256'") + ', ' + SW("('none_tok256'")),
    ('table and Figure 8', S5('# Test 4: 256 tokens')),
 ]),
 'deepep': report.source_box([
    ('C2: the token is loaded from HBM with a bulk load, then the warp waits for it', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_load_1d(') + ', ' + report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);')),
    ('C3: one bulk store per destination GPU', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr')),
    ('C1: wait for the previous stores at the top of the loop', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_wait();')),
    ('opening and closing barriers', report.src(DE + 'impls/ep/dispatch.cuh', 'comm::kDispatchTag0') + ', ' + report.src(DE + 'impls/ep/dispatch.cuh', 'comm::kDispatchTag1')),
    ('token counts written to host memory for do_cpu_sync', report.src(DE + 'impls/ep/dispatch.cuh', '// Write host workspace')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
n0, ca, ga, cr, gr = (C[k] for k in ('none', 'copy_all', 'gemm_all', 'copy_rank0', 'gemm_rank0'))
N1 = ntok(n0, ALL)
d_close_copy = t2[('copy_rank0', 'rest')]['close'] - t2[('none', 'rest')]['close']
d_data_copy0 = t2[('copy_rank0', 'g0')]['data'] - t2[('none', 'g0')]['data']
d_close_gemm = t2[('gemm_rank0', 'rest')]['close'] - t2[('none', 'rest')]['close']
d_data_gemm0 = t2[('gemm_rank0', 'g0')]['data'] - t2[('none', 'g0')]['data']
lag_c = [d['lag'] for d in t3 if d['case'] == 'copy_rank0']; lag_g = [d['lag'] for d in t3 if d['case'] == 'gemm_rank0']
ow_c = [d['open'] for d in t3 if d['case'] == 'copy_rank0']; ow_g = [d['open'] for d in t3 if d['case'] == 'gemm_rank0']
frac_no0 = 1 - np.mean(pool(n0, 'tok_has0', REST))
self_frac = sum(n0['ranks'][r]['n_self'] for r in ALL) / sum(n0['ranks'][r]['n_lanes'] for r in ALL)
t4_above = sum(v > t4['none_tok256']['span_rng'][1] for v in reps(C['copy_all_tok256'], 'span', ALL))
t4_dabove = sum(v > t4['none_tok256']['data_rng'][1] for v in reps(C['copy_all_tok256'], 'data', ALL))
rest_ret = {n: [(rp['ret'] - rp['call']) / 1e3 for r in REST for rp in C[n]['ranks'][r]['reps']] for n in ('none', 'copy_rank0', 'gemm_rank0')}
an_first = [x for n in anom for x in anom[n][0]]; an_rest = [x for n in anom for x in anom[n][1]]

body = f'''
<div class="callout"><b>How to read this report.</b> E5 ran seven configurations. They answer <b>four separate questions</b>, so the report has four test sections. Tests 2 and 3 use the same two runs (background work on {G(0)} only), but they ask different questions and use different timestamps. Each test section has the same parts: the question, the source code, the steps, what one number means, the results, the reasoning, the conclusion and the limits. A test's section uses only that test's numbers. Section 7 is the only place where results from different tests are put together.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · background on all GPUs</td><td>When every GPU also runs memory-heavy copies or compute-heavy GEMMs, which step of the dispatch token loop gets slower, and by how much?</td><td>Copies: the token load gets ×{rat('copy_all', 'c2'):.2f} slower, the whole token iteration ×{rat('copy_all', 'it'):.2f}, the data phase ×{rat('copy_all', 'data'):.2f}. GEMMs: about ×{rat('gemm_all', 'it'):.2f}.</td></tr>
<tr><td>2 · background on {G(0)} only: inside the kernel</td><td>Does the slowdown stay on the busy GPU, or does it also slow the token loops of the other GPUs, which send data into it?</td><td>It stays on {G(0)}. The loops on {OTH} do not change. They lose time only by waiting for {G(0)} at the closing barrier (+{d_close_copy:.0f} µs with copies).</td></tr>
<tr><td>3 · background on {G(0)} only: the start</td><td>Why do {OTH} wait about 1–2 ms at the opening barrier?</td><td>Because the host program on {G(0)} calls dispatch that much later: it first spends this time putting 120 background kernels in the queue. The GPU itself started the kernel at most about {max(diff_bg):.0f} µs later than that.</td></tr>
<tr><td>4 · small dispatch (256 tokens)</td><td>Does a small dispatch show the same slowdown under copies on all GPUs?</td><td>Yes: kernel span {t4['none_tok256']['span']:.0f} → {t4['copy_all_tok256']['span']:.0f} µs (median); the token load ×{t4['copy_all_tok256']['c2'] / t4['none_tok256']['c2']:.1f}. The spread between repeats is as large as the effect.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>Dispatch.</b> In a mixture-of-experts model, each token is sent to the GPUs that hold its chosen experts. DeepEP's <i>dispatch</i> kernel does this sending. Here there are 4 GPUs; each GPU sends 4,096 tokens; each token is 7,168 numbers in BF16 (14,336 bytes, about 14 KB, plus a small header). Each token chooses 8 of 256 experts, so it goes to 1–4 GPUs. On average a token goes to {statistics.mean(n0['k_mean']):.2f} GPUs, one of which can be the sending GPU itself.</p>
<p><b>Rank and GPU.</b> The four processes are numbered 0–3 ("ranks"). Rank 0 runs on host GPU 4, rank 1 on GPU 5, rank 2 on GPU 6, rank 3 on GPU 7. This report uses the host names (GPU 4–7).</p>
<p><b>SM and warp.</b> A GPU has 132 SMs (streaming multiprocessors). The dispatch kernel here uses 16 of them. Each SM runs 15 <i>dispatch warps</i> (a warp is 32 threads that run together), so 240 warps send tokens. Warp w handles tokens w, w + 240, w + 480, and so on: about 17 tokens each.</p>
<p><b>HBM.</b> The GPU's main memory. The input tokens are in HBM. The receiving buffer on every GPU is also in HBM.</p>
<p><b>Stream and background work.</b> A CUDA stream is a queue of GPU work. Work in two different streams can run at the same time on the same GPU. In this experiment a second stream (the "side stream") runs <i>background kernels</i> while DeepEP's dispatch runs. There are two kinds: a <b>copy</b> of 32 MB from one HBM buffer to another, which keeps HBM busy, and a <b>GEMM</b> (matrix multiply) of two 2048 × 2048 BF16 matrices, which keeps the tensor cores busy and probably uses little HBM bandwidth. A real model runs GEMMs next to the communication; the copy is a stand-in for memory-heavy work.</p>
<p><b>The parts of the dispatch kernel</b> (Figure 1). The kernel starts ("entry"), waits at an <b>opening barrier</b> until all 4 GPUs have started, then runs the <b>token loop</b>: every dispatch warp takes its tokens one by one. One token iteration has three steps:</p>
<ul>
<li><b>C1 · wait for previous stores.</b> The warp waits until the bulk copies it started for its previous token are complete. "Complete" here has a precise meaning that experiment E1 of this series measured (E1 report, Tests 1 and 2): the wait returns when the bytes have left the sending SM, not when they have arrived in the other GPU's memory.</li>
<li><b>C2 · load the token.</b> The warp copies the token's 14 KB from HBM into the SM's shared memory with one bulk load and waits until it is there. In the same step it reads the token's top-k choices and takes a slot number in each destination's receive buffer with an atomic add.</li>
<li><b>C3 · issue the stores.</b> One lane per destination GPU starts a bulk copy from shared memory into that GPU's receive buffer. The instruction returns at once if the SM's copy queue has room. If the queue is full, the instruction itself waits.</li>
</ul>
<p>The <b>data phase</b> is the time from the release of the opening barrier until the last warp's last stores are complete. Then the kernel waits at a <b>closing barrier</b> until all 4 GPUs have finished sending, and ends.</p>
{report.figure(kernel_svg, 'Figure 1. The parts of one dispatch kernel on one GPU (top) and the three steps of one token iteration (bottom). Every boundary is a timestamp that the instrumented kernel writes.')}
<p><b>The question of E5.</b> When other work runs on the same GPU at the same time, which of the parts in Figure 1 get longer? And when only one GPU is busy, does the slowdown stay on that GPU, or does it reach the other GPUs through the data they send into the busy GPU, or through the barriers? This matters because DeepEP is meant to run next to the model's computation. A tool that sees only the kernel's total time cannot tell "this GPU was busy" from "another GPU was busy".</p>

<h2>2. Setup shared by all four tests</h2>
{SRC['setup']}
<h3>2.1 Steps of one run</h3>
{report.figure(streams_svg, 'Figure 2. One traced repeat on a GPU that runs background work. The host first enqueues the background kernels on the side stream and then calls dispatch.')}
<ol>
<li><b>Build the kernel.</b> <code>common/apply_trace_patch.py</code> inserts timestamp probes into DeepEP's dispatch kernel (a private copy of the package; the repository is not changed). A probe reads the GPU's nanosecond timer (<code>%globaltimer</code>, which moves in steps of 32 ns) and writes it to a trace buffer. The kernel logic is otherwise unchanged. All seven runs use the same build.</li>
<li><b>Start four processes</b>, one per GPU 4–7, pinned to CPU cores 52–103. Each creates a DeepEP buffer, random BF16 tokens and random balanced top-8 routing (DeepEP's own generator, same seed in every run, so every run sends exactly the same tokens to the same places).</li>
<li><b>Warm up</b> with 3 dispatches.</li>
<li><b>Kineto reference.</b> 20 dispatches are timed by the Kineto profiler (DeepEP's own test method) with the probes off, and 20 more with the probes on. The L2 cache is <i>not</i> flushed between them in E5. This step runs <b>before any background work exists</b>, so it gives the undisturbed kernel time of each run; it is a check that the runs start from the same state.</li>
<li><b>Prepare the background</b> on the GPUs that will run it: allocate the buffers and time 10 background kernels back to back with CUDA events.</li>
<li><b>Record the traced repeats</b> (3 per run, 5 for the 256-token runs). Each repeat (Figure 2): measure the clock offsets between GPUs; zero the trace; synchronise; <b>barrier</b> across the four processes; on a GPU with background, <b>enqueue the background kernels</b> on the side stream (120, or 30 in the 256-token run); record the host time <code>call</code>; call dispatch (with <code>do_cpu_sync</code>, so the host waits until the kernel has written the token counts to host memory); record <code>ret</code> when dispatch returns; wait for the whole GPU (<code>torch.cuda.synchronize</code>) and record <code>sync</code>; copy the trace to the host; measure the clock offsets again.</li>
<li><b>Analyse.</b> Every run is saved to <code>results/&lt;name&gt;.pt</code>. This page is generated from those files by <code>e5_analyze.py</code>. No GPU was used to build this page.</li>
</ol>
<p>Host times are read with <code>time.perf_counter_ns()</code>. On Linux this is the system-wide monotonic clock, so host times from the four processes can be compared directly. GPU stamps are compared only within one GPU in this report, so the cross-GPU clock offsets are not needed.</p>
<h3>2.2 The seven runs</h3>
{report.table(['run name', 'tokens per GPU', 'background', 'on which GPUs', 'background kernels per repeat', 'traced repeats', 'Kineto, no background (µs)', 'host sync − call (µs)', 'started (2026-10-13)'], setup_rows, num_cols=(1, 4, 5, 6, 7))}
<p><b>How long is one background kernel?</b> A 32 MB copy took {min(copy_ms):.1f}–{max(copy_ms):.1f} µs alone (in-run measurement in step 5, every GPU that ran copies). That moves 64 MB of HBM traffic (read + write), about {64 * 1.048576 / statistics.median(copy_ms) * 1e3 / 1e3:.1f} TB/s. For the GEMM the in-run measurement is not usable: it recorded {min(gemm_ms):.1f}–{max(gemm_ms):.1f} ms per GEMM, because the 10 timed calls include the process's first cuBLAS call (one-time library setup). The analysis therefore uses a fixed value, <b>{GEMM_US_CONSTANT:.0f} µs</b>, which was typed into the script and is <b>not stored in the results</b>. It agrees with an estimate: 2 × 2048³ = 17.2 GFLOP at about 640 TFLOP/s (roughly 65 % of the H100's dense BF16 peak) takes 27 µs. It should be re-measured (see Limits of Test 1).</p>
<p><b>Does the background still run while the dispatch runs?</b> The background is enqueued before the dispatch call, so it starts first. The 120-kernel queue holds about 120 × {statistics.median(copy_ms):.0f} µs ≈ {120 * statistics.median(copy_ms) / 1e3:.1f} ms of copies or 120 × 27 µs ≈ 3.2 ms of GEMMs. The column "host sync − call" shows that in the 4,096-token runs the final synchronise returned 1.8–2.8 ms after the dispatch call on the GPUs with background, against about 0.95 ms without background. The dispatch kernel itself lasts about 0.6–0.8 ms. So background work was still queued well after the dispatch ended. Whether the queue ever ran empty <i>during</i> the dispatch was not recorded; that would need a timestamp on the side stream.</p>
<p><b>Probe cost.</b> With the probes on, Kineto's kernel time was {min(probe_cost):+.1f} % to {max(probe_cost):+.1f} % higher than with them off (all runs, all GPUs).</p>
<h3>2.3 Timestamps and durations</h3>
{SRC['stamps']}
<ul>
<li><b>C1, C2, C3</b> (one value per token): C1 = end − start of the wait at the loop top; C2 = (token in shared memory) − (end of C1); C3 = (stores issued) − (token in shared memory). <b>Token iteration</b> = C1 + C2 + C3.</li>
<li><b>Store latency</b> (one value per token) = (wait return at the next loop top, or after the loop for the last token) − (stores issued). Every lane writes its own pair of stamps, but in all runs the lanes of one token recorded exactly the same two values (the script checks this). So the store latency is a per-token number: the time until <i>all</i> of the token's copies were reported complete.</li>
<li><b>Slot atomic</b> (one value per destination of a token) = atomic return − atomic start. It is a few timer steps (multiples of 32 ns).</li>
<li><b>Opening wait</b> = latest opening-barrier release over the 16 SMs − arrival on SM 0. <b>Data phase</b> = last warp's last store complete − latest opening-barrier release. <b>Closing wait</b> = latest closing-barrier release − last warp's last store complete. <b>Kernel span</b> = latest kernel end − entry on SM 0. All per GPU, per repeat.</li>
</ul>

<h2>3. Test 1 · Background on all four GPUs: which step of the token loop gets slower?</h2>
{SRC['t1']}
<h3>Steps</h3>
<ol>
<li>Run "none": the standard procedure of section 2.1 with no background. 3 traced repeats.</li>
<li>Run "copy_all": the same, but before every traced dispatch each of the four GPUs enqueues 120 copies of 32 MB on its side stream.</li>
<li>Run "gemm_all": the same with 120 GEMMs of 2048³ on every GPU.</li>
<li>For each run, collect C1, C2, C3 and the token iteration of every token on every GPU and repeat (4 GPUs × 3 repeats × 4,096 tokens = {N1:,} tokens), and the data phase and kernel span of every GPU and repeat (12 values).</li>
<li>Divide each median by the same median of run "none".</li>
</ol>
<h3>What one number means</h3>
<p>"C2 = {t1['copy_all']['c2']:.1f} µs" means: for half of the {N1:,} tokens, the time from the end of the wait for previous stores until the token's 14 KB were in shared memory was at most {t1['copy_all']['c2']:.1f} µs (median; the 99th percentile is given after the slash). "Data phase = {t1['copy_all']['data']:.0f} µs" is the median of the 12 per-GPU, per-repeat values; the range of the 12 values is in brackets.</p>
<p><b>Ratio</b> = (median with background) ÷ (median without background), for the same quantity.</p>
<h3>Results</h3>
{report.table(['run', 'C1 p50 / p99 (µs)', 'C2 p50 / p99 (µs)', 'C3 p50 / p99 (µs)', 'iteration p50 (µs)', 'atomic p50 / p99 (ns)', 'data phase (µs), median (range)', 'kernel span (µs)'], t1_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
{report.table(['run', 'C1 ratio', 'C2 ratio', 'C3 ratio', 'iteration ratio', 'data phase ratio'], t1_ratio_rows, num_cols=(1, 2, 3, 4, 5))}
{report.figure(fig_t1, 'Figure 3. (a) Median duration of the three steps of one token, pooled over all four GPUs and 3 repeats. (b) The data phase of each GPU in each repeat (12 points per run, colour = GPU). Look at the gap between the "copies" points and the other two groups.')}
<h3>Reasoning</h3>
<ol>
<li><b>Is the change real or noise?</b> Without background the 12 data-phase values lie between {t1['none']['data_min']:.0f} and {t1['none']['data_max']:.0f} µs. With copies they lie between {t1['copy_all']['data_min']:.0f} and {t1['copy_all']['data_max']:.0f} µs. The two ranges do not overlap, so the copy effect is real. With GEMMs the range ({t1['gemm_all']['data_min']:.0f}–{t1['gemm_all']['data_max']:.0f} µs) lies inside the no-background range, so with 3 repeats the GEMM effect on the data phase cannot be told apart from noise. The per-token medians move by 5–9 % under GEMMs; they pool many tokens, but tokens of the same repeat are not independent, so this is weak evidence.</li>
<li><b>Which step pays most under copies?</b> C2 grows most in relative terms (×{rat('copy_all', 'c2'):.2f}, +{t1['copy_all']['c2'] - t1['none']['c2']:.1f} µs per token). C2 contains the bulk load of the token from HBM, the slot atomic and two small reads. The atomic did not change at the median ({t1['none']['at']:.0f} → {t1['copy_all']['at']:.0f} ns). So the extra C2 time is almost certainly the token load, which competes with the copies for HBM. This is an inference: the load has no stamp of its own.</li>
<li><b>The store steps also get slower</b>: C1 ×{rat('copy_all', 'c1'):.2f} and C3 ×{rat('copy_all', 'c3'):.2f}. C3 is mostly the store instruction waiting for room in the SM's copy queue, and C1 is waiting for the stores to leave the SM. Both say that bytes leave the SM more slowly. This test cannot say why: {self_frac * 100:.0f} % of the copies go to the sending GPU's own HBM, and the copies to other GPUs pass through the same memory system. Test 2 separates the sending GPU from the receiving GPU.</li>
<li><b>GEMMs</b> change every step by only {min(rat('gemm_all', k) for k in ('c1', 'c2', 'c3')):.2f}–{max(rat('gemm_all', k) for k in ('c1', 'c2', 'c3')):.2f}×. The three 8 MB matrices of one GEMM fit in the GPU's 50 MB L2 cache, so the GEMM probably needs little HBM bandwidth. That would fit the small effect, but it was not measured.</li>
<li><b>The kernel span</b> grows by about the same amount as the data phase under copies (span {t1['none']['span']:.0f} → {t1['copy_all']['span']:.0f} µs, +{t1['copy_all']['span'] - t1['none']['span']:.0f}; data phase +{t1['copy_all']['data'] - t1['none']['data']:.0f}). So the other parts of the kernel change little.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> With HBM-heavy copies on every GPU, one token iteration takes ×{rat('copy_all', 'it'):.2f} as long ({t1['none']['it']:.1f} → {t1['copy_all']['it']:.1f} µs, median), and the data phase ×{rat('copy_all', 'data'):.2f}. The largest relative increase is in loading the token from HBM (C2, ×{rat('copy_all', 'c2'):.2f}); the store steps grow by about a third. With compute-heavy GEMMs the dispatch is about {(rat('gemm_all', 'it') - 1) * 100:.0f} % slower per token, close to the noise.</div>
<div class="warnbox"><b>Limits of Test 1.</b>
<ul>
<li>One size of background and one queue length were tried; there is no dose–response curve. The background is synthetic (a plain copy and one GEMM shape), not the GEMMs of a real model.</li>
<li>No hardware counters (HBM bandwidth, L2 hit rate) were recorded, so "the token load competes for HBM" is inferred from which step grows, not measured.</li>
<li>The GEMM's standalone time (27 µs) is a hand-entered value, not a measurement stored with the data. A follow-up should time the GEMM after a warm-up call.</li>
<li>Only 3 repeats per run.</li>
<li><b>Unexplained:</b> without background, {G(1)}'s data phase ({min(rp['data'] for rp in n0['ranks'][1]['reps']):.0f}–{max(rp['data'] for rp in n0['ranks'][1]['reps']):.0f} µs) is about 50 µs longer than that of the other three GPUs (Figure 3b). This test does not explain it.</li>
</ul></div>

<h2>4. Test 2 · Background on {G(0)} only: does the slowdown reach the other GPUs' token loops?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>Run "copy_rank0": as in Test 1, but only {G(0)} enqueues the 120 copies. {OTH} run no background. 3 traced repeats.</li>
<li>Run "gemm_rank0": the same with 120 GEMMs on {G(0)} only.</li>
<li>For each run, and also for "none", "copy_all" and "gemm_all", compute the medians of C1, C2, C3 and the token iteration separately for {G(0)} (4,096 tokens × 3 repeats) and for {OTH} together (3 × 4,096 × 3 tokens), and the medians of the data phase and the closing wait.</li>
<li>On {OTH}, split the tokens into those that have {G(0)} among their destinations and those that do not, and take the median store latency of each group.</li>
</ol>
<h3>What one number means</h3>
<p>"Iteration ratio ×{r_it[('copy_rank0', 'g0')]:.2f} for {G(0)}" means: the median token iteration on {G(0)} in this run, divided by the median token iteration on {G(0)} in the run without background. "Closing wait = {t2[('copy_rank0', 'rest')]['close']:.0f} µs" means: on {OTH}, after a GPU's last store was complete, it waited this long at the closing barrier (median of 9 values: 3 GPUs × 3 repeats).</p>
<h3>Two explanations and what each predicts</h3>
<ol>
<li><b>Sender side.</b> The background slows down the GPU it runs on: its token loads and its outgoing stores. Then {G(0)} is equally slow whether or not the other GPUs are also loaded, and the clean GPUs {OTH} are not slowed when only {G(0)} is loaded.</li>
<li><b>Receiver side.</b> The background slows down the GPU that <i>receives</i> the data: the incoming stores land in its busy HBM, and the delay backs up to the senders. Then, when only {G(0)} is loaded, {OTH} are slowed (about {(1 - frac_no0) * 100:.0f} % of their tokens go to {G(0)}), and {G(0)} is slowed only a little (its destinations are clean, except its copies to itself).</li>
</ol>
{report.figure(fig_t2_pred, 'Figure 4. Median token iteration time divided by its value without background. Orange bars: measured on GPU 4; blue bars: measured on GPUs 5–7. "only 4 busy" = copies on GPU 4 only; "all busy" = copies on all four GPUs. (a) and (b) are the shapes the two explanations predict; their heights are drawn by hand and only the pattern matters. In (b), GPU 4 with only itself busy is slowed a little (its copies to itself land in its own busy memory), and GPUs 5–7 are slowed almost fully (about 90 % of their tokens go to GPU 4). (c) is the measurement. Compare which of (a) and (b) has the same pattern as (c).')}
<h3>Results</h3>
{report.table(['run', 'GPUs', 'C1 p50 (µs)', 'C2 p50 (µs)', 'C3 p50 (µs)', 'iteration p50 (µs)', 'data phase (µs)', 'closing wait (µs)'], t2_rows, num_cols=(2, 3, 4, 5, 6, 7))}
{report.figure(fig_t2, f'Figure 5. (a) Data phase and (b) wait at the closing barrier, median over repeats, for {G(0)} (orange) and the median of {OTH} (blue). When only {G(0)} runs background, its data phase grows and {OTH} wait longer at the closing barrier.')}
<p><b>Store latency on {OTH}, split by whether the token goes to {G(0)}</b> (median / 99th percentile, µs):</p>
{report.table(['run', 'tokens that go to ' + G(0), 'tokens that do not', 'number of tokens (with / without)'], t2s_rows, num_cols=(1, 2, 3))}
<h3>Reasoning</h3>
<ol>
<li><b>The pattern matches the sender-side prediction</b> (Figure 4). With copies on {G(0)} only, {G(0)}'s iteration is ×{r_it[('copy_rank0', 'g0')]:.2f}, almost the same as when all GPUs are loaded (×{r_it[('copy_all', 'g0')]:.2f}). The iterations on {OTH} are ×{r_it[('copy_rank0', 'rest')]:.2f}: unchanged. Each step agrees: on {OTH}, C1, C2 and C3 are within 0.1 µs of the no-background values.</li>
<li><b>Tokens sent to the busy GPU are not slower.</b> On {OTH}, tokens that go to {G(0)} have a median store latency of {t2s['copy_rank0']['w']:.1f} µs with copies on {G(0)}, against {t2s['none']['w']:.1f} µs without background, and the same as tokens that do not go to {G(0)} ({t2s['copy_rank0']['wo']:.1f} µs). A caution: the store latency ends when the bytes have <i>left</i> the sending SM (see section 1). A receiving GPU that is slow to absorb data would show here only if the delay backed up all the way to the sender. So this says "no back-pressure reached the senders", not "the data arrived on time".</li>
<li><b>The other GPUs still lose time, at the closing barrier.</b> {G(0)}'s data phase grows by {d_data_copy0:.0f} µs. {OTH} finish their sending on time and then wait for {G(0)}: their closing wait grows from {t2[('none', 'rest')]['close']:.0f} to {t2[('copy_rank0', 'rest')]['close']:.0f} µs (+{d_close_copy:.0f} µs). The two increases need not be equal, because the closing wait also depends on when each GPU started its data phase. So one busy GPU makes every GPU's kernel longer, but on the clean GPUs the loss appears as barrier waiting, not as a slower loop.</li>
<li><b>GEMMs on {G(0)}</b> give the same pattern at a much smaller size: {G(0)}'s data phase +{d_data_gemm0:.0f} µs, and the closing wait on {OTH} changes by {d_close_gemm:+.0f} µs, which is within the repeat-to-repeat spread.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> The slowdown caused by memory-heavy background work stays on the GPU that runs it: that GPU's token iteration is ×{r_it[('copy_rank0', 'g0')]:.2f} whether or not the other GPUs are loaded, and the token loops of the clean GPUs do not change, even for the tokens they send into the busy GPU. The clean GPUs pay at the closing barrier, where they wait {d_close_copy:.0f} µs longer for the busy GPU to finish sending.</div>
<div class="warnbox"><b>Limits of Test 2.</b>
<ul>
<li>The per-lane completion stamps cannot tell destinations apart: all lanes of a token record the same time. The only per-destination comparison possible is between groups of tokens. About {frac_no0 * 100:.0f} % of the tokens on {OTH} do not go to {G(0)}, and all tokens on one SM share the same copy queue, so even this split is blurred.</li>
<li>The sender's stamps cannot see a delay inside the receiving GPU unless it backs up to the sender. A receive-side timestamp (when the data is readable on {G(0)}) would be needed to measure that directly.</li>
<li>One load level and 3 repeats per run.</li>
</ul></div>

<h2>5. Test 3 · Background on {G(0)} only: why do the other GPUs wait 1–2 ms at the opening barrier?</h2>
{SRC['t3']}
<p>In the two runs of Test 2, the kernel span on {OTH} is much longer than on {G(0)}, and almost all of the difference is waiting at the opening barrier. This test asks where that wait comes from.</p>
<h3>Steps</h3>
{report.figure(t3_steps_svg, f'Figure 6. Test 3. On {G(0)} the host enqueues the background before it calls dispatch. {OTH} have nothing to enqueue, call dispatch earlier, and wait at the opening barrier until {G(0)}’s kernel arrives. Host lag = call time on {G(0)} − median call time on {OTH}.')}
<ol>
<li>Use the runs "none", "copy_rank0" and "gemm_rank0" (3 repeats each).</li>
<li>In each repeat, take the host <code>call</code> time of each of the four processes. All four processes leave the same host barrier just before (step 6 of section 2.1).</li>
<li>Compute the <b>host lag</b> of {G(0)} = call({G(0)}) − median of call({OTH}).</li>
<li>Compute the <b>opening wait</b> on {OTH}: for each of them, the opening-barrier release minus the arrival, on its own GPU clock; take the median of the three.</li>
<li>Compare the two numbers repeat by repeat.</li>
</ol>
<h3>What one number means</h3>
<p>"Host lag = {lag_c[0]:+.0f} µs" means: in that repeat the host program on {G(0)} called dispatch {lag_c[0]:.0f} µs later than the host programs on {OTH} did. "Difference" = opening wait − host lag.</p>
<h3>Two explanations and what each predicts</h3>
<ol>
<li><b>The host is late.</b> Enqueueing 120 kernels takes host time, and {G(0)}'s host does it before calling dispatch. Then the opening wait equals the host lag, and the difference is near 0.</li>
<li><b>The GPU is late.</b> Dispatch is a <i>cooperative</i> launch: all 16 of its blocks must be resident on SMs at the same time. If the background kernels occupy the SMs, the GPU could hold the dispatch kernel back. Then the opening wait is larger than the host lag by that delay.</li>
</ol>
<h3>Results</h3>
{report.table(['run', 'repeat', f'host lag of {G(0)} (µs)', f'opening wait on {OTH} (µs)', 'difference (µs)'], t3_rows, num_cols=(1, 2, 3, 4))}
{report.figure(fig_t3, f'Figure 7. Each point is one repeat: the host lag of {G(0)} (x) against the opening-barrier wait on {OTH} (y). The dashed line is y = x. All points lie on it.')}
<h3>Reasoning</h3>
<ol>
<li>In every repeat the opening wait equals the host lag: the difference is between {min(diff_bg):+.0f} and {max(diff_bg):+.0f} µs (copies: lag {min(lag_c):.0f}–{max(lag_c):.0f} µs, wait {min(ow_c):.0f}–{max(ow_c):.0f} µs; GEMMs: lag {min(lag_g):.0f}–{max(lag_g):.0f} µs, wait {min(ow_g):.0f}–{max(ow_g):.0f} µs). This is the prediction of explanation 1.</li>
<li>The difference is an upper bound on any extra start delay that the GPU added on {G(0)}. Without background the host lags are {min(lag_none):+.0f} to {max(lag_none):+.0f} µs and the differences {min(diff_none):+.0f} to {max(diff_none):+.0f} µs, so the differences with background are in the same range as without. So the GPU did not hold back the cooperative launch by more than about {max(diff_bg):.0f} µs, although background work was queued on the same GPU at that moment.</li>
<li>Dividing the host lag by 120 gives the host time to enqueue one background kernel: about {enq['copy_rank0']:.1f} µs per copy and {enq['gemm_rank0']:.1f} µs per GEMM.</li>
<li>The hosts of {OTH} are held up too. They call dispatch with <code>do_cpu_sync</code>, so they wait until their kernel has written the token counts, which needs the counts from {G(0)}. Their time from <code>call</code> to <code>ret</code> was {min(rest_ret['copy_rank0']):.0f}–{max(rest_ret['copy_rank0']):.0f} µs (copies on {G(0)}) and {min(rest_ret['gemm_rank0']):.0f}–{max(rest_ret['gemm_rank0']):.0f} µs (GEMMs on {G(0)}), against {min(rest_ret['none']):.0f}–{max(rest_ret['none']):.0f} µs without background.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> The 1–2 ms that {OTH} wait at the opening barrier is time the host program on {G(0)} spent enqueueing 120 background kernels before it called dispatch ({enq['copy_rank0']:.1f} µs per copy, {enq['gemm_rank0']:.1f} µs per GEMM). It is a property of how this test drives the GPUs, not a delay of the GPU. The GPU started {G(0)}'s cooperative dispatch kernel at most about {max(diff_bg):.0f} µs later than the host's late call would explain. The general lesson for diagnosis remains: any delay before one GPU's call to dispatch appears on <i>all other</i> GPUs as opening-barrier wait.</div>
<div class="warnbox"><b>Limits of Test 3, and one unexplained observation.</b>
<ul>
<li>The bound on the GPU's start delay holds for this background (short kernels, each about 30 µs). With long background kernels a cooperative launch may have to wait for them to finish; that was not tested here. (The common README of this series says that a single 8 ms GEMM delayed the launch by its whole length; no data for that run is saved in this experiment.)</li>
<li>The host stamps are not mapped onto the GPU clock in E5 (the <code>--host-ts</code> option was off), so the time from <code>call</code> to kernel entry cannot be measured directly.</li>
<li><b>Unexplained:</b> on every GPU that ran background, the <i>first</i> traced repeat took longer on the host side. Let x = (ret − call) − (kernel entry → token counts written to host memory). Without background x is about {base_extra:.0f} µs. On GPUs with background, x was {min(an_first):.0f}–{max(an_first):.0f} µs in the first repeat and {min(an_rest):.0f}–{max(an_rest):.0f} µs in the later repeats. In the runs with background on {G(0)} only, Test 3 shows that the kernel started on time, so the extra time lies after the counts were written: the host noticed them late or returned late. We do not know why. It does not affect the GPU-side numbers of Tests 1, 2 and 4.</li>
</ul></div>

<h2>6. Test 4 · A small dispatch (256 tokens) with copies on all GPUs</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>Run "none_tok256": as in section 2.1, but each GPU sends only 256 tokens. 5 traced repeats.</li>
<li>Run "copy_all_tok256": the same, with 30 copies of 32 MB enqueued on every GPU before each traced dispatch.</li>
<li>Compute the same quantities as in Test 1, pooled over the four GPUs ({t4['none_tok256']['ntok']:,} tokens per run) and per GPU and repeat (20 values per run).</li>
</ol>
<p>With 256 tokens and 240 warps, most warps handle one token and a few handle two. A warp's first token has no previous stores to wait for, so C1 is 0 for most tokens.</p>
<h3>What one number means</h3>
<p>As in Test 1. "Kernel span = {t4['copy_all_tok256']['span']:.0f} µs" is the median of 20 values (4 GPUs × 5 repeats); the range is in brackets.</p>
<h3>Results</h3>
{report.table(['run', 'C1 p50 / p99 (µs)', 'C2 p50 / p99 (µs)', 'C3 p50 / p99 (µs)', 'atomic p50 / p99 (ns)', 'data phase (µs), median (range)', 'opening wait (µs)', 'kernel span (µs), median (range)'], t4_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
{report.figure(fig_t4, 'Figure 8. (a) Kernel span and (b) data phase of each GPU in each of the 5 repeats (20 points per run, colour = GPU), without and with copies on all GPUs.')}
<h3>Reasoning</h3>
<ol>
<li><b>Real or noise?</b> The 20 span values lie between {t4['none_tok256']['span_rng'][0]:.0f} and {t4['none_tok256']['span_rng'][1]:.0f} µs without copies and between {t4['copy_all_tok256']['span_rng'][0]:.0f} and {t4['copy_all_tok256']['span_rng'][1]:.0f} µs with copies. The ranges overlap, and the spread inside one run (about 30–40 µs) is as large as the shift of the median ({t4['copy_all_tok256']['span'] - t4['none_tok256']['span']:.0f} µs). Still, {t4_above} of the 20 values with copies are above the largest value without copies, so the shift is real, but a single dispatch cannot show it reliably. For the data phase the ranges ({t4['none_tok256']['data_rng'][0]:.0f}–{t4['none_tok256']['data_rng'][1]:.0f} and {t4['copy_all_tok256']['data_rng'][0]:.0f}–{t4['copy_all_tok256']['data_rng'][1]:.0f} µs) overlap more, because the copies make the values spread out: {t4_dabove} of the 20 values with copies are above the largest value without copies, and the rest fall inside the no-copy range. The data phase grows on most GPUs and repeats, but less clearly than the span.</li>
<li><b>The token load (C2) again grows most</b>: {t4['none_tok256']['c2']:.1f} → {t4['copy_all_tok256']['c2']:.1f} µs at the median and {t4['none_tok256']['c2_99']:.1f} → {t4['copy_all_tok256']['c2_99']:.1f} µs at the 99th percentile. The tail of the slot atomic also grows ({t4['none_tok256']['at_99']:.0f} → {t4['copy_all_tok256']['at_99']:.0f} ns at p99); its median does not move.</li>
<li><b>The data phase is only part of the kernel here.</b> Its median grows by {t4['copy_all_tok256']['data'] - t4['none_tok256']['data']:.0f} µs, while the span grows by {t4['copy_all_tok256']['span'] - t4['none_tok256']['span']:.0f} µs. The rest of the growth lies in the other parts of Figure 1 (the opening wait, the notify, the closing barrier). This test does not break it down further.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> A small dispatch is also slowed by memory-heavy work on the same GPU: the kernel span grows from {t4['none_tok256']['span']:.0f} to {t4['copy_all_tok256']['span']:.0f} µs (median, ×{t4['copy_all_tok256']['span'] / t4['none_tok256']['span']:.2f}), and the token load from {t4['none_tok256']['c2']:.1f} to {t4['copy_all_tok256']['c2']:.1f} µs. Most of the extra span lies outside the data phase. The spread between repeats is as large as the effect, so single dispatches of this size cannot show it.</div>
<div class="warnbox"><b>Limits of Test 4.</b> Each warp handles only one or two tokens, so C1 and the store latency describe almost only first tokens. There are only 5 repeats, and the per-repeat spread is large compared with the kernel. The extra time outside the data phase is not attributed to a specific part. Only copies were tried at this size.</div>

<h2>7. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>Memory-heavy work slows the dispatch on the GPU where it runs, large or small.</b> The token load from HBM grows most (Test 1: C2 ×{rat('copy_all', 'c2'):.2f}; Test 4: {t4['none_tok256']['c2']:.1f} → {t4['copy_all_tok256']['c2']:.1f} µs), and the store steps grow by about a third (Test 1: C1 ×{rat('copy_all', 'c1'):.2f}, C3 ×{rat('copy_all', 'c3'):.2f}). Compute-heavy GEMMs of the tested size cost only a few percent (Test 1: iteration ×{rat('gemm_all', 'it'):.2f}). The kernel span grows by a larger fraction for the small dispatch (Test 4: ×{t4['copy_all_tok256']['span'] / t4['none_tok256']['span']:.2f}) than for the large one (Test 1: ×{t1['copy_all']['span'] / t1['none']['span']:.2f}), but the small-dispatch number is noisy.</li>
<li><b>It is a sender-side effect.</b> Loading only {G(0)} slows {G(0)}'s loop as much as loading all GPUs (Test 2: ×{r_it[('copy_rank0', 'g0')]:.2f} vs ×{r_it[('copy_all', 'g0')]:.2f}). The clean GPUs' loops do not change, also for the tokens they send into the busy GPU (Test 2: {t2s['copy_rank0']['w']:.1f} µs vs {t2s['none']['w']:.1f} µs). Combined with Test 1, this means that the store slowdown seen in Test 1 comes from the sending GPU's own load, not from busy receivers, at least as far as the sender's stamps can see.</li>
<li><b>One busy GPU still delays all GPUs, through the barriers.</b> At the closing barrier the clean GPUs wait for the busy GPU to finish sending (Test 2: +{d_close_copy:.0f} µs). At the opening barrier they wait for any lateness of the busy GPU's start, which in this experiment was host time spent enqueueing the background (Test 3: {min(lag_c):.0f}–{max(lag_g):.0f} µs, equal to the wait to within {max(diff_bg):.0f} µs).</li>
<li><b>No sign that the GPU delayed the cooperative launch</b> while 30 µs background kernels were queued (Test 3). Long background kernels were not tested.</li>
</ol>

<h2>8. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li><b>Which step to watch on a busy GPU.</b> Each token of DeepEP's dispatch is loaded from HBM with a bulk load and then stored with one bulk copy per destination. Under memory-heavy neighbours the load (C2) is the step that grows most. A trace that separates C1, C2 and C3 per token can tell "my HBM is busy" (C2 grows) from "my outgoing path is slow" (C1 and C3 grow).</li>
<li><b>How to tell which GPU is busy.</b> On the busy GPU the token loop gets slower. On the other GPUs the loop is unchanged, but the closing-barrier wait grows. So the rule "the GPU whose data phase grew is the cause; the GPUs whose barrier wait grew are victims" fits these data.</li>
<li><b>Opening-barrier waits point to a late start, not to the GPU that waits.</b> If one GPU calls dispatch late (here because its host was busy), every other GPU shows the delay as opening-barrier wait. To tell a late host from a late GPU, the host call time is needed next to the kernel's entry stamp. With <code>do_cpu_sync</code> the host programs of the other GPUs also block until the late GPU has sent its counts (Test 3), so a host delay on one GPU also delays the other GPUs' host programs.</li>
<li><b>Limits for DeepEP.</b> These results are for one background size, 16 SMs, 4 GPUs and synthetic background work. The per-lane stamps of the current probe cannot give per-destination store times, because all lanes of a warp record the same completion time.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Wrong: "rank 0's cooperative dispatch launch could not get its 16 SMs while the background queue kept the GPU full, and every other rank idled for that long" (906 µs and 1,736 µs).</b> The host program on {G(0)} called dispatch {min(lag_c):.0f}–{max(lag_g):.0f} µs later because it was enqueueing the 120 background kernels; the opening wait equals this host lag to within {max(diff_bg):.0f} µs in every repeat (Test 3). The GPU did not hold the launch back by more than that.</li>
<li><b>Wrong: "Even with 30 µs background kernels the cooperative launch of dispatch waits 1–2 ms behind them" and "in the all-ranks cases the same delay happens on every rank at once".</b> There is no GPU launch delay of that size in these data (Test 3). The 8 ms GEMM anecdote has no saved data in this experiment and is now marked as such.</li>
<li><b>Wrong: "the per-destination split on clean senders isolates the receiver-side component" and the comparison "stores into rank 0 4.8 µs against 4.8 µs to each other".</b> All lanes of a token record the same completion time, so the old "per destination" medians were the same token latencies counted under each destination; they were equal by construction. The old "ranks 1–3 to each other" group also included each GPU's copies to itself. Test 2 now compares tokens that go to {G(0)} with tokens that do not, and says that this split is blurred.</li>
<li><b>Wrong explanation: "Because the per-SM store queue is shared across destinations, a receiver-side slowdown spreads to the clean senders' other destinations too".</b> No receiver-side slowdown was seen at all: the clean GPUs' loops did not change (Test 2).</li>
<li><b>Wrong method text:</b> the background is enqueued <i>after</i> the host barrier, not "before the barrier"; the Kineto step does <i>not</i> flush the L2 in E5 and runs before any background exists, so it measures only the undisturbed kernel; "the cache state is part of the subject" did not apply, because the traced repeats never flush the L2 anyway.</li>
<li><b>Imprecise: "Background intensity: the duration of one background kernel alone, measured with CUDA events".</b> True for the copy. For the GEMM the in-run measurement included cuBLAS setup (7.0–7.3 ms) and the report used a hand-entered 27 µs that is not in the data. This is now stated.</li>
<li><b>Imprecise: "C2 prepare (the HBM load of the token)".</b> C2 also contains the slot atomic and the top-k reads. The atomic median did not change, so attributing the C2 growth to the load is now stated as an inference.</li>
<li><b>Imprecise: kernel span as the measure of slowdown.</b> On the clean GPUs in the {G(0)}-only runs the span was dominated by the opening-barrier wait (host lag). Tests now use the data phase and the barrier waits separately.</li>
<li><b>Added:</b> the closing-barrier wait on the clean GPUs (the way the busy GPU's slowdown reaches them), the noise check from per-repeat values, the bound on the GPU start delay, and the unexplained first-repeat host delay.</li>
<li>The earlier version referred to other experiments by label ("as in E2", "which E6 and E9 measure", "as in E3"). Those references are removed or restated with their content.</li>
</ol></div>
'''
meta = (f"experiment E5 · runs of {C['none']['time'][:10]} · 4 × H100 on host GPUs 4–7 · scripts: e5_sweep.py, common/run_dispatch.py (--bg, --bg-ranks, --bg-iters), "
        f"e5_analyze.py")
html = report.page('E5 · Busy neighbours: which dispatch step slows down, and does it spread to other GPUs?',
                   'Memory-heavy copies or compute-heavy GEMMs run next to the traced DeepEP dispatch, on all four GPUs or on one. Four tests measure which step of the token loop slows down, whether the slowdown reaches the other GPUs, and where the long barrier waits come from.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
