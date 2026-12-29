"""Build report.html for E0 from results/*.pt (produced by e0_sweep.py -> common/run_dispatch.py).

E0 is one sweep (7 SM counts x 3 token counts = 21 runs). Every run made three measurements: the kernel time with
the probes off, the kernel time with the probes on, and three traced dispatches. The report treats four questions
answered from these measurements as four tests. Each test has its own section (question, source code, steps, what
one number means, results, reasoning, conclusion, limits) and uses only its own numbers. Section 8 is the only
place where numbers from different tests (and from experiment E1) are combined.
"""
import glob, os, sys, statistics
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, trace_layout as TL
from viz import PALETTE, INK, MUTED

BYTES_PER_TOKEN = 14464          # TokenLayout.get_num_bytes<false>(): 14,336 B hidden + 128 B metadata (see setup)
WARPS = 15                       # dispatch warps per SM (checked against the trace below)
HOST = [4, 5, 6, 7]              # rank r ran on host GPU HOST[r] (CUDA_VISIBLE_DEVICES=4,5,6,7)
G = lambda r: f'GPU {HOST[r]}'


def P(xs, p):
    xs = np.sort(np.asarray(xs, dtype=float))
    return float(xs[int(round(p / 100 * (len(xs) - 1)))]) if len(xs) else float('nan')


# =====================================================================================================
# Load every run. All stamp differences are taken in int64 first: the raw stamps are ~1.8e18 ns and a
# float64 cannot hold them to better than 256 ns.
# =====================================================================================================
STALL_FACTOR = 2.5
med = lambda xs: float(statistics.median(xs))
RUNS = {}
for f in glob.glob(os.path.join(HERE, 'results', '*.pt')):
    d = torch.load(f, weights_only=False)
    a = d['args']; S, T = a['num_sms'], a['num_tokens']; stride = WARPS * S
    run = dict(S=S, T=T, time=d.get('time', ''), auto_sms=d['ranks'][0]['auto_sms'], ranks=[], all_reps=[])
    for g in d['ranks']:
        r = g['rank']; dc = g['dst_counts']
        remote = int(dc.sum()) - int(dc[r]); total = int(dc.sum())
        run['ranks'].append(dict(rank=r, t_off=g['t_untraced_s'] * 1e6, t_on=g['t_traced_s'] * 1e6, remote=remote, total=total, k=g['k_mean']))
        for i, tr in enumerate(g['traces']):
            sm = {e: np.array([int(tr[TL.SM + s * 32 + e]) for s in range(S)], dtype=np.int64) for e in (0, 1, 2, 10, 11)}
            open_rel = int(sm[2].max())
            w = tr[TL.WARP:TL.WARP + 4 * S * WARPS].view(-1, 4)
            has = (w[:, 2] > 0).numpy()                          # warps that handled at least one token
            done = w[:, 1]
            done_us = ((done - open_rel).double() / 1e3).numpy()
            sm_of_warp = np.repeat(np.arange(S), WARPS)
            last_done = int(done[torch.from_numpy(has)].max())
            rec = tr[TL.TOK:TL.TOK + TL.TOK_STRIDE * T].view(T, TL.TOK_STRIDE)
            ok = rec[:, TL.T_ISSUE] > 0
            idx = torch.arange(T); first = idx < stride            # a warp's first token: its slot wait has nothing to wait for
            Dd = lambda x, y: (rec[:, x] - rec[:, y]).double() / 1e3
            nxt = idx + stride; hn = nxt < T
            ae = rec[:, TL.T_LANE_ATOMIC_END:TL.T_LANE_ATOMIC_END + 8]; am = ae > 0
            fi = Dd(TL.T_ISSUE, TL.T_LOAD_DONE)[ok & first]
            parts = dict(slot=Dd(TL.T_SLOTWAIT_END, TL.T_SLOTWAIT_START)[ok & ~first].tolist(),
                         prep=Dd(TL.T_LOAD_DONE, TL.T_SLOTWAIT_END)[ok].tolist(),
                         issue=Dd(TL.T_ISSUE, TL.T_LOAD_DONE)[ok].tolist(),
                         iter=Dd(TL.T_ISSUE, TL.T_SLOTWAIT_START)[ok].tolist(),
                         gap=(rec[nxt[hn], TL.T_SLOTWAIT_START] - rec[idx[hn], TL.T_ISSUE]).double().tolist(),
                         atomic=(ae - rec[:, TL.T_ATOMIC_START:TL.T_ATOMIC_START + 1])[am].double().tolist())
            # issue-rate timeline: bytes whose stores were issued, in 20 bins of this trace's data plane
            nd = (rec[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + 8] > 0).sum(1)
            t_iss = ((rec[ok, TL.T_ISSUE] - open_rel).double() / 1e3).numpy()
            span = (last_done - open_rel) / 1e3
            edges = np.linspace(0, span, 21)
            h, _ = np.histogram(t_iss, edges, weights=nd[ok].numpy() * BYTES_PER_TOKEN)
            rate = h / np.diff(edges) / 1e3                      # bytes per µs / 1e3 = GB/s
            running = np.array([(done_us[has] > e).mean() for e in edges[:-1]])
            sms_used = [s for s in range(S) if ((sm_of_warp == s) & has).any()]
            per_sm_med = np.array([np.median(done_us[(sm_of_warp == s) & has]) for s in sms_used])
            within = np.median([np.ptp(done_us[(sm_of_warp == s) & has]) for s in sms_used if ((sm_of_warp == s) & has).sum() > 1])
            run['all_reps'].append(dict(
                rank=r, rep=i, first_issue=float(fi.median()) if fi.numel() else 0.0, parts=parts,
                open_wait=(open_rel - int(sm[1].min())) / 1e3,
                data=(last_done - open_rel) / 1e3, close=(int(sm[10].max()) - last_done) / 1e3,
                after_open=(int(sm[11].max()) - open_rel) / 1e3,
                first_done=float(done_us[has].min()), median_done=float(np.median(done_us[has])),
                spread=float(np.ptp(done_us[has])), within_sm=float(within), between_sm=float(np.ptp(per_sm_med)),
                remote_rate=remote * BYTES_PER_TOKEN / ((last_done - open_rel) / 1e9) / 1e9,
                tok_min=int(w[:, 2].min()), tok_max=int(w[:, 2].max()),
                rate=rate, running=running, done_us=done_us, has=has, sm_of_warp=sm_of_warp))
    # ---- screen for the start-of-dispatch stall: a repeat whose first-token issue time (median over GPUs)
    # is more than STALL_FACTOR times that of the run's quickest repeat is left out of Tests 3 and 4.
    m = {i: med([x['first_issue'] for x in run['all_reps'] if x['rep'] == i]) for i in range(3)}
    run['first_issue_by_rep'] = m
    run['stalled'] = [i for i in range(3) if m[i] > STALL_FACTOR * min(m.values())]
    run['reps'] = [x for x in run['all_reps'] if x['rep'] not in run['stalled']]
    run['kept'] = sorted({x['rep'] for x in run['reps']})
    run['parts'] = {k: [v for x in run['reps'] for v in x['parts'][k]] for k in ('slot', 'prep', 'issue', 'iter', 'gap', 'atomic')}
    RUNS[(S, T)] = run

SMS = sorted({k[0] for k in RUNS}); TOKS = sorted({k[1] for k in RUNS}); TMAX = max(TOKS)
COL = {t: PALETTE[i] for i, t in enumerate(TOKS)}
R = lambda S, T: RUNS[(S, T)]
first_run = R(SMS[0], TOKS[0])
AUTO = first_run['auto_sms']
DATES = sorted(r['time'] for r in RUNS.values())
K_MEAN = statistics.mean(x['k'] for x in R(SMS[0], TMAX)['ranks'])
own_frac = statistics.mean((x['total'] - x['remote']) / x['total'] for x in R(SMS[0], TMAX)['ranks'])

# =====================================================================================================
# Test 1: send rate against SM count (Kineto, probes off)
# =====================================================================================================
for run in RUNS.values():
    rr = [x['remote'] * BYTES_PER_TOKEN / (x['t_off'] / 1e6) / 1e9 for x in run['ranks']]
    ra = [x['total'] * BYTES_PER_TOKEN / (x['t_off'] / 1e6) / 1e9 for x in run['ranks']]
    run['t_us'] = statistics.mean(x['t_off'] for x in run['ranks'])
    run['remote_gbs'] = statistics.mean(rr); run['total_gbs'] = statistics.mean(ra)
    run['remote_lo'], run['remote_hi'] = min(rr), max(rr)
    run['per_sm'] = run['remote_gbs'] / run['S']
t1_rows = [[r['S'], r['T'], f"{r['t_us']:.1f}", f"{r['remote_gbs']:.0f}", f"{r['remote_lo']:.0f}–{r['remote_hi']:.0f}", f"{r['total_gbs']:.0f}", f"{r['per_sm']:.1f}"]
           for r in sorted(RUNS.values(), key=lambda r: (r['T'], r['S']))]
base_sm = R(SMS[0], TMAX)['per_sm']                     # per-SM rate at the smallest SM count, largest token count
top = max(R(s, TMAX)['remote_gbs'] for s in SMS)
f, axs = viz.fig(9.6, 3.7, ncols=2)
ax = axs[0]
for t in TOKS:
    ys = [R(s, t)['remote_gbs'] for s in SMS]
    ax.plot(SMS, ys, marker='o', color=COL[t]); viz.end_label(ax, SMS[-1], ys[-1], f'{t} tokens', COL[t])
xs = np.array(SMS, dtype=float)
xl = np.array([SMS[0], 10.0]); ax.plot(xl, base_sm * xl, color=MUTED, lw=1, ls='--')
ax.annotate(f'← dashed: {base_sm:.0f} GB/s × SMs', (10.8, 322), fontsize=8, color=MUTED, ha='left', va='center')
ax.set_ylim(0, 340); ax.set_xticks(SMS); ax.set_xlabel('SMs used by the kernel'); ax.set_ylabel('GB/s to other GPUs, per GPU')
ax.set_title('(a) Send rate of one GPU')
ax = axs[1]
for t in TOKS:
    ys = [R(s, t)['per_sm'] for s in SMS]
    ax.plot(SMS, ys, marker='o', color=COL[t])
ax.plot(xs, [base_sm] * len(xs), color=MUTED, lw=1, ls='--'); ax.annotate('dashed: each SM keeps its own rate', (14, base_sm), xytext=(0, 5), textcoords='offset points', fontsize=8, color=MUTED)
cx = np.linspace(top / 39, SMS[-1], 100); ax.plot(cx, top / cx, color=MUTED, lw=1, ls=':')
ax.annotate(f'dotted: GPU total fixed at {top:.0f} GB/s', (12.5, 27), fontsize=8, color=MUTED, ha='left')
ax.set_ylim(0, 40); ax.set_xticks(SMS); ax.set_xlabel('SMs used by the kernel'); ax.set_ylabel('GB/s to other GPUs, per SM')
ax.set_title('(b) The same rate divided by the SM count')
fig_t1 = viz.to_svg(f)
r2, r4, r8, r12, r16, r32 = (R(s, TMAX) for s in (2, 4, 8, 12, 16, 32))

# =====================================================================================================
# Test 2: probe cost (Kineto, probes on vs off)
# =====================================================================================================
for run in RUNS.values():
    run['cost'] = med([x['t_on'] / x['t_off'] - 1 for x in run['ranks']]) * 100
costs = [r['cost'] for r in RUNS.values()]
t2_rows = [[f'{s} SMs'] + [f"{R(s, t)['cost']:+.1f} %" for t in TOKS] for s in SMS]

# =====================================================================================================
# Test 3: kernel phases and the tail (traced dispatches, SM-level stamps and warp records)
# =====================================================================================================
def rep_stat(run, key, fn=med):
    return fn([x[key] for x in run['reps']])


def slow_data(run):
    """Median over repeats of the largest data plane among the four GPUs (the GPU that finishes last)."""
    return med([max(x['data'] for x in run['reps'] if x['rep'] == i) for i in run['kept']])


def close_check(run):
    """For each repeat: (largest - smallest) over GPUs of data plane + closing wait; and the smallest closing wait."""
    dev, cmin = [], []
    for i in run['kept']:
        xs = [x for x in run['reps'] if x['rep'] == i]
        s = [x['data'] + x['close'] for x in xs]; dev.append(max(s) - min(s)); cmin.append(min(x['close'] for x in xs))
    return med(dev), med(cmin)


t3_rows = []
for run in sorted(RUNS.values(), key=lambda r: (r['T'], r['S'])):
    dev, cmin = close_check(run)
    t3_rows.append([run['S'], run['T'], len(run['reps']), f"{run['reps'][0]['tok_min']}–{run['reps'][0]['tok_max']}", f"{rep_stat(run, 'after_open'):.0f}", f"{rep_stat(run, 'data'):.0f}",
                    f"{rep_stat(run, 'remote_rate'):.0f}", f"{slow_data(run):.0f}", f"{rep_stat(run, 'close'):.1f}", f"{cmin:.1f}", f"{dev:.1f}",
                    f"{rep_stat(run, 'first_done'):.0f}", f"{rep_stat(run, 'spread'):.0f}"])
stall_reps = sorted((s, t, i) for (s, t), run in RUNS.items() for i in run['stalled'])
stall_vals = [x['first_issue'] for run in RUNS.values() for x in run['all_reps'] if x['rep'] in run['stalled']]
normal_vals = [x['first_issue'] for run in RUNS.values() for x in run['all_reps'] if x['rep'] not in run['stalled']]
stall_rows = [[run['S'], run['T']] + [f"{run['first_issue_by_rep'][i]:.0f}" for i in range(3)] + [', '.join(str(i + 1) for i in run['stalled']) or '—']
              for run in sorted(RUNS.values(), key=lambda r: (r['T'], r['S']))]
n_big = sum(1 for run in RUNS.values() if run['T'] >= 1024)
n_big_rep2 = sum(1 for run in RUNS.values() if run['T'] >= 1024 and 1 in run['stalled'])
open_waits = [x['open_wait'] for run in RUNS.values() for x in run['reps']]
f, ax = viz.fig(8.6, 3.6)
for t in TOKS:
    ys = [rep_stat(R(s, t), 'remote_rate') for s in SMS]
    ax.plot(SMS, ys, marker='o', color=COL[t]); viz.end_label(ax, SMS[-1], ys[-1], f'{t} tokens', COL[t])
ax.set_ylim(0, 340); ax.set_xticks(SMS); ax.set_xlabel('SMs used by the kernel'); ax.set_ylabel('GB/s to other GPUs, per GPU')
ax.set_title('Send rate during the data plane only')
fig_t3a = viz.to_svg(f)

# finish times by SM, one trace (GPU 4, first repeat)
EARLY_WARPS = [3, 7, 11]      # dispatch warps whose block warp index (4 notify warps + idx) is 3 mod 4


def early_offset(run):
    """Median over (trace, SM) of: median finish of dispatch warps 3, 7, 11 minus median finish of the other 12."""
    out = []
    for x in run['reps']:
        for sidx in range(run['S']):
            dd = x['done_us'][sidx * WARPS:(sidx + 1) * WARPS]
            out.append(np.median(dd[EARLY_WARPS]) - np.median(np.delete(dd, EARLY_WARPS)))
    return med(out)


def early_rank(run):
    """Fraction of (trace, SM) in which warps 3, 7, 11 are exactly the three earliest finishers."""
    hits = n = 0
    for x in run['reps']:
        for sidx in range(run['S']):
            dd = x['done_us'][sidx * WARPS:(sidx + 1) * WARPS]
            hits += set(np.argsort(dd)[:3].tolist()) == set(EARLY_WARPS); n += 1
    return hits, n

f, axs = viz.fig(9.6, 3.5, ncols=2, gridspec_kw=dict(width_ratios=[1, 3]))
for ax, s in zip(axs, (2, 16)):
    x = R(s, TMAX)['reps'][0]
    m = x['has']
    widx = np.arange(len(x['done_us'])) % WARPS
    jitter = (widx - WARPS / 2) * 0.02
    odd = np.isin(widx, EARLY_WARPS)
    ax.scatter(x['sm_of_warp'][m & ~odd] + jitter[m & ~odd], x['done_us'][m & ~odd], s=9, color=PALETTE[0], alpha=0.8, linewidths=0, label='the other 12 dispatch warps')
    ax.scatter(x['sm_of_warp'][m & odd] + jitter[m & odd], x['done_us'][m & odd], s=11, color=PALETTE[1], alpha=0.9, linewidths=0, label='dispatch warps 3, 7, 11')
    ax.set_xticks(range(s)); ax.set_xticklabels([str(i) if (s <= 4 or i % 2 == 0) else '' for i in range(s)], fontsize=8)
    ax.set_xlabel('SM (block number)'); ax.set_title(f'({"a" if s == 2 else "b"}) {s} SMs')
axs[0].set_ylabel('µs after the opening barrier')
axs[1].legend(fontsize=8, loc='center left', bbox_to_anchor=(0.14, 0.47), frameon=False)
fig_t3b = viz.to_svg(f)

# issue rate and warps still running, against time in the data plane (mean of 12 traces per configuration)
f, axs = viz.fig(9.6, 3.5, ncols=2)
xb = (np.arange(20) + 0.5) * 5
for i, s in enumerate((2, 8, 16, 32)):
    run = R(s, TMAX); c = PALETTE[[0, 2, 1, 6][i]]
    rate = np.mean([x['rate'] for x in run['reps']], axis=0); runn = np.mean([x['running'] for x in run['reps']], axis=0) * 100
    axs[0].plot(xb, rate, color=c, marker='o', ms=3); viz.end_label(axs[0], xb[-1], rate[-1], f'{s} SMs', c)
    axs[1].plot(xb, runn, color=c, marker='o', ms=3); viz.end_label(axs[1], xb[-1], runn[-1], f'{s} SMs', c)
axs[0].set_ylim(0, 500); axs[0].set_xlabel('% of the data plane'); axs[0].set_ylabel('GB/s of stores issued (all destinations)')
axs[0].set_title('(a) Rate at which stores are issued')
axs[1].set_ylim(0, 105); axs[1].set_xlabel('% of the data plane'); axs[1].set_ylabel('% of warps not yet finished')
axs[1].set_title('(b) Warps still working')
fig_t3c = viz.to_svg(f)
x16 = R(16, TMAX)
rate16 = np.mean([x['rate'] for x in x16['reps']], axis=0); run16 = np.mean([x['running'] for x in x16['reps']], axis=0)
peak16 = rate16[:14].max(); tail16 = rate16[14:].mean()
iters = {(s, t): P(R(s, t)['parts']['iter'], 50) for s in SMS for t in TOKS}
cc16 = [[f'repeat {i + 1}'] + [f"{x['data']:.0f} / {x['close']:.1f} / {x['data'] + x['close']:.0f}" for x in sorted([y for y in x16['reps'] if y['rep'] == i], key=lambda y: y['rank'])] for i in x16['kept']]

# =====================================================================================================
# Test 4: inside the per-token loop (per-token stamps)
# =====================================================================================================
t4_rows = []
for run in sorted(RUNS.values(), key=lambda r: (r['T'], r['S'])):
    p = run['parts']
    t4_rows.append([run['S'], run['T'], f"{P(p['iter'], 50):.1f}", f"{P(p['slot'], 50):.2f}" if p['slot'] else '—', f"{P(p['slot'], 99):.1f}" if p['slot'] else '—',
                    f"{P(p['prep'], 50):.2f}", f"{P(p['issue'], 50):.2f}", f"{P(p['issue'], 99):.1f}", f"{P(p['gap'], 50):.0f}" if p['gap'] else '—',
                    f"{P(p['atomic'], 50):.0f} / {P(p['atomic'], 99):.0f}"])
parts = [('slot', 'slot wait', PALETTE[1]), ('prep', 'prepare', PALETTE[0]), ('issue', 'issue', PALETTE[3])]
f, axs = viz.fig(9.6, 3.7, ncols=2)
x = np.arange(len(SMS)); bottom = np.zeros(len(SMS))
for k, lab, c in parts:
    v = np.array([P(R(s, TMAX)['parts'][k], 50) for s in SMS])
    axs[0].bar(x, v, bottom=bottom, color=c, width=0.62, label=lab); bottom += v
axs[0].plot(x, [P(R(s, TMAX)['parts']['iter'], 50) for s in SMS], 'o', color=INK, ms=4, label='whole iteration (p50)')
axs[0].set_xticks(x); axs[0].set_xticklabels([str(s) for s in SMS]); axs[0].set_xlabel('SMs used by the kernel'); axs[0].set_ylabel('µs per token (p50)')
axs[0].set_title(f'(a) Parts of one iteration, {TMAX} tokens'); axs[0].legend(fontsize=8, loc='upper left')
bottom = np.zeros(len(SMS))
for k, lab, c in parts:
    v = np.array([P(R(s, TMAX)['parts'][k], 50) for s in SMS]); tot = np.sum([[P(R(s, TMAX)['parts'][kk], 50) for s in SMS] for kk, _, _ in parts], axis=0)
    axs[1].bar(x, v / tot * 100, bottom=bottom, color=c, width=0.62); bottom += v / tot * 100
    for xi, (b0, vv) in enumerate(zip(bottom - v / tot * 100, v / tot * 100)):
        axs[1].annotate(f'{vv:.0f}', (xi, b0 + vv / 2), ha='center', va='center', fontsize=7.5, color='white')
axs[1].set_xticks(x); axs[1].set_xticklabels([str(s) for s in SMS]); axs[1].set_xlabel('SMs used by the kernel'); axs[1].set_ylabel('% of the sum of the three parts'); axs[1].set_ylim(0, 100)
axs[1].set_title('(b) The same parts as shares')
fig_t4a = viz.to_svg(f)
f, axs = viz.fig(9.6, 3.5, ncols=2, sharey=False)
for t in TOKS:
    ok_s = [s for s in SMS if R(s, t)['parts']['slot']]
    y0 = [P(R(s, t)['parts']['slot'], 50) for s in ok_s]
    axs[0].plot(ok_s, y0, marker='o', color=COL[t]); viz.end_label(axs[0], ok_s[-1], y0[-1], f'{t} tokens', COL[t])
    ys = [P(R(s, t)['parts']['slot'], 99) for s in ok_s]
    axs[1].plot(ok_s, ys, marker='o', color=COL[t]); viz.end_label(axs[1], ok_s[-1], ys[-1], f'{t} tokens', COL[t])
for ax, name in zip(axs, ('p50', 'p99')):
    ax.set_xticks(SMS); ax.set_xlabel('SMs used by the kernel'); ax.set_ylabel('µs'); ax.set_title(f'({"a" if name == "p50" else "b"}) Slot wait, {name}')
axs[0].set_ylim(0, 14); axs[1].set_ylim(0, 50)
fig_t4b = viz.to_svg(f)
P4 = {s: {k: P(R(s, TMAX)['parts'][k], 50) for k in ('slot', 'prep', 'issue', 'iter')} for s in SMS}
share = {s: {k: P4[s][k] / (P4[s]['slot'] + P4[s]['prep'] + P4[s]['issue']) * 100 for k in ('slot', 'prep', 'issue')} for s in SMS}
gaps_all = [g for run in RUNS.values() for g in run['parts']['gap']]
atom_all = [a for run in RUNS.values() for a in run['parts']['atomic']]

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
kernel_svg = '''<svg viewBox="0 0 880 300" role="img" aria-label="Timeline of one dispatch kernel on one GPU: kernel entry, opening barrier, then notify warps count tokens while dispatch warps send tokens, then the closing barrier and kernel end. The numbered stamps mark where the probes read the clock.">
<defs><marker id="ka" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">One dispatch kernel on one GPU (the same happens on all four GPUs at once)</text>
<path d="M20 250 L860 250" class="ln" marker-end="url(#ka)"/><text x="852" y="270" text-anchor="end" class="small">time →</text>
<rect x="30" y="50" width="110" height="170" rx="6" class="box"/><text x="85" y="72" text-anchor="middle" class="head">opening</text><text x="85" y="88" text-anchor="middle" class="head">barrier</text>
<text x="85" y="112" text-anchor="middle" class="small">every GPU waits</text><text x="85" y="126" text-anchor="middle" class="small">until all four</text><text x="85" y="140" text-anchor="middle" class="small">GPUs are here</text>
<rect x="155" y="50" width="200" height="50" rx="6" class="box-type"/><text x="255" y="72" text-anchor="middle">4 notify warps per SM</text><text x="255" y="88" text-anchor="middle" class="small">count tokens per destination</text>
<rect x="155" y="112" width="520" height="108" rx="6" class="box-acc"/><text x="165" y="132" class="head">15 dispatch warps per SM: the data plane</text>
<text x="165" y="152" class="small">each warp takes one token at a time and sends it to every GPU that needs it (Figure 2)</text>
<rect x="165" y="164" width="300" height="14" rx="3" class="box"/><rect x="165" y="184" width="440" height="14" rx="3" class="box"/><rect x="165" y="204" width="500" height="10" rx="3" class="box"/>
<text x="470" y="175" class="small">a fast warp ends</text><text x="610" y="195" class="small">…</text>
<rect x="690" y="50" width="110" height="170" rx="6" class="box"/><text x="745" y="72" text-anchor="middle" class="head">closing</text><text x="745" y="88" text-anchor="middle" class="head">barrier</text>
<text x="745" y="112" text-anchor="middle" class="small">waits until every</text><text x="745" y="126" text-anchor="middle" class="small">GPU has sent all</text><text x="745" y="140" text-anchor="middle" class="small">its tokens</text>
<circle cx="30" cy="250" r="5" class="fill-ok"/><text x="30" y="285" text-anchor="middle" class="small">entry</text>
<circle cx="140" cy="250" r="5" class="fill-ok"/><text x="140" y="285" text-anchor="middle" class="small">release</text>
<circle cx="665" cy="250" r="5" class="fill-ok"/><text x="652" y="285" text-anchor="middle" class="small">last warp done</text>
<circle cx="800" cy="250" r="5" class="fill-ok"/><text x="800" y="285" text-anchor="middle" class="small">release</text>
<path d="M140 238 L665 238" class="ln-acc"/><text x="400" y="234" text-anchor="middle" class="small">data plane</text>
<path d="M665 238 L800 238" class="ln-warn"/><text x="732" y="234" text-anchor="middle" class="small">closing wait</text>
</svg>'''

loop_svg = '''<svg viewBox="0 0 880 270" role="img" aria-label="One iteration of a dispatch warp's per-token loop: slot wait, prepare (load the token, look up destinations, take slot numbers), issue (start one bulk copy per destination GPU). The numbers mark the clock readings.">
<defs><marker id="la" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">One iteration of the per-token loop of one dispatch warp (token k)</text>
<rect x="20" y="44" width="180" height="74" rx="6" class="box-warn"/><text x="110" y="64" text-anchor="middle" class="head">slot wait</text>
<text x="110" y="82" text-anchor="middle" class="mono">wait_group 0</text><text x="110" y="98" text-anchor="middle" class="small">until the copies of token k−1</text><text x="110" y="111" text-anchor="middle" class="small">have left this SM</text>
<rect x="215" y="44" width="380" height="74" rx="6" class="box-acc"/><text x="405" y="64" text-anchor="middle" class="head">prepare</text>
<text x="405" y="82" text-anchor="middle" class="small">start loading token k (14,336 B) into shared memory;</text><text x="405" y="96" text-anchor="middle" class="small">read its 8 expert numbers; one atomic add per destination</text><text x="405" y="110" text-anchor="middle" class="small">GPU to get a slot; wait until the load has arrived</text>
<rect x="610" y="44" width="250" height="74" rx="6" class="box-type"/><text x="735" y="64" text-anchor="middle" class="head">issue</text>
<text x="735" y="82" text-anchor="middle" class="small">compute the destination addresses;</text><text x="735" y="96" text-anchor="middle" class="mono">cp.async.bulk ×(1–4) + commit</text><text x="735" y="110" text-anchor="middle" class="small">one 14,464 B copy per destination</text>
<g>
<circle cx="20" cy="140" r="5" class="fill-ok"/><text x="20" y="160" text-anchor="middle" class="mono">[1]</text>
<circle cx="207" cy="140" r="5" class="fill-ok"/><text x="207" y="160" text-anchor="middle" class="mono">[2]</text>
<circle cx="340" cy="140" r="5" class="fill-ok"/><text x="340" y="160" text-anchor="middle" class="mono">[3]</text>
<circle cx="470" cy="140" r="5" class="fill-ok"/><text x="470" y="160" text-anchor="middle" class="mono">[4]</text>
<circle cx="602" cy="140" r="5" class="fill-ok"/><text x="602" y="160" text-anchor="middle" class="mono">[5]</text>
<circle cx="860" cy="140" r="5" class="fill-ok"/><text x="860" y="160" text-anchor="middle" class="mono">[6]</text>
</g>
<text x="20" y="190" class="small">[1] loop top, before the wait.  [2] the wait returned.  [3] before the atomic adds.  [4] after the atomic adds (one per lane that did one).</text>
<text x="20" y="207" class="small">[5] the token is in shared memory.  [6] all copies of token k are started.  Then the loop goes back to [1] for token k + 15 × SMs.</text>
<text x="20" y="232" class="small">The copies of token k run in the background. The slot wait at the top of the next iteration waits for them, because the</text>
<text x="20" y="249" class="small">warp has only one shared-memory slot and must not overwrite token k before its copies have read it.</text>
</svg>'''

proc_svg = '''<svg viewBox="0 0 880 210" role="img" aria-label="What one run of the sweep does: start four processes, warm up, time 20 dispatches with the probes off, time 20 with the probes on, record three traced dispatches, save">
<defs><marker id="pa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One run (one SM count, one token count); the sweep repeats it 21 times</text>
<rect x="20" y="40" width="130" height="66" rx="8" class="box"/><text x="85" y="62" text-anchor="middle" class="head">1 · start</text><text x="85" y="80" text-anchor="middle" class="small">4 processes,</text><text x="85" y="94" text-anchor="middle" class="small">one per GPU 4–7</text>
<rect x="170" y="40" width="120" height="66" rx="8" class="box"/><text x="230" y="62" text-anchor="middle" class="head">2 · warm-up</text><text x="230" y="80" text-anchor="middle" class="small">3 dispatches,</text><text x="230" y="94" text-anchor="middle" class="small">not used</text>
<rect x="310" y="40" width="170" height="66" rx="8" class="box-acc"/><text x="395" y="62" text-anchor="middle" class="head">3 · probes off</text><text x="395" y="80" text-anchor="middle" class="small">20 dispatches timed</text><text x="395" y="94" text-anchor="middle" class="small">by Kineto → Tests 1, 2</text>
<rect x="500" y="40" width="170" height="66" rx="8" class="box-acc"/><text x="585" y="62" text-anchor="middle" class="head">4 · probes on</text><text x="585" y="80" text-anchor="middle" class="small">20 dispatches timed</text><text x="585" y="94" text-anchor="middle" class="small">by Kineto → Test 2</text>
<rect x="690" y="40" width="170" height="66" rx="8" class="box-ok"/><text x="775" y="62" text-anchor="middle" class="head">5 · traced</text><text x="775" y="80" text-anchor="middle" class="small">3 dispatches, stamps</text><text x="775" y="94" text-anchor="middle" class="small">kept → Tests 3, 4</text>
<path d="M150 73 L168 73 M290 73 L308 73 M480 73 L498 73 M670 73 L688 73" class="ln-mut" marker-end="url(#pa)"/>
<text x="20" y="136" class="small">Steps 3 and 4: before each timed dispatch the L2 cache is flushed, the GPU sleeps about 10 ms, and the four processes meet in an all-reduce,</text>
<text x="20" y="152" class="small">so the four GPUs start the dispatch together. Kineto (the PyTorch profiler) reports the mean duration of the dispatch kernel on each GPU.</text>
<text x="20" y="176" class="small">Step 5: zero the trace buffer, run one dispatch, wait for the GPU, copy the trace buffer to the host. In the version of the driver used for E0,</text>
<text x="20" y="192" class="small">there was no barrier between the processes before a traced dispatch, so the four GPUs could start it at different times.</text>
</svg>'''

predict_svg = '''<svg viewBox="0 0 880 250" role="img" aria-label="Two predictions for the send rate as SMs are added. If each SM has its own limit, the GPU's rate grows in proportion to the SM count and the per-SM rate stays flat. If the whole GPU has one limit, the GPU's rate stays flat and the per-SM rate falls as one over the SM count.">
<text x="20" y="20" class="head">Prediction A: the limit is inside each SM</text><text x="20" y="36" class="small">(each SM sends at its own fixed rate)</text>
<text x="460" y="20" class="head">Prediction B: the limit is shared by the whole GPU</text><text x="460" y="36" class="small">(adding SMs only splits the same total)</text>
<g transform="translate(40,55)">
<path d="M0 0 L0 140 L170 140" class="ln"/><text x="85" y="160" class="small" text-anchor="middle">SMs →</text><text x="4" y="10" class="small">GPU rate</text>
<path d="M0 140 L160 20" class="ln-acc"/>
<path d="M210 0 L210 140 L380 140" class="ln"/><text x="295" y="160" class="small" text-anchor="middle">SMs →</text><text x="214" y="10" class="small">rate per SM</text>
<path d="M210 70 L370 70" class="ln-acc"/>
</g>
<g transform="translate(480,55)">
<path d="M0 0 L0 140 L170 140" class="ln"/><text x="85" y="160" class="small" text-anchor="middle">SMs →</text><text x="4" y="10" class="small">GPU rate</text>
<path d="M0 140 L30 50 L160 50" class="ln-warn"/>
<path d="M210 0 L210 140 L380 140" class="ln"/><text x="295" y="160" class="small" text-anchor="middle">SMs →</text><text x="214" y="10" class="small">rate per SM</text>
<path d="M225 25 C250 85 300 110 370 120" class="ln-warn"/>
</g>
<text x="20" y="240" class="small">Both can be true in turn: A while the SMs are few, B once they are many. The SM count where the curve bends tells where one limit hands over to the other.</text>
</svg>'''

# ---------- source-code pointers (line numbers resolved when the report is built) ----------
E0D = 'experiments/observability-exploration/h100x4/E0-window-vs-links/'
CMD = 'experiments/observability-exploration/h100x4/common/'
DE = 'deep_ep/include/deep_ep/'
S0 = lambda f, pat: report.src(E0D + f, pat)
SC = lambda f, pat: report.src(CMD + f, pat)
SD = lambda f, pat: report.src(DE + f, pat)
PATCH = 'apply_trace_patch.py'
SRC = {
 'setup': report.source_box([
    ('the sweep: SM counts, token counts, repeats, CPU pinning', S0('e0_sweep.py', 'sms_list = [2, 4, 8, 12, 16, 24, 32]') + ', ' + S0('e0_sweep.py', 'tok_list = [256, 1024, 4096]') + ', ' + S0('e0_sweep.py', "'--repeats', '3', '--num-tests', '20'")),
    ('one run: start one process per GPU', SC('run_dispatch.py', 'mp.spawn(worker')),
    ('random tokens and uniform routing (DeepEP\'s own generator)', SC('run_dispatch.py', 'scores = get_unbalanced_scores(')),
    ('the dispatch call and its arguments', SC('run_dispatch.py', 'def run(stats):')),
    ('trace buffer handed to the kernel', SC('trace_layout.py', 'def alloc_trace(') + ', probes switched on by ' + SC(PATCH, 'const bool tr_on = TR != nullptr')),
    ('bytes per token row (14,464 B)', SD('layout/ep/token.cuh', 'num_topk * (sizeof(int) + sizeof(float)) +') + ', ' + SD('layout/ep/token.cuh', 'math::align(num_metadata_bytes, kNumTMAAlignmentBytes), kNumRDMAAlignmentBytes);')),
    ('number of dispatch warps per SM (fills shared memory, at most 28)', report.src('csrc/kernels/ep/dispatch.hpp', 'num_dispatch_warps = std::min<int>(') + '; notify warps: ' + report.src('csrc/kernels/ep/dispatch.hpp', 'constexpr int kNumNotifyWarps = 4;')),
    ('load the results and compute every number on this page', S0('e0_analyze.py', '# Load every run.')),
 ]),
 't1': report.source_box([
    ('timing with the probes off (Kineto, 20 dispatches)', SC('run_dispatch.py', "t_off = bench_kineto(")),
    ('what Kineto does before each dispatch (L2 flush, sleep, all-reduce)', report.src('deep_ep/utils/testing.py', 'flush_l2_cache(flush_l2)') + ', ' + report.src('deep_ep/utils/testing.py', 'dist.all_reduce(dummy)')),
    ('tokens sent to each GPU', SC('run_dispatch.py', 'dst_counts = uniq_per_token.sum(dim=0).cpu()')),
    ('loop over SM counts and token counts', S0('e0_sweep.py', 'for sms, tok in itertools.product(sms_list, tok_list):')),
    ('send rate, table and Figure 4', S0('e0_analyze.py', '# Test 1: send rate')),
 ]),
 't2': report.source_box([
    ('timing with the probes off and on (same compiled kernel)', SC('run_dispatch.py', "t_off = bench_kineto(") + ', ' + SC('run_dispatch.py', "t_on = bench_kineto(")),
    ('trace buffer without the magic word (probes off)', SC('run_dispatch.py', 'trace_off[TL.HDR] = 0')),
    ('cost per configuration', S0('e0_analyze.py', '# Test 2: probe cost')),
 ]),
 't3': report.source_box([
    ('stamp: opening barrier arrive / release (thread 0 of each SM)', SC(PATCH, 'TR[trace::kSM + sm_idx * 32 + 1] = trace::now();') + ', ' + SC(PATCH, 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();')),
    ('stamp: a warp is done (after its final wait), and its token count', SC(PATCH, 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('stamp: closing barrier release, kernel end', SC(PATCH, 'TR[trace::kSM + sm_idx * 32 + 10] = trace::now();') + ', ' + SC(PATCH, 'TR[trace::kSM + sm_idx * 32 + 11] = trace::now();')),
    ('the traced dispatches and the copy of the trace', SC('run_dispatch.py', 'for r in range(args.repeats):') + ', ' + SC('run_dispatch.py', 'traces.append(trace_on.detach().cpu().clone())')),
    ('warp roles: the first 4 warps of a block notify, the rest dispatch', SD('impls/ep/dispatch.cuh', 'const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;')),
    ('data plane, closing wait, finish spread, issue-rate timeline', S0('e0_analyze.py', "run['all_reps'].append(dict(")),
    ('screening of stalled repeats', S0('e0_analyze.py', '# ---- screen for the start-of-dispatch stall')),
    ('table and Figures 6–8', S0('e0_analyze.py', '# Test 3: kernel phases')),
 ]),
 't4': report.source_box([
    ('stamps [1] and [2]: around the slot wait', SC(PATCH, 'if (tr_on) t_slot_wait_start = trace::now();') + ', ' + SC(PATCH, 'const int64_t t_done = trace::now();')),
    ('stamps [3] and [4]: around the atomic adds', SC(PATCH, 'const int64_t t_atomic_start = tr_on ? trace::now() : 0;') + ', ' + SC(PATCH, 'const int64_t t_atomic_end = trace::now();')),
    ('stamp [5]: token loaded', SC(PATCH, 'TOKREC(token_idx)[5] = trace::now();')),
    ('stamp [6]: copies started', SC(PATCH, 'const int64_t t_issue = trace::now();')),
    ('the loop in DeepEP that the stamps surround', SD('impls/ep/dispatch.cuh', 'ptx::tma_store_wait();') + ' to ' + SD('impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr')),
    ('parts of an iteration, pooled over the traces used', S0('e0_analyze.py', "parts = dict(slot=")),
    ('table and Figures 9–10', S0('e0_analyze.py', '# Test 4: inside the per-token loop')),
 ]),
 'deepep': report.source_box([
    ('static split of tokens over warps', SD('impls/ep/dispatch.cuh', 'const auto token_start = dispatch_warp_idx * kNumSMs + sm_idx;') + ', ' + SD('impls/ep/dispatch.cuh', 'const auto token_stride = kNumDispatchWarps * kNumSMs;')),
    ('slot wait at the loop top; one slot per warp', SD('impls/ep/dispatch.cuh', 'ptx::tma_store_wait();')),
    ('slot number from an atomic add per destination GPU', SD('impls/ep/dispatch.cuh', 'stored_dst_slot_idx = atomicAdd(')),
    ('one bulk copy per destination GPU', SD('impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr')),
    ('closing barrier: flush the copies, then meet the other GPUs', SD('impls/ep/dispatch.cuh', 'comm::kDispatchTag1, true, true, false') + ', ' + SD('comm/barrier.cuh', 'void gpu_barrier(')),
    ('DeepEP\'s own choice of SM count (20 here)', report.src('deep_ep/buffers/ep.py', 'def get_theoretical_num_sms(self, num_experts: int, num_topk: int,')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
ar = lambda s, t: rep_stat(R(s, t), 'remote_rate')
x16s = sorted(x16['reps'], key=lambda y: (y['rep'], y['rank']))
spread16 = rep_stat(x16, 'spread'); within16 = rep_stat(x16, 'within_sm'); between16 = rep_stat(x16, 'between_sm')
data16 = rep_stat(x16, 'data'); first16 = rep_stat(x16, 'first_done'); mdone16 = rep_stat(x16, 'median_done')
eo = {sm_: early_offset(R(sm_, TMAX)) for sm_ in SMS}; er16 = early_rank(x16); er_all = [early_rank(R(sm_, TMAX)) for sm_ in SMS]
x2 = R(2, TMAX); spread2 = rep_stat(x2, 'spread'); within2 = rep_stat(x2, 'within_sm'); between2 = rep_stat(x2, 'between_sm'); data2 = rep_stat(x2, 'data'); mdone2 = rep_stat(x2, 'median_done')
fixed256 = [R(s, 256)['t_us'] - rep_stat(R(s, 256), 'data') for s in SMS if s >= 8]
slow_rank = statistics.mode([min([y for y in x16['reps'] if y['rep'] == i], key=lambda y: y['close'])['rank'] for i in x16['kept']])
cmin16 = close_check(x16)[1]
e1_sm_remote, e1_sm_local, e1_gpu_one = 50.3, 62.6, 352.4      # experiment E1, Test 5 (results/e1_results.json in the E1 folder)
mix = 1 / ((1 - own_frac) / e1_sm_remote + own_frac / e1_sm_local)
body = f'''
<div class="callout"><b>How to read this report.</b> E0 ran <b>one sweep</b>: the unmodified DeepEP dispatch at 7 SM counts × 3 token counts, 21 runs. Each run made three measurements: the kernel time with the timing probes off, the kernel time with the probes on, and three dispatches with the probes on whose stamps were kept. From these the report answers <b>four separate questions</b>, one per section. Each section has the same parts: question, source code, steps, what one number means, results, reasoning, conclusion and limits. A section uses only its own numbers. Section 7 is the only place where numbers from different tests are put together, and there each number is repeated with the name of its test.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · send rate against SM count</td><td>How does the rate at which one GPU sends tokens to the others change when the kernel uses more SMs?</td><td>It grows in proportion to the SM count up to 4 SMs ({base_sm:.0f} GB/s per SM). From 8 SMs on it grows slowly: {r8['remote_gbs']:.0f} GB/s at 8 SMs, {r32['remote_gbs']:.0f} GB/s at 32 SMs.</td></tr>
<tr><td>2 · cost of the probes</td><td>Do the timing probes make the kernel slower?</td><td>By {min(costs):+.1f} % to {max(costs):+.1f} % of the kernel time.</td></tr>
<tr><td>3 · phases and the tail</td><td>How long is the data plane, how fast does it send, and do all warps finish together?</td><td>From 12 SMs on, the data plane of a GPU sends at a nearly constant {min(ar(s, TMAX) for s in SMS if s >= 12):.0f}–{max(ar(s, TMAX) for s in SMS if s >= 12):.0f} GB/s ({TMAX} tokens). Warps do not finish together: at 16 SMs the last warp ends {spread16:.0f} µs after the first, mostly because some SMs are slower than others. Each GPU then waits in the closing barrier for the slowest GPU.</td></tr>
<tr><td>4 · inside the per-token loop</td><td>Where does a warp spend its time for one token, and which part grows when SMs are added?</td><td>About {P4[2]['iter']:.0f} µs per token at 2–8 SMs; about half of it inside the copy instructions. With more SMs all three parts grow together.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>Dispatch.</b> In a mixture-of-experts model, every token (one row of 7,168 numbers in BF16, so 14,336 bytes) must go to the GPUs that hold the experts it was routed to. DeepEP's <i>dispatch</i> kernel does this. Here there are four GPUs. Each token chooses 8 of 256 experts; each GPU holds 64 experts. So a token goes to between 1 and 4 GPUs. One of them can be the GPU the token is already on ("own GPU" or "local"); the others are "other GPUs" ("remote"). With the routing used here a token goes to {K_MEAN:.2f} GPUs on average, and {100 * (1 - own_frac):.0f} % of the copies go to other GPUs.</p>
<p><b>Token row.</b> What is copied per destination is the token plus 128 bytes of metadata (its expert numbers, weights and its source position): <b>{BYTES_PER_TOKEN:,} bytes</b>.</p>
<p><b>SM, warp.</b> An H100 GPU has 132 SMs ("streaming multiprocessors"). The dispatch kernel runs on a chosen number of them (the <code>num_sms</code> argument; this report calls it "the SM count"). On each SM it runs 4 <b>notify warps</b>, which count how many tokens go to each expert, and 15 <b>dispatch warps</b>, which move the tokens. A warp is a group of 32 threads that run together. Each dispatch warp has one slot of shared memory (fast memory inside the SM) that holds one token.</p>
<p><b>Bulk copy and <code>wait_group</code>.</b> A dispatch warp sends a token with <code>cp.async.bulk</code>: an instruction that hands a copy from shared memory to a TMA unit in the SM and returns. The copy then runs in the background, over NVLink if the destination is another GPU. <code>cp.async.bulk.wait_group 0</code> waits until the warp's copies are complete. A separate experiment (E1, Tests 1 and 2) found that this wait returns when the bytes have <i>left the sending SM</i>, not when they have arrived at the other GPU. E1 (Tests 4 and 5) also found: one SM sends at most about {e1_sm_remote:.0f} GB/s to another GPU and {e1_sm_local:.0f} GB/s to its own GPU's memory, however many warps it runs; and when more copies are started than the SM can send, the <code>cp.async.bulk</code> instruction itself waits (it "blocks") until there is room.</p>
<p><b>Barrier.</b> A point where every GPU waits until all four GPUs have reached it. The dispatch kernel has two: an <b>opening barrier</b> at the start and a <b>closing barrier</b> at the end. Before the closing barrier, every SM waits until all its copies have left (Figure 1).</p>
<p><b>Data plane.</b> In this report: the time from the release of the opening barrier until the last dispatch warp on the GPU has finished. This is when the tokens move.</p>
{report.figure(kernel_svg, 'Figure 1. The parts of one dispatch kernel on one GPU. Green dots are clock readings (stamps) that the probes record. The data plane and the closing wait are defined from them.')}
<p><b>The per-token loop.</b> Each dispatch warp repeats the loop of Figure 2, once per token. The tokens are shared out in a fixed pattern before the kernel starts. Let S be the SM count. Dispatch warp w on SM s takes token number <code>w × S + s</code> first, and then every <code>15 × S</code>-th token after it. Example with S = 2: warp 0 on SM 1 takes tokens 1, 31, 61, … So every warp gets the same number of tokens, give or take one.</p>
{report.figure(loop_svg, 'Figure 2. One iteration of the per-token loop. Numbers in brackets are the stamps the probes record. Test 4 uses them to split the iteration into three parts: slot wait = [2] − [1], prepare = [5] − [2], issue = [6] − [5].')}
<p><b>The question of E0.</b> More SMs means more warps sending at the same time. If each SM has its own limit, the rate of the GPU should grow in proportion to the SM count. If there is a limit shared by the whole GPU (for example the NVLink connections of the GPU), adding SMs should stop helping at some point. Test 1 checks which of these two happens. Tests 3 and 4 then look inside the kernel to see where the time goes. This matters for the research because the stamps of Figures 1 and 2 are the signals later experiments use to find where a slow dispatch loses time; E0 shows what these signals look like in a normal, undisturbed dispatch.</p>

<h2>2. Setup shared by all four tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> Four H100 80 GB GPUs, host GPUs 4–7, connected by NVLink through NVSwitch. Each GPU runs one process; process (rank) 0 is GPU 4, rank 1 is GPU 5, and so on. The processes are pinned to CPU cores 52–103 (the CPU socket of GPUs 4–7).</li>
<li><b>Code under test.</b> DeepEP's dispatch kernel, unchanged except for the probes. <code>common/apply_trace_patch.py</code> inserts them: at each stamp in Figures 1 and 2 a thread reads the GPU's nanosecond clock (<code>%globaltimer</code>, which moves in steps of 32 ns) and writes it to a trace buffer. The probes run only when the trace buffer starts with a magic word, so the same compiled kernel runs with the probes on or off.</li>
<li><b>Dispatch arguments.</b> 7,168 BF16 values per token, 256 experts, 8 experts per token, uniform random routing (DeepEP's own test generator), expert alignment 128, <code>do_expand=True</code>, <code>do_cpu_sync=True</code>, NVLink only (<code>EP_DISABLE_GIN=1</code>). Every GPU sends the same number of tokens: 256, 1,024 or 4,096 ("tokens" in the tables means tokens per GPU).</li>
<li><b>What varies.</b> The SM count: 2, 4, 8, 12, 16, 24, 32. DeepEP's own formula would choose {AUTO} SMs for this setting; 20 was not in the sweep.</li>
<li><b>Results.</b> One file per run, <code>results/sms&lt;S&gt;_tok&lt;T&gt;.pt</code>, with each GPU's kernel times, token counts per destination and the three trace buffers. The runs took place on {DATES[0][:10]} between {DATES[0][11:16]} and {DATES[-1][11:16]}. This page is generated from those files by <code>e0_analyze.py</code>.</li>
<li><b>Driver version.</b> The run driver <code>common/run_dispatch.py</code> was extended after E0 (clock calibration between GPUs and a barrier before each traced dispatch). The E0 result files contain no clock-calibration data, and in the E0 traces a GPU waited up to milliseconds in the opening barrier, which means the GPUs were not started together. So these two steps were not part of the E0 runs. The steps below describe what the E0 runs did. The source pointers go to the current file.</li>
</ul>
{report.figure(proc_svg, 'Figure 3. What one run of the sweep does. Steps 3 and 4 give the kernel times of Tests 1 and 2. Step 5 gives the stamps of Tests 3 and 4.')}

<h2>3. Test 1 · How does the send rate change with the SM count?</h2>
{SRC['t1']}
<h3>Steps</h3>
<ol>
<li>For each SM count S in {{2, 4, 8, 12, 16, 24, 32}} and each token count in {{256, 1,024, 4,096}}, start one run (Figure 3).</li>
<li>In step 3 of the run, Kineto times 20 dispatches with the probes off on each GPU. Before each one, the L2 cache is flushed and the four GPUs meet in an all-reduce, so they start together. Kineto gives the mean kernel time over the 20 dispatches, per GPU.</li>
<li>Each process also counts how many of its tokens go to each GPU (a token that goes to two experts on the same GPU is counted once).</li>
<li>Compute the send rate per GPU (below), then the mean over the four GPUs.</li>
</ol>
<h3>What one number means</h3>
<p><b>Send rate (GB/s to other GPUs, per GPU)</b> = (number of tokens this GPU sends to the three other GPUs × {BYTES_PER_TOKEN:,} B) ÷ kernel time. "{r16['remote_gbs']:.0f} GB/s" at 16 SMs and 4,096 tokens means: each GPU sent about {r16['ranks'][0]['remote']:,} token rows ({r16['ranks'][0]['remote'] * BYTES_PER_TOKEN / 1e6:.0f} MB) to the other GPUs during a kernel that took {r16['t_us']:.0f} µs on average. The kernel time includes the barriers, so this is a rate for the whole kernel, not only for the data plane. <b>All destinations</b> also counts the copies to the GPU's own memory. <b>Per SM</b> = send rate ÷ S. The rate is computed from counts and time; nothing on NVLink was measured.</p>
<h3>Results</h3>
{report.table(['SMs', 'tokens', 'kernel µs', 'GB/s to other GPUs', 'range over the 4 GPUs', 'GB/s all destinations', 'GB/s to other GPUs per SM'], t1_rows, num_cols=range(0, 7))}
{report.figure(fig_t1, f'Figure 4. (a) Send rate of one GPU to the three other GPUs against the SM count, for three token counts. The dashed line is {base_sm:.0f} GB/s × SMs, drawn through the 2-SM point at {TMAX} tokens. (b) The same rates divided by the SM count. Dashed: the rate per SM stays at the 2-SM value. Dotted: the GPU total stays at the highest measured value ({top:.0f} GB/s) and is split over more SMs.')}
<h3>Reasoning</h3>
{report.figure(predict_svg, 'Figure 5. What each kind of limit predicts. Compare with Figure 4: panel (a) with the left drawing of each pair, panel (b) with the right drawing.')}
<ol>
<li><b>From 2 to 4 SMs the rate doubles</b> at every token count ({r2['remote_gbs']:.0f} → {r4['remote_gbs']:.0f} GB/s at {TMAX} tokens). The rate per SM stays at {r2['per_sm']:.1f} and {r4['per_sm']:.1f} GB/s. That is Prediction A: here each SM works at its own limit, and the SMs do not slow each other down.</li>
<li><b>At 8 SMs</b> the rate is {r8['remote_gbs']:.0f} GB/s, {100 * r8['remote_gbs'] / (8 * base_sm):.0f} % of what Prediction A gives ({8 * base_sm:.0f} GB/s). The bend starts here.</li>
<li><b>From 12 to 32 SMs</b> the rate grows only from {r12['remote_gbs']:.0f} to {r32['remote_gbs']:.0f} GB/s ({100 * (r32['remote_gbs'] / r12['remote_gbs'] - 1):.0f} % more for 2.7 times the SMs). The rate per SM falls from {r12['per_sm']:.1f} to {r32['per_sm']:.1f} GB/s and follows the dotted curve of Prediction B in Figure 4(b). So here something shared by the whole GPU sets the rate.</li>
<li><b>It is not a hard ceiling.</b> The rate still rises by {100 * (r32['remote_gbs'] / r16['remote_gbs'] - 1):.0f} % from 16 to 32 SMs. Is this rise real? The four GPUs agree to within a few GB/s in every row (column "range"), much less than the rise, so it is not noise between GPUs.</li>
<li><b>Fewer tokens give a lower rate at many SMs.</b> At 32 SMs, 256 tokens reach {R(32, 256)['remote_gbs']:.0f} GB/s, against {r32['remote_gbs']:.0f} GB/s with {TMAX} tokens. Test 1 alone cannot say why. A fixed time per kernel (for example the barriers) would do this, because it weighs more when there is less data. Test 3 checks this.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> With 2 and 4 SMs, each SM adds the same rate, about {base_sm:.0f} GB/s to other GPUs. From about 8 SMs on, adding SMs adds little: {r8['remote_gbs']:.0f} GB/s at 8 SMs, {r16['remote_gbs']:.0f} at 16, {r32['remote_gbs']:.0f} at 32 (4,096 tokens per GPU). So the rate is set by each SM when the SMs are few, and by something the whole GPU shares when they are many.</div>
<div class="warnbox"><b>Limits of Test 1.</b> (1) The test does not say <i>what</i> the shared limit is. It could be the NVLink connections of the sending GPU, the switch, the receiving GPUs (each GPU receives as much as it sends here), or their memory. No link counter was read. (2) The rate uses the whole kernel time, including the barriers. (3) The point DeepEP itself would choose, {AUTO} SMs, was not measured. (4) Four GPUs only; with eight GPUs each token has more destinations.</div>

<h2>4. Test 2 · Do the probes make the kernel slower?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>In each run, step 3 (Figure 3) times 20 dispatches with a trace buffer that has no magic word: every probe is skipped.</li>
<li>Step 4 times 20 dispatches in the same way with a trace buffer that has the magic word: every probe writes its stamp. The compiled kernel is the same.</li>
<li>Compute the cost per GPU and take the median over the four GPUs.</li>
</ol>
<h3>What one number means</h3>
<p><b>Probe cost</b> = (kernel time with probes on ÷ kernel time with probes off) − 1. "+0.8 %" means: with the probes on, the kernel took 0.8 % longer (median over the four GPUs; each kernel time is a mean of 20 dispatches).</p>
<h3>Results</h3>
{report.table(['SM count'] + [f'{t} tokens' for t in TOKS], t2_rows, num_cols=(1, 2, 3))}
<h3>Reasoning</h3>
<ol>
<li>All 21 values lie between {min(costs):+.1f} % and {max(costs):+.1f} %.</li>
<li>One value is negative. A probe cannot make the kernel faster, so differences of a few tenths of a percent are within the noise of the timing itself.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> The probes add at most about 1 % to the kernel time. The stamps of Tests 3 and 4 come from a kernel that runs practically as fast as the unprobed one.</div>
<div class="warnbox"><b>Limits of Test 2.</b> The test compares the two kernels under Kineto's conditions (L2 flushed, GPUs started together). The traced dispatches of Tests 3 and 4 ran under different conditions: no L2 flush and no barrier before the launch. Test 2 does not cover the effect of those differences; section 7 compares the two directly.</div>

<h2>5. Test 3 · How long is the data plane, and do all warps finish together?</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>In each run, step 5 (Figure 3) records three traced dispatches ("repeats") on all four GPUs: 12 traces per run.</li>
<li>In each trace, thread 0 of every SM stamps the opening-barrier release, the closing-barrier release and the kernel end. Every dispatch warp writes one record when it has finished all its tokens: the time after its final wait for its copies, and its token count.</li>
<li><b>Screen out stalled repeats.</b> For each repeat, take the issue time of each warp's <i>first</i> token (stamp [6] − stamp [5] in Figure 2), its median over the warps of a GPU, and then the median over the four GPUs. A repeat whose value is more than {STALL_FACTOR} times that of the quickest repeat of the same run is left out of Tests 3 and 4. The table "Screening" below shows every value; the reason for this step is in reasoning point 1.</li>
<li>For each remaining trace, compute the durations below. Only warps that had at least one token are used (at 256 tokens and 24 or 32 SMs some warps have none).</li>
<li>Report the median over the remaining traces (12, or 8 or 4 if repeats were left out).</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>First-token issue</b> (screening only): how long the copy instructions of a warp's first token took, from the token being in shared memory until its copies were started. "12 µs" means: the median warp needed 12 µs for this at the start of the data plane.</li>
<li><b>After opening</b> = kernel end (latest SM) − opening-barrier release (latest SM). The time from the opening barrier to the end of the kernel.</li>
<li><b>Data plane</b> = last warp done − opening-barrier release (latest SM). <b>Data plane of the slowest GPU</b>: in each repeat, the largest data plane of the four GPUs; then the median over the repeats.</li>
<li><b>Data-plane rate</b> = tokens sent to other GPUs × {BYTES_PER_TOKEN:,} B ÷ data plane.</li>
<li><b>Closing wait</b> = closing-barrier release (latest SM) − last warp done. It contains the barrier's own work and the time spent waiting for other GPUs.</li>
<li><b>First warp done</b> = first warp done − opening-barrier release. <b>Finish spread</b> = last warp done − first warp done.</li>
<li><b>Issue rate</b> (Figure 8a): the data plane of a trace is cut into 20 equal parts. For each part: bytes of all copies whose stamp [6] falls in it ÷ the part's length. This counts copies when they are started, not when they arrive.</li>
</ul>
<p>Example: "data plane {data16:.0f} µs" at 16 SMs and 4,096 tokens means: in the median trace, the last of the 240 dispatch warps finished {data16:.0f} µs after the opening barrier released.</p>
<p>The opening barrier itself is not reported. In the traced dispatches the GPUs were not started together (no barrier before the launch), so the time a GPU waited in the opening barrier mostly measures how much later the other GPUs launched: from {min(open_waits):.0f} µs to {max(open_waits) / 1e3:.1f} ms in these traces.</p>
<h3>Results</h3>
<p><b>Screening</b>: first-token issue (µs, median over warps, then over the four GPUs) in each repeat.</p>
{report.table(['SMs', 'tokens', 'repeat 1', 'repeat 2', 'repeat 3', 'left out'], stall_rows, num_cols=range(0, 5))}
<p><b>Phases</b> (median over the traces used):</p>
{report.table(['SMs', 'tokens', 'traces used', 'tokens per warp', 'after opening µs', 'data plane µs', 'data-plane GB/s to other GPUs', 'data plane of the slowest GPU µs', 'closing wait µs', 'closing wait, slowest GPU µs', 'difference of data plane + closing wait between GPUs µs', 'first warp done µs', 'finish spread µs'], t3_rows, num_cols=range(0, 13))}
{report.figure(fig_t3a, 'Figure 6. Send rate during the data plane only (bytes to other GPUs ÷ data plane), median of the traces used, against the SM count.')}
{report.figure(fig_t3b, f'Figure 7. When each dispatch warp finished, grouped by the SM (block) it ran on, for {TMAX} tokens; one trace ({G(0)}, first repeat). Each dot is one warp. (a) 2 SMs, 30 warps. (b) 16 SMs, 240 warps.')}
{report.figure(fig_t3c, f'Figure 8. Against time in the data plane (0 % = opening barrier released, 100 % = last warp done), mean of the traces used, {TMAX} tokens. (a) Rate at which copies were started, all destinations. (b) Share of warps that have not finished.')}
<p>The check of the closing wait at 16 SMs and {TMAX} tokens, per GPU (data plane / closing wait / their sum, µs):</p>
{report.table(['repeat'] + [G(r) for r in range(4)], cc16, num_cols=(1, 2, 3, 4))}
<h3>Reasoning</h3>
<ol>
<li><b>Some repeats start with a long stall (anomaly).</b> Normally the first token's copy instructions take {min(normal_vals):.0f}–{max(normal_vals):.0f} µs (more with more SMs, because all warps start at once). In {len(stall_reps)} of the 63 repeats they took {min(stall_vals):.0f}–{max(stall_vals):.0f} µs instead, on all four GPUs at the same time. The pattern is regular: it happened in repeat 2 of {n_big_rep2} of the {n_big} runs with 1,024 or 4,096 tokens, never with 256 tokens, and once in repeat 3. A stall of this size lengthens the data plane of the repeat by the same amount, so these repeats are left out. We do not know the cause. Because it hits the same repeat number in almost every run, it may come from the measurement procedure (what the driver did before that repeat) rather than from the kernel, but E0 cannot show this.</li>
<li><b>The data plane is most of the kernel after the opening barrier.</b> For example, at 16 SMs and 4,096 tokens: data plane {data16:.0f} µs of {rep_stat(x16, 'after_open'):.0f} µs.</li>
<li><b>From 12 SMs on, the data-plane rate is nearly flat.</b> With {TMAX} tokens it is {min(ar(s, TMAX) for s in SMS if s >= 12):.0f}–{max(ar(s, TMAX) for s in SMS if s >= 12):.0f} GB/s at 12 to 32 SMs (Figure 6). With 256 tokens it is {min(ar(s, 256) for s in SMS if s >= 12):.0f}–{max(ar(s, 256) for s in SMS if s >= 12):.0f} GB/s, about 10–16 % lower. With so few tokens every warp has only one or two, so the start of the data plane (all warps begin at once) and its end (the spread of finish times) take a larger share of it.</li>
<li><b>The closing wait is mostly waiting for the slowest GPU.</b> In each repeat, the data plane plus the closing wait is the same on all four GPUs to within about a microsecond (column "difference", and the table above). So the closing barrier releases all GPUs at the same moment after their opening barriers, and a GPU that finishes early waits longer. The time after the opening barrier (column "after opening") is therefore set by the GPU that finishes last. The slowest GPU waits only {cmin16:.1f} µs (median at 16 SMs); this is the barrier's own cost. At 16 SMs the slowest GPU was {G(slow_rank)} in every repeat. This check assumes that the four GPUs leave the opening barrier at about the same moment, which is what a barrier does.</li>
<li><b>Warps do not finish together.</b> At 16 SMs and {TMAX} tokens the first warp finishes {first16:.0f} µs into the data plane, the median warp at {mdone16:.0f} µs, the last at {data16:.0f} µs: a spread of {spread16:.0f} µs. Uneven token counts cannot explain this. Every warp has 17 or 18 tokens, so one token more is one iteration more. The median warp needed {mdone16:.0f} µs for 17.5 tokens, about {mdone16 / 17.5:.0f} µs per token; one extra token explains about {mdone16 / 17.5:.0f} µs of the {spread16:.0f} µs.</li>
<li><b>At 16 SMs the spread comes mostly from SMs that run at different speeds.</b> Figure 7(b): the SMs fall into groups that finish at clearly different times (the SM medians range over {between16:.0f} µs), while the warps of one SM finish within {within16:.0f} µs of each other (median over SMs). With 2 SMs, Figure 7(a), it is the opposite: the two SMs finish together (range {between2:.0f} µs) and the spread is inside each SM ({within2:.0f} µs).</li>
<li><b>Inside every SM, the same three warps finish first.</b> Dispatch warps 3, 7 and 11 (orange in Figure 7) are the three earliest warps of their SM in {sum(h for h, n in er_all)} of {sum(n for h, n in er_all)} cases (all SMs of all traces used, {TMAX} tokens). They finish {-eo[2]:.0f} µs earlier than the other 12 warps at 2 SMs ({100 * -eo[2] / data2:.0f} % of the data plane), {-eo[16]:.0f} µs earlier at 16 SMs. Their token counts differ from the others' by at most one token. What they have in common: counting the 4 notify warps first, they are warps 7, 11 and 15 of the block, the only dispatch warps whose number leaves remainder 3 when divided by 4. An SM has four sub-partitions, and warps are commonly placed on them by this remainder. Then sub-partition 3 holds 3 dispatch warps and the other three hold 4 each. <i>Hypothesis</i>: the SM gives each sub-partition an equal share of its copy capacity, so a warp in a sub-partition with 3 warps goes about 4/3 as fast. At 2 SMs the three warps need {100 * (data2 + eo[2]) / data2:.0f} % of the others' time, close to 3/4. E0 cannot confirm the placement or the sharing rule.</li>
<li><b>The GPU does not stop sending during the tail.</b> Figure 8: at 16 SMs, the issue rate is about {peak16:.0f} GB/s while all warps work, and {tail16:.0f} GB/s on average in the last 30 % of the data plane, when more and more warps have finished. At 2 SMs the rate stays flat to the end: the warps still running speed up as others finish.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> The data plane is most of the kernel. From 12 SMs on, a GPU's data plane sends at a nearly constant rate, {min(ar(s, TMAX) for s in SMS if s >= 12):.0f}–{max(ar(s, TMAX) for s in SMS if s >= 12):.0f} GB/s with {TMAX} tokens, and 10–16 % less with 256 tokens. The closing barrier releases all four GPUs together, so each GPU waits for the slowest one; the barrier itself costs about {cmin16:.0f} µs. Warps finish over a long spread ({spread16:.0f} µs at 16 SMs, out of a {data16:.0f} µs data plane). At 16 SMs this spread comes from groups of SMs that run at different speeds, not from uneven work; in addition, inside every SM the same three warps (dispatch warps 3, 7, 11) finish first. During the tail the GPU still sends, at a lower rate.</div>
<div class="warnbox"><b>Limits of Test 3.</b> (1) <b>Unexplained: why some SMs are slower.</b> The E0 traces record only the block number of each SM, not which physical SM it ran on, so the test cannot connect the speed groups with the hardware. (2) <b>Unexplained: the start stall</b> of reasoning point 1. Leaving those repeats out removes their effect but not the question; a run with more repeats and host-side timestamps is needed. (3) The check of the closing wait relies on the GPUs leaving the opening barrier together; the E0 traces have no clock calibration between GPUs to confirm it directly. (4) The issue rate counts copies when they are started. Copies leave the SM a little later, so the rate is shifted in time by a few copies. (5) Only three traced dispatches per run, fewer after screening; the {G(slow_rank)} result at 16 SMs is consistent across them but not tested further. (6) The explanation of the three early warps is a hypothesis; a run that changes the number of dispatch warps per SM (for example 12 or 16) would test it.</div>

<h2>6. Test 4 · Where does a warp spend its time for one token?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>Use the same traces as Test 3: three repeats on four GPUs per run, without the stalled repeats that Test 3's screening left out. For every token, the warp that handled it recorded stamps [1] to [6] of Figure 2.</li>
<li>For every token, compute the parts below.</li>
<li>Drop the slot wait of each warp's first token: there is no earlier token, so the wait has nothing to wait for (it is 0). At 256 tokens and 24 or 32 SMs every warp has at most one token, so there is no slot wait to report.</li>
<li>Pool the values of all tokens, all warps, the four GPUs and the repeats used, then take the median (p50) and the 99th percentile (p99) of the pool.</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>Slot wait</b> = [2] − [1]: how long the wait at the top of the loop took, i.e. how long the copies of the previous token still needed to leave the SM after the warp came back to the loop top.</li>
<li><b>Prepare</b> = [5] − [2]: from the end of the slot wait until the token is in shared memory. It includes reading the expert numbers and the atomic adds that take slot numbers.</li>
<li><b>Issue</b> = [6] − [5]: from the token being in shared memory until all its copies are started. In between, the warp only computes addresses and runs 1 to 4 <code>cp.async.bulk</code> instructions and one commit.</li>
<li><b>Iteration</b> = [6] − [1]. <b>Loop gap</b> = stamp [1] of the warp's next token − stamp [6] of this token: the time from the end of one iteration to the start of the next.</li>
<li><b>Atomic</b> = [4] − [3].</li>
</ul>
<p>Example: "slot wait p50 = {P4[16]['slot']:.2f} µs" at 16 SMs and {TMAX} tokens means: half of the {len(x16['parts']['slot']):,} slot waits in the pool took {P4[16]['slot']:.2f} µs or less.</p>
<h3>Results</h3>
{report.table(['SMs', 'tokens', 'iteration p50 µs', 'slot wait p50 µs', 'slot wait p99 µs', 'prepare p50 µs', 'issue p50 µs', 'issue p99 µs', 'loop gap p50 ns', 'atomic p50 / p99 ns'], t4_rows, num_cols=range(0, 10))}
{report.figure(fig_t4a, f'Figure 9. (a) Median of each part of an iteration at {TMAX} tokens, stacked, against the SM count; black dots: median of the whole iteration. (b) The three medians as shares of their sum (numbers in %).')}
{report.figure(fig_t4b, 'Figure 10. Slot wait against the SM count, for three token counts. (a) Median. (b) 99th percentile. Missing points: no warp had a second token.')}
<h3>Reasoning</h3>
<ol>
<li><b>At 2 to 8 SMs an iteration takes about {P4[2]['iter']:.0f} µs, whatever the SM count</b> ({P4[2]['iter']:.1f}, {P4[4]['iter']:.1f}, {P4[8]['iter']:.1f} µs at {TMAX} tokens). The parts are: slot wait {P4[2]['slot']:.1f} µs, prepare {P4[2]['prep']:.1f} µs, issue {P4[2]['issue']:.1f} µs (2 SMs).</li>
<li><b>Half of the iteration is spent issuing.</b> The issue part contains only address arithmetic, 1 to 4 copy instructions and a commit. Arithmetic takes nanoseconds, so almost all of the {P4[2]['issue']:.1f} µs must be spent inside the copy instructions: they block. This is an inference from what the code between [5] and [6] does; no probe sits between the copy instructions.</li>
<li><b>From 12 SMs on, all three parts grow together.</b> From 2 to 32 SMs: slot wait {P4[2]['slot']:.1f} → {P4[32]['slot']:.1f} µs, prepare {P4[2]['prep']:.1f} → {P4[32]['prep']:.1f} µs, issue {P4[2]['issue']:.1f} → {P4[32]['issue']:.1f} µs. Their shares change by at most a few percentage points (Figure 9b): slot wait {share[2]['slot']:.0f} % → {share[32]['slot']:.0f} %, prepare {share[2]['prep']:.0f} % → {share[32]['prep']:.0f} %, issue {share[2]['issue']:.0f} % → {share[32]['issue']:.0f} %. If the extra waiting had moved into one part (for example only the slot wait), that part's share would have grown. It did not.</li>
<li><b>The slot wait has a long tail at many SMs.</b> Its p99 grows from {P(r2['parts']['slot'], 99):.1f} µs at 2 SMs to {P(r32['parts']['slot'], 99):.1f} µs at 32 SMs, while its p50 grows from {P4[2]['slot']:.1f} to {P4[32]['slot']:.1f} µs (Figure 10).</li>
<li><b>The loop gap is {P(gaps_all, 50):.0f} ns</b> in every run (p99 {P(gaps_all, 99):.0f} ns). Nothing else happens between two iterations.</li>
<li><b>The atomic part is {P(atom_all, 50):.0f} ns</b> (p99 {P(atom_all, 99):.0f} ns) in every run, i.e. three ticks of the 32 ns clock. This number is not a reliable atomic latency. The clock reading [4] does not use the atomic's result, so the GPU may read the clock before the atomic's reply has come back. What is certain is only that the atomic adds fit inside the prepare part.</li>

</ol>
<div class="finding"><b>Conclusion of Test 4.</b> With few SMs a warp needs about {P4[2]['iter']:.0f} µs per token; about half of that is spent inside the copy instructions, about a quarter in the slot wait and a quarter in preparing the token. With more SMs every part grows, and the shares stay the same. The slot wait is therefore not the only place where the extra waiting shows; the copy instructions show it at least as much.</div>
<div class="warnbox"><b>Limits of Test 4.</b> (1) The test does not show <i>why</i> a single iteration takes {P4[2]['iter']:.0f} µs. No run measured one warp alone, so we do not know how much of the prepare and issue time is waiting for the other warps of the SM. (2) The atomic time is a lower bound at best (point 6). (3) The issue p99 still contains rare long stalls (up to {max(P(R(s, t)['parts']['issue'], 99) for s in SMS for t in TOKS):.0f} µs) in runs that passed the screening; they were not examined one by one. (4) The old per-lane "issue → wait return" time is not shown: by construction it equals the loop gap plus the slot wait of the warp's next token, so it repeats the slot wait.</div>

<h2>7. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets. Numbers from experiment E1 are named as such.</p>
<ol>
<li><b>The traced dispatches behave like the timed ones.</b> At 16 SMs and {TMAX} tokens, the time after the opening barrier in the traced dispatches is {rep_stat(x16, 'after_open'):.0f} µs (Test 3), the Kineto kernel time {r16['t_us']:.0f} µs (Test 1), and the probes cost {x16['cost']:+.1f} % (Test 2). The traced dispatches skip the launch-time difference by measuring from the opening barrier, and then take about as long as the timed ones.</li>
<li><b>Why 256 tokens give a lower kernel-level rate.</b> At 16 SMs the kernel-level rate is {R(16, 256)['remote_gbs']:.0f} GB/s with 256 tokens and {r16['remote_gbs']:.0f} GB/s with {TMAX} tokens (Test 1), {100 * (1 - R(16, 256)['remote_gbs'] / r16['remote_gbs']):.0f} % lower. Two things add up. (a) The data plane itself is slower: {ar(16, 256):.0f} vs {ar(16, TMAX):.0f} GB/s (Test 3), {100 * (1 - ar(16, 256) / ar(16, TMAX)):.0f} % lower. (b) The time outside the median GPU's data plane (Kineto kernel time from Test 1 minus the data plane from Test 3) is {min(fixed256):.0f}–{max(fixed256):.0f} µs at 8 to 32 SMs with 256 tokens, about a quarter of a {R(16, 256)['t_us']:.0f} µs kernel; with {TMAX} tokens the same difference is {r16['t_us'] - data16:.0f} µs of {r16['t_us']:.0f} µs. So the barriers and the kernel start and end matter more with few tokens, but they do not dominate.</li>
<li><b>Why the kernel-level rate still rises from 12 to 32 SMs.</b> In Test 1 the rate rises from {r12['remote_gbs']:.0f} to {r32['remote_gbs']:.0f} GB/s. In Test 3 the median GPU's data plane hardly changes ({rep_stat(r12, 'data'):.0f} µs at 12 SMs, {rep_stat(r32, 'data'):.0f} µs at 32 SMs), but the data plane of the GPU that finishes last shrinks from {slow_data(r12):.0f} to {slow_data(r32):.0f} µs. The kernel ends when the last GPU is done (Test 3, closing wait). So the extra SMs mainly help the slowest GPU to catch up; the typical GPU gains almost nothing.</li>
<li><b>The iteration time and the data plane agree.</b> The median warp should finish after (its token count × iteration time). At 16 SMs: 17.5 tokens × {P4[16]['iter']:.1f} µs (Test 4) = {17.5 * P4[16]['iter']:.0f} µs; the median warp finished at {mdone16:.0f} µs (Test 3). At 2 SMs: {TMAX / 30:.1f} × {P4[2]['iter']:.1f} µs = {TMAX / 30 * P4[2]['iter']:.0f} µs vs {mdone2:.0f} µs. The last warps finish later than this because of the spread between SMs (Test 3).</li>
<li><b>The per-SM rate and E1.</b> At 2 SMs one SM sends {r2['total_gbs'] / 2:.0f} GB/s to all destinations (Test 1: {r2['total_gbs']:.0f} GB/s ÷ 2). E1 (Test 5) measured that one SM doing nothing but bulk copies sends {e1_sm_remote:.0f} GB/s to another GPU and {e1_sm_local:.0f} GB/s to its own memory. With the mix of destinations here ({100 * (1 - own_frac):.0f} % remote) that gives about {mix:.0f} GB/s. The dispatch SM reaches {100 * r2['total_gbs'] / 2 / mix:.0f} % of it. The rest is plausible because the dispatch SM also loads every token from memory and runs the loop of Figure 2, but this was not tested. Together with the blocking copy instructions (Test 4) this supports: with few SMs, the limit is the SM's TMA unit.</li>
<li><b>The shared limit is not E1's one-to-one limit.</b> E1 (Test 5) measured that one GPU sending to one other GPU, with no other traffic, reaches {e1_gpu_one:.0f} GB/s. Here the highest data-plane rate is about {max(ar(s, TMAX) for s in SMS):.0f} GB/s (Test 3) while every GPU also receives as much as it sends. The all-to-all traffic of a dispatch therefore saturates below what one GPU can push into one other GPU. Which part of the path sets this lower limit is not known.</li>
<li><b>What happens past the bend.</b> Past 8 SMs the GPU's rate hardly grows (Test 1) while every SM gets slower: each warp's iteration grows from {P4[8]['iter']:.0f} to {P4[32]['iter']:.0f} µs (Test 4), and all its parts grow together. The tail of the data plane does not shrink either (Test 3: spread {rep_stat(R(8, TMAX), 'spread'):.0f} µs at 8 SMs, {rep_stat(r32, 'spread'):.0f} µs at 32 SMs).</li>
</ol>

<h2>8. What this means for DeepEP</h2>
{SRC['deepep']}
<ul>
<li><b>SM count.</b> On these four GPUs, more than about 8–12 SMs buys little send rate ({r12['remote_gbs']:.0f} GB/s at 12, {r32['remote_gbs']:.0f} GB/s at 32 SMs, Test 1) and makes each warp slower (Test 4). Those SMs could run other work. DeepEP's own formula chooses {AUTO} SMs here; that point lies between measured 16 and 24 SMs.</li>
<li><b>Fixed split of tokens over warps.</b> DeepEP gives each warp a fixed set of tokens before the kernel starts. A warp on a slow SM cannot hand tokens to a faster one, so the slowest SM decides when the data plane ends (Test 3). Giving out tokens on demand could shorten the tail; this was not tested.</li>
<li><b>Closing barrier.</b> Every GPU waits for the slowest one (Test 3). On a GPU, a long closing wait therefore means that another GPU was slower, not that this GPU had a problem.</li>
<li><b>For observing the dispatch.</b> The stamps of Figure 2 cost about 1 % (Test 2). In an undisturbed dispatch they show a fixed split of each iteration (about a quarter slot wait, a quarter prepare, a half issue; Test 4). A change in that split, rather than a longer slot wait alone, is what would point at a specific cause.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>"Throughput saturates when the NVLink path saturates, at about 285 GB/s per GPU."</b> Imprecise. A GPU's data plane does level off, at {min(ar(s, TMAX) for s in SMS if s >= 12):.0f}–{max(ar(s, TMAX) for s in SMS if s >= 12):.0f} GB/s from 12 SMs on (Test 3); the kernel-level rate keeps rising ({100 * (r32['remote_gbs'] / r16['remote_gbs'] - 1):.0f} % from 16 to 32 SMs) because the slowest GPU catches up (section 7). E0 measured nothing on NVLink, and one GPU into one other GPU reached {e1_gpu_one:.0f} GB/s in E1, more than E0's level, so "the NVLink path as E1 measured it" is not the limit here. Now: a limit shared by the GPU, cause unknown.</li>
<li><b>The dashed line "two-limit model from E1".</b> Wrong label: the line was fitted to E0's own 2-SM point and its own maximum. It is now drawn as two reference lines, each labelled with the point it goes through (Figure 4).</li>
<li><b>"33 GB/s per SM, 44 counting local destinations, consistent with E1's 50 GB/s per SM drain."</b> Imprecise: with E0's mix of destinations E1's numbers give about {mix:.0f} GB/s per SM, and E0 reaches {100 * r2['total_gbs'] / 2 / mix:.0f} % of it (section 7).</li>
<li><b>"E1 showed the per-lane queue admits about seven stores; the limit on how far a warp runs ahead is about seven stores per lane."</b> Removed. The revised E1 report found that the number of copies before the instruction blocks depends on the copy size, and E0 did not measure it.</li>
<li><b>"Past 8 SMs the queueing moves into the slot wait."</b> Wrong. All three parts of the iteration grow, and their shares stay about the same; the issue part grows the most in µs (Test 4, Figure 9).</li>
<li><b>"The slot wait is a usable congestion sensor."</b> Weakened: the slot wait does grow past the bend, but no more than the other two parts (Test 4).</li>
<li><b>The "lane issue → wait_group return" panel.</b> Removed: it is the loop gap ({P(gaps_all, 50):.0f} ns) plus the next slot wait, so it repeated the slot wait (Test 4, limits).</li>
<li><b>"Slot atomics: 96 ns p50, not a bottleneck."</b> Imprecise: the clock reading after the atomic does not wait for its result, so 96 ns may be only the time to send it. Only the bound "inside the prepare part" is certain (Test 4).</li>
<li><b>"Small token counts never reach the plateau: most warps handle one token and the barriers dominate; this is the decode regime."</b> Partly wrong. With 256 tokens the data plane is only 10–16 % slower than with 4,096 tokens, and the time outside the data plane is about a quarter of the kernel, not most of it. Warps handle one token at most only at 24 SMs or more (Test 3, section 7).</li>
<li><b>"Roughly half the data plane is a tail in which the fabric drains while most warps are idle."</b> Wrong. At 16 SMs the first warp finishes at {100 * first16 / data16:.0f} % of the data plane, but most warps are still working well after that, and the GPU still starts copies at about {100 * tail16 / peak16:.0f} % of its peak rate in the last 30 %. The tail comes from groups of SMs that run at different speeds (Test 3, Figures 7 and 8).</li>
<li><b>"The closing barrier then waits for the slowest rank."</b> Now checked: data plane + closing wait is equal on all four GPUs in each repeat; the slowest GPU waits about {cmin16:.0f} µs (Test 3).</li>
<li><b>Methodology.</b> The earlier version listed configuration values and described the steps of the current driver (clock calibration and a barrier before each traced dispatch), which the E0 runs did not have. It also said that durations were pooled over the four GPUs before taking percentiles; the code took percentiles per GPU and then the median over GPUs. Now: numbered steps per test, pooling as stated, and a warp's first token is left out of the slot wait.</li>
<li><b>"DeepEP's own choice (20 SMs) sits near the knee."</b> 20 SMs was not measured; now stated as such.</li>
<li><b>New: the start-of-dispatch stall</b> in {len(stall_reps)} of 63 traced repeats (Test 3), which the earlier version did not mention and which lengthened its data-plane numbers in those runs; these repeats are now left out. Also new: at 16 SMs {G(slow_rank)} was the slowest GPU in every repeat, and in every SM dispatch warps 3, 7 and 11 finish first (Test 3).</li>
</ol></div>
'''
meta = f"experiment E0 · {DATES[0][:10]} · 4 × H100 on host GPUs 4–7 · 21 runs · scripts: e0_sweep.py, common/run_dispatch.py, common/apply_trace_patch.py, e0_analyze.py"
html = report.page('E0 · What limits dispatch throughput as SMs are added',
                   'Sweeping the SM count and the token count of the unmodified DeepEP dispatch on four H100s: how the send rate grows, where the kernel time goes, and where a warp spends its time for each token.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'), len(RUNS), 'runs; stalls:', stall_reps)
