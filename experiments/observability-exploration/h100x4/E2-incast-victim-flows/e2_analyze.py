"""Build report.html for E2 from results/*.pt.

E2 is ten runs of DeepEP's dispatch (5 routing ratios x 2 kernel builds). The report reads them as four separate
tests. Each test has its own section (question, source code, steps, what one number means, results, reasoning,
conclusion, limits) and uses only its own numbers. Section 9 is the only place where the tests are combined.
"""
import glob, os, re, sys, statistics
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, trace_layout as TL
from viz import PALETTE, MUTED

B = 14464                       # bytes of one dispatched token (7,168 BF16 values + routing metadata, aligned)
HOT = 0                         # the generator always makes rank 0 the busy receiver
GPU0 = 4                        # CUDA_VISIBLE_DEVICES=4,5,6,7 -> rank r runs on host GPU 4 + r
G = lambda r: f'GPU {GPU0 + r}'
med = statistics.median


# =====================================================================================================
# Loading: one record per (variant, ratio); per rank and per traced repeat the quantities used below
# =====================================================================================================
def rep_stats(tr, T, S, NR):
    """Everything this report needs from one rank's trace of one traced dispatch (all on that GPU's own clock)."""
    rel = max(int(tr[TL.SM + s * 32 + 2]) for s in range(S))          # opening barrier released on the last SM
    close = max(int(tr[TL.SM + s * 32 + 10]) for s in range(S))       # closing barrier released on the last SM
    warp = tr[TL.WARP:TL.WARP + 4 * S * 15].view(-1, 4); wd = warp[:, 1][warp[:, 1] > 0]
    rec = tr[TL.TOK:TL.TOK + TL.TOK_STRIDE * T].view(T, TL.TOK_STRIDE); rec = rec[rec[:, TL.T_ISSUE] > 0]
    li = rec[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + 8]; ld = rec[:, TL.T_LANE_DONE:TL.T_LANE_DONE + 8]; ds = rec[:, TL.T_LANE_DST:TL.T_LANE_DST + 8]
    store = li > 0                                                      # lanes that issued a store for this token
    big = torch.iinfo(torch.int64).max
    lane_spread = int(((torch.where(store, ld, torch.zeros_like(ld)).max(1).values) - torch.where(store, ld, torch.full_like(ld, big)).min(1).values).max())
    done = ld.max(1).values                                             # wait return for this token (same on every lane)
    mask = torch.stack([(store & (ds == d)).any(1) for d in range(NR)], 1).numpy()
    return dict(rel=rel, close=close, wdmax=int(wd.max()), data=(int(wd.max()) - rel) / 1e3, close_wait=(close - int(wd.max())) / 1e3,
                wait=(done - rec[:, TL.T_ISSUE]).double().numpy() / 1e3, block=(rec[:, TL.T_ISSUE] - rec[:, TL.T_LOAD_DONE]).double().numpy() / 1e3,
                done_rel=(done - rel).double().numpy() / 1e3, mask=mask, nstore=store.sum(1).numpy(), lane_spread=lane_spread,
                lane0_store=int(store[:, 0].sum()), nwarps=int(wd.numel()))


RUNS = {}
for f in sorted(glob.glob(os.path.join(HERE, 'results', '*.pt'))):
    m = re.match(r'(\w+)_ratio([\d.]+)_sms(\d+)\.pt', os.path.basename(f))
    d = torch.load(f, weights_only=False); a = d['args']; T = a['num_tokens']; S = a['num_sms']; NR = d['ranks'][0]['num_ranks']
    ranks = {}
    for g in d['ranks']:
        ranks[g['rank']] = dict(t_us=g['t_untraced_s'] * 1e6, t_traced_us=g['t_traced_s'] * 1e6, dst=g['dst_counts'].tolist(), k=g['k_mean'], pairs=[int(((g['topk_idx'] // (a['num_experts'] // NR)) == q).sum()) for q in range(NR)],
                                auto_sms=g['auto_sms'], reps=[rep_stats(tr, T, S, NR) for tr in g['traces']], has_clocks='clocks' in g)
    RUNS[(m.group(1), float(m.group(2)))] = dict(args=a, time=d['time'], ranks=ranks, T=T, S=S, NR=NR)
RATIOS = sorted({k[1] for k in RUNS}); NR = RUNS[('base', 1.0)]['NR']; T = RUNS[('base', 1.0)]['T']; S = RUNS[('base', 1.0)]['S']
NORMAL = [r for r in range(NR) if r != HOT]
NREP = len(RUNS[('base', 1.0)]['ranks'][0]['reps'])
times = sorted(r['time'] for r in RUNS.values())
assert all(not r['ranks'][0]['has_clocks'] for r in RUNS.values())       # these runs carry no cross-GPU clock calibration
max_lane_spread = max(rp['lane_spread'] for r in RUNS.values() for g in r['ranks'].values() for rp in g['reps'])
lane0_stores = sum(rp['lane0_store'] for r in RUNS.values() for g in r['ranks'].values() for rp in g['reps'])
nwarps = RUNS[('base', 1.0)]['ranks'][0]['reps'][0]['nwarps']
overhead = [(g['t_traced_us'] / g['t_us'] - 1) * 100 for r in RUNS.values() for g in r['ranks'].values()]


def kernel_us(run):
    return max(g['t_us'] for g in run['ranks'].values())


def remote_tokens(run, r):
    dc = run['ranks'][r]['dst']; return sum(dc) - dc[r]


# =====================================================================================================
# Test 1: what sets the dispatch time when one GPU receives more?
# =====================================================================================================
t1 = []
for ratio in RATIOS:
    run = RUNS[('base', ratio)]; R = run['ranks']
    into_hot = sum(R[s]['dst'][HOT] for s in NORMAL) * B                       # bytes the three other GPUs send into GPU 4
    out_max = max(remote_tokens(run, s) for s in range(NR)) * B               # bytes the busiest sender sends to other GPUs
    kt = kernel_us(run)
    data_long = med([max(R[s]['reps'][i]['data'] for s in NORMAL) for i in range(NREP)])   # longest data phase among GPUs 5-7
    t1.append(dict(ratio=ratio, k=med(R[s]['k'] for s in range(NR)), to_hot=med(R[s]['dst'][HOT] for s in NORMAL),
                   to_other=med(R[s]['dst'][d] for s in NORMAL for d in NORMAL), into_hot=into_hot, out_max=out_max, kt=kt, data_long=data_long,
                   in_rate_k=into_hot / kt / 1e3, in_rate_d=into_hot / data_long / 1e3,
                   out_rate=statistics.mean(remote_tokens(run, s) * B / kt / 1e3 for s in NORMAL),
                   bal_out=[remote_tokens(run, s) * B / R[s]['t_us'] / 1e3 for s in range(NR)]))
T1 = {x['ratio']: x for x in t1}
unb = [x for x in t1 if x['ratio'] > 1]
t1_rows = [[f'{x["ratio"]:g}', f'{x["k"]:.2f}', f'{x["to_hot"]:,.0f}', f'{x["to_other"]:,.0f}', f'{x["kt"]:.0f}', f'{x["into_hot"] / 1e6:.0f}', f'{x["out_max"] / 1e6:.0f}',
            f'{x["in_rate_k"]:.0f}', f'{x["in_rate_d"]:.0f}', f'{x["out_rate"]:.0f}'] for x in t1]
# one rate for the reference line: bytes into GPU 4 / kernel time, fitted through 0 for ratio > 1
slope_in = sum(x['into_hot'] / 1e6 * x['kt'] for x in unb) / sum((x['into_hot'] / 1e6) ** 2 for x in unb)     # us per MB
slope_out = sum(x['out_max'] / 1e6 * x['kt'] for x in unb) / sum((x['out_max'] / 1e6) ** 2 for x in unb)
f, axs = viz.fig(9.4, 3.7, ncols=2, sharey=True)
for ax, key, slope, ttl, xl in [(axs[0], 'into_hot', slope_in, f'(a) Bytes into {G(HOT)}', f'MB sent into {G(HOT)} by the other 3 GPUs'),
                                (axs[1], 'out_max', slope_out, "(b) Busiest sender's output", 'MB the busiest sender sends to other GPUs')]:
    xs = [x[key] / 1e6 for x in t1]; ys = [x['kt'] for x in t1]
    ax.plot([0, 200], [0, 200 * slope], color=MUTED, lw=0.9, ls='--')
    ax.scatter(xs, ys, color=[PALETTE[0] if x['ratio'] > 1 else PALETTE[1] for x in t1], zorder=3, s=28)
    for x, xv, yv in zip(t1, xs, ys):
        left = (key == 'into_hot' and x['ratio'] == 1.0) or (key == 'out_max' and x['ratio'] == 1.5)
        ax.annotate(f'ratio {x["ratio"]:g}', (xv, yv), xytext=(-6 if left else 6, 4 if left else -3), textcoords='offset points', fontsize=8, ha='right' if left else 'left')
    ax.set_xlim(0, 215); ax.set_ylim(0, 720); ax.set_xlabel(xl); ax.set_title(ttl)
axs[0].set_ylabel('kernel time (µs)')
axs[0].annotate(f'dashed: one fixed rate,\n{1e3 / slope_in:.0f} GB/s', (25, 640), fontsize=8, color=MUTED)
fig_t1 = viz.to_svg(f)

f, ax = viz.fig(6.4, 3.4)
ax.plot(RATIOS, [T1[r]['in_rate_d'] for r in RATIOS], marker='o', color=PALETTE[7]); viz.end_label(ax, RATIOS[-1], T1[RATIOS[-1]]['in_rate_d'], f'into {G(HOT)}, data phase', PALETTE[7])
ax.plot(RATIOS, [T1[r]['in_rate_k'] for r in RATIOS], marker='o', color=PALETTE[3]); viz.end_label(ax, RATIOS[-1], T1[RATIOS[-1]]['in_rate_k'], f'into {G(HOT)}, kernel time', PALETTE[3])
ax.plot(RATIOS, [T1[r]['out_rate'] for r in RATIOS], marker='o', color=PALETTE[0]); viz.end_label(ax, RATIOS[-1], T1[RATIOS[-1]]['out_rate'], 'out of each of GPUs 5–7', PALETTE[0])
ax.set_xticks(RATIOS); ax.set_xlabel('routing ratio'); ax.set_ylabel('GB/s'); ax.set_ylim(0, 380); ax.set_title('Rates against the routing ratio')
fig_t1b = viz.to_svg(f)


# =====================================================================================================
# Test 2: does a sender's wait depend on where the store goes?
# =====================================================================================================
def cat_masks(mask, s, ratio):
    """Token groups for sender s. At ratio 4 every token has one destination; otherwise split by 'includes GPU 4'."""
    if ratio == 4.0:
        others = [d for d in range(NR) if d not in (HOT, s)]
        out = {'own': mask[:, s] & (mask.sum(1) == 1), 'normal': mask[:, others].any(1) & (mask.sum(1) == 1)}
        if s != HOT: out['busy'] = mask[:, HOT] & (mask.sum(1) == 1)
        return out
    return {'with': mask[:, HOT], 'without': ~mask[:, HOT]}


def t2_stats(variant, ratio, s, key='wait', q=50):
    reps = RUNS[(variant, ratio)]['ranks'][s]['reps']
    out = {}
    for c in cat_masks(reps[0]['mask'], s, ratio):
        pooled = np.concatenate([rp[key][cat_masks(rp['mask'], s, ratio)[c]] for rp in reps])
        per = [float(np.percentile(rp[key][cat_masks(rp['mask'], s, ratio)[c]], q)) for rp in reps]
        out[c] = dict(v=float(np.percentile(pooled, q)), n=len(pooled), lo=min(per), hi=max(per))
    return out


CAT_NAME = {'busy': f'to {G(HOT)} (busy)', 'normal': 'to the other two GPUs', 'own': 'to own memory'}
t2_rows = []
T2 = {s: t2_stats('base', 4.0, s) for s in range(NR)}
T2b = {s: t2_stats('base', 4.0, s, 'block') for s in range(NR)}
for s in range(NR):
    for c in ('busy', 'normal', 'own'):
        if c not in T2[s]: continue
        x = T2[s][c]; y = T2b[s][c]
        lab = CAT_NAME[c] if not (s == HOT and c == 'own') else f'to own memory (= {G(HOT)})'
        t2_rows.append([G(s), lab, f'{x["n"]:,}', f'{x["v"]:.2f}', f'{x["lo"]:.2f}–{x["hi"]:.2f}', f'{y["v"]:.2f}'])
busy_v = [T2[s]['busy']['v'] for s in NORMAL]; normal_v = [T2[s]['normal']['v'] for s in NORMAL]; own_v = [T2[s]['own']['v'] for s in NORMAL]
ref_normal = T2[HOT]['normal']['v']; ref_own = T2[HOT]['own']['v']
diff_bn = [T2[s]['busy']['v'] - T2[s]['normal']['v'] for s in NORMAL]
# split by "includes GPU 4" at ratios 1, 1.5, 2 (ratio 3: every token includes GPU 4)
T2s = {ratio: {s: t2_stats('base', ratio, s) for s in NORMAL} for ratio in (1.0, 1.5, 2.0)}
t2s_rows = []
for ratio in (1.0, 1.5, 2.0):
    for s in NORMAL:
        w, wo = T2s[ratio][s]['with'], T2s[ratio][s]['without']
        t2s_rows.append([f'{ratio:g}', G(s), f'{w["n"]:,}', f'{w["v"]:.2f}', f'{wo["n"]:,}', f'{wo["v"]:.2f}', f'{w["v"] - wo["v"]:+.2f}'])
split_diffs = {ratio: [T2s[ratio][s]['with']['v'] - T2s[ratio][s]['without']['v'] for s in NORMAL] for ratio in (1.0, 1.5, 2.0)}

f, axs = viz.fig(9.6, 3.7, ncols=2, gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]; w = 0.26
for k, (c, color) in enumerate([('busy', PALETTE[7]), ('normal', PALETTE[0]), ('own', PALETTE[2])]):
    xs, ys = [], []
    for i, s in enumerate(range(NR)):
        if c in T2[s]: xs.append(i + (k - 1) * w); ys.append(T2[s][c]['v'])
    ax.bar(xs, ys, width=w, color=color, label=CAT_NAME[c])
    for xv, yv in zip(xs, ys):
        ax.annotate(f'{yv:.1f}', (xv, yv), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
ax.set_xticks(range(NR)); ax.set_xticklabels([f'sender {G(s)}' for s in range(NR)], fontsize=9); ax.set_ylabel('median wait (µs)'); ax.set_ylim(0, 7.8)
ax.set_title('(a) Ratio 4: one destination per token'); ax.legend(fontsize=8, loc='upper left', ncol=1)
ax = axs[1]; w = 0.36
xl = [f'{r:g}' for r in (1.0, 1.5, 2.0)]
for k, (c, color, lab) in enumerate([('with', PALETTE[7], f'token goes to {G(HOT)}'), ('without', PALETTE[0], f'token does not go to {G(HOT)}')]):
    ys = [med(T2s[r][s][c]['v'] for s in NORMAL) for r in (1.0, 1.5, 2.0)]
    ax.bar(np.arange(3) + (k - 0.5) * w, ys, width=w, color=color, label=lab)
    for xv, yv in zip(np.arange(3) + (k - 0.5) * w, ys):
        ax.annotate(f'{yv:.1f}', (xv, yv), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
ax.set_xticks(range(3)); ax.set_xticklabels(xl); ax.set_xlabel('routing ratio'); ax.set_ylim(0, 7.8); ax.set_ylabel('median wait (µs)')
ax.set_title('(b) Senders GPU 5–7, tokens split'); ax.legend(fontsize=8, loc='upper left')
fig_t2 = viz.to_svg(f)


# =====================================================================================================
# Test 3: do the stores to the other GPUs finish earlier than the stores to the busy GPU?
# =====================================================================================================
def done_times(rp, s, d):
    return np.sort(rp['done_rel'][rp['mask'][:, d]])


t3_rows = []
for s in NORMAL:
    reps = RUNS[('base', 4.0)]['ranks'][s]['reps']
    row = [G(s)]
    for d in range(NR):
        t50 = med(float(np.median(done_times(rp, s, d))) for rp in reps); t100 = med(float(done_times(rp, s, d)[-1]) for rp in reps)
        row.append(f'{t50:.0f} / {t100:.0f}')
    row.append(f'{med(rp["data"] for rp in reps):.0f}')
    t3_rows.append(row)
# last store per destination, median over repeats, for the text
last = {(s, d): med(float(done_times(rp, s, d)[-1]) for rp in RUNS[('base', 4.0)]['ranks'][s]['reps']) for s in NORMAL for d in range(NR)}
last_gap = max(abs(last[(s, d)] - last[(s, HOT)]) for s in NORMAL for d in range(NR) if d != HOT)
data4 = {s: med(rp['data'] for rp in RUNS[('base', 4.0)]['ranks'][s]['reps']) for s in range(NR)}
f, axs = viz.fig(9.4, 3.7, ncols=2, sharey=True)
SEND = 1
for ax, ratio in zip(axs, (1.0, 4.0)):
    rp = RUNS[('base', ratio)]['ranks'][SEND]['reps'][0]
    for d, color in [(HOT, PALETTE[7]), (2, PALETTE[0]), (3, PALETTE[6]), (SEND, PALETTE[2])]:
        ys = done_times(rp, SEND, d)
        lab = f'to {G(d)}' + (' (busy)' if d == HOT and ratio > 1 else '') + (' (own)' if d == SEND else '')
        ax.plot(ys, np.arange(1, len(ys) + 1) / len(ys) * 100, color=color, lw=1.6, label=lab)
    ax.set_xlabel(f'µs after the opening barrier on {G(SEND)}'); ax.set_ylim(0, 105); ax.set_xlim(0, None)
    ax.set_title(f'({"a" if ratio == 1 else "b"}) ratio {ratio:g}' + (' (no busy GPU)' if ratio == 1 else ''))
    ax.legend(fontsize=8, loc='lower right')
axs[0].set_ylabel('% of stores to that GPU done')
fig_t3 = viz.to_svg(f)

cw = {(ratio, r): med(rp['close_wait'] for rp in RUNS[('base', ratio)]['ranks'][r]['reps']) for ratio in RATIOS for r in range(NR)}
dp = {(ratio, r): med(rp['data'] for rp in RUNS[('base', ratio)]['ranks'][r]['reps']) for ratio in RATIOS for r in range(NR)}
f, axs = viz.fig(9.4, 3.5, ncols=2)
for r in range(NR):
    color = PALETTE[7] if r == HOT else PALETTE[[0, 0, 6, 2][r]]
    for ax, D in ((axs[0], dp), (axs[1], cw)):
        ys = [D[(ratio, r)] for ratio in RATIOS]
        ax.plot(RATIOS, ys, marker='o', color=color, lw=1.6); viz.end_label(ax, RATIOS[-1], ys[-1], G(r), color)
axs[0].set_title('(a) Data phase on each GPU'); axs[0].set_ylabel('µs'); axs[0].set_ylim(0, None)
axs[1].set_title('(b) Closing-barrier wait'); axs[1].set_ylabel('µs'); axs[1].set_ylim(0, None)
for ax in axs: ax.set_xticks(RATIOS); ax.set_xlabel('routing ratio')
fig_t3b = viz.to_svg(f)


# =====================================================================================================
# Test 4: the wait_group.read build
# =====================================================================================================
t4_rows = []
for ratio in RATIOS:
    kb, kw = kernel_us(RUNS[('base', ratio)]), kernel_us(RUNS[('waitread', ratio)])
    sb = max(g['t_us'] for g in RUNS[('base', ratio)]['ranks'].values()) - min(g['t_us'] for g in RUNS[('base', ratio)]['ranks'].values())
    t4_rows.append([f'{ratio:g}', f'{kb:.1f}', f'{kw:.1f}', f'{(kw / kb - 1) * 100:+.2f} %', f'{sb:.1f}'])
kdiff = [(kernel_us(RUNS[('waitread', r)]) / kernel_us(RUNS[('base', r)]) - 1) * 100 for r in RATIOS]
W4 = {v: {s: t2_stats(v, 4.0, s) for s in NORMAL} for v in ('base', 'waitread')}
t4w_rows = []
for s in NORMAL:
    t4w_rows.append([G(s)] + [f'{W4[v][s][c]["v"]:.2f}' for c in ('busy', 'normal', 'own') for v in ('base', 'waitread')])
w4_diff = [W4['waitread'][s][c]['v'] - W4['base'][s][c]['v'] for s in NORMAL for c in ('busy', 'normal', 'own')]
# slow repeats: the longest data phase of a repeat vs the fastest repeat of the same run
slow = {}
for (v, ratio), run in RUNS.items():
    longest = [max(run['ranks'][r]['reps'][i]['data'] for r in range(NR)) for i in range(NREP)]
    p99 = [max(float(np.percentile(run['ranks'][s]['reps'][i]['wait'], 99)) for s in NORMAL) for i in range(NREP)]
    slow[(v, ratio)] = dict(longest=longest, p99=p99, slow=[x > 1.10 * min(longest) for x in longest])
n_slow = {v: sum(sum(slow[(v, r)]['slow']) for r in RATIOS) for v in ('base', 'waitread')}
slow_idx = [i for i in range(NREP) if sum(slow[(v, r)]['slow'][i] for v in ('base', 'waitread') for r in RATIOS) > 0]
slow_by_rep = {i: sum(slow[(v, r)]['slow'][i] for v in ('base', 'waitread') for r in RATIOS) for i in range(NREP)}
p99_fast = [p for k in slow for p, sl in zip(slow[k]['p99'], slow[k]['slow']) if not sl]
p99_slow = [p for k in slow for p, sl in zip(slow[k]['p99'], slow[k]['slow']) if sl]
extra = [x - min(slow[k]['longest']) for k in slow for x, sl in zip(slow[k]['longest'], slow[k]['slow']) if sl]
f, axs = viz.fig(9.4, 3.5, ncols=2)
for k_, (v, color, mk) in enumerate([('base', PALETTE[0], 'o'), ('waitread', PALETTE[1], 's')]):
    for j, ratio in enumerate(RATIOS):
        xs = [j + (k_ - 0.5) * 0.3] * NREP
        lab = ('baseline build' if v == 'base' else 'wait_group.read build') if j == 0 else None
        axs[0].scatter(xs, slow[(v, ratio)]['longest'], color=color, marker=mk, s=22, label=lab, zorder=3)
        axs[1].scatter(xs, slow[(v, ratio)]['p99'], color=color, marker=mk, s=22, label=lab, zorder=3)
for ax in axs: ax.set_xticks(range(len(RATIOS))); ax.set_xticklabels([f'{r:g}' for r in RATIOS]); ax.set_xlabel('routing ratio'); ax.set_ylim(0, None)
axs[0].set_title('(a) Longest data phase'); axs[0].set_ylabel('µs'); axs[0].legend(fontsize=8, loc='lower left')
axs[1].set_title('(b) p99 wait'); axs[1].set_ylabel('µs'); axs[1].legend(fontsize=8, loc='upper left')
fig_t4 = viz.to_svg(f)


# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
bg_svg = f'''<svg viewBox="0 0 880 360" role="img" aria-label="One sending GPU: 16 SMs, each with 15 dispatch warps; every warp handles one token at a time and stores it to each destination GPU through the SM's TMA unit and NVLink. GPU 4 receives more than the others. Question: does a store to GPU 6 also wait when the path into GPU 4 is full?">
<defs><marker id="bga" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-acc"/></marker><marker id="bgb" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-bad"/></marker></defs>
<rect x="15" y="15" width="410" height="270" rx="10" class="ln-mut"/><text x="30" y="38" class="head">sending GPU, e.g. {G(1)}</text>
<rect x="30" y="52" width="240" height="190" rx="8" class="box"/><text x="42" y="72" class="head">one SM (of 16)</text>
<rect x="42" y="84" width="96" height="30" rx="5" class="box-acc"/><text x="90" y="104" text-anchor="middle" class="small">warp 1: token a</text>
<rect x="42" y="120" width="96" height="30" rx="5" class="box-acc"/><text x="90" y="140" text-anchor="middle" class="small">warp 2: token b</text>
<text x="90" y="166" text-anchor="middle" class="small">…</text>
<rect x="42" y="176" width="96" height="30" rx="5" class="box-acc"/><text x="90" y="196" text-anchor="middle" class="small">warp 15: token o</text>
<text x="42" y="230" class="small">each warp: one token at a time</text>
<rect x="160" y="100" width="100" height="90" rx="6" class="box-type"/><text x="210" y="124" text-anchor="middle">TMA unit</text><text x="210" y="142" text-anchor="middle" class="small">does the stores</text><text x="210" y="156" text-anchor="middle" class="small">of all 15 warps</text><text x="210" y="174" text-anchor="middle" class="small">one queue?</text>
<path d="M138 99 L158 120 M138 135 L158 140 M138 191 L158 165" class="ln-mut"/>
<rect x="300" y="225" width="115" height="46" rx="6" class="box"/><text x="357" y="244" text-anchor="middle">own memory</text><text x="357" y="260" text-anchor="middle" class="small">{G(1)}</text>
<path d="M240 190 C270 225 285 240 298 245" class="ln-acc" marker-end="url(#bga)"/>
<rect x="300" y="110" width="110" height="70" rx="6" class="box-warn"/><text x="355" y="135" text-anchor="middle">NVLink links</text><text x="355" y="151" text-anchor="middle" class="small">+ switch</text><text x="355" y="168" text-anchor="middle" class="small">all destinations</text>
<path d="M260 145 L298 145" class="ln-acc" marker-end="url(#bga)"/>
<rect x="560" y="30" width="300" height="70" rx="8" class="box-bad"/><text x="575" y="54" class="head">{G(HOT)} · busy receiver</text><text x="575" y="74" class="small">gets "ratio" times more tokens</text><text x="575" y="90" class="small">than each other GPU</text>
<rect x="560" y="125" width="300" height="50" rx="8" class="box-acc"/><text x="575" y="148" class="head">{G(2)} · normal receiver</text><text x="575" y="164" class="small">normal share of tokens</text>
<rect x="560" y="200" width="300" height="50" rx="8" class="box-acc"/><text x="575" y="223" class="head">{G(3)} · normal receiver</text><text x="575" y="239" class="small">normal share of tokens</text>
<path d="M410 135 C480 110 510 70 558 65" class="ln-bad" marker-end="url(#bgb)"/>
<path d="M410 150 L558 150" class="ln-acc" marker-end="url(#bga)"/>
<path d="M410 165 C480 190 510 220 558 225" class="ln-acc" marker-end="url(#bga)"/>
<text x="30" y="310" class="small">If the path into {G(HOT)} is full, stores to {G(HOT)} must wait. The question: do stores to {G(2)}, {G(3)} and to own memory wait too?</text>
<text x="30" y="328" class="small">They would, if they sit in the same queue as the stores to {G(HOT)}: in the SM's TMA unit, in the NVLink links, or in the switch.</text>
<text x="30" y="346" class="small">The same picture holds for senders {G(2)} and {G(3)}. {G(HOT)} also sends; its own share of tokens goes into its own memory.</text>
</svg>'''

proc_svg = f'''<svg viewBox="0 0 880 200" role="img" aria-label="Procedure of one run: patch and compile the kernel, start four processes, warm up with 3 dispatches, time 20 dispatches with probes off and 20 with probes on under Kineto, record 3 traced dispatches, save; repeated for 5 ratios and 2 kernel builds">
<defs><marker id="pr" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<rect x="15" y="20" width="140" height="66" rx="8" class="box-type"/><text x="85" y="42" text-anchor="middle" class="head">1 · build</text><text x="85" y="60" text-anchor="middle" class="small">patch dispatch.cuh</text><text x="85" y="74" text-anchor="middle" class="small">(baseline or .read)</text>
<rect x="175" y="20" width="140" height="66" rx="8" class="box"/><text x="245" y="42" text-anchor="middle" class="head">2 · 4 processes</text><text x="245" y="60" text-anchor="middle" class="small">one per GPU 4–7</text><text x="245" y="74" text-anchor="middle" class="small">tokens + routing</text>
<rect x="335" y="20" width="110" height="66" rx="8" class="box"/><text x="390" y="42" text-anchor="middle" class="head">3 · warm-up</text><text x="390" y="60" text-anchor="middle" class="small">3 dispatches</text>
<rect x="465" y="20" width="190" height="66" rx="8" class="box-acc"/><text x="560" y="42" text-anchor="middle" class="head">4 · kernel time</text><text x="560" y="60" text-anchor="middle" class="small">20 dispatches, probes off</text><text x="560" y="74" text-anchor="middle" class="small">20 dispatches, probes on</text>
<rect x="675" y="20" width="190" height="66" rx="8" class="box-acc"/><text x="770" y="42" text-anchor="middle" class="head">5 · 3 traced dispatches</text><text x="770" y="60" text-anchor="middle" class="small">probes on; copy every</text><text x="770" y="74" text-anchor="middle" class="small">GPU's trace to the host</text>
<path d="M155 53 L173 53 M315 53 L333 53 M445 53 L463 53 M655 53 L673 53" class="ln-mut" marker-end="url(#pr)"/>
<rect x="15" y="110" width="850" height="74" rx="8" class="box"/>
<text x="30" y="132" class="head">One run = steps 2–5 for one routing ratio and one build. Ten runs in all:</text>
<text x="30" y="152" class="small">baseline build: ratio 1, 1.5, 2, 3, 4  →  then  wait_group.read build: ratio 1, 1.5, 2, 3, 4.   Every run saves one file results/&lt;build&gt;_ratio&lt;r&gt;_sms16.pt.</text>
<text x="30" y="172" class="small">There is no cross-GPU clock calibration in these runs. Every duration in this report is a difference of two stamps taken on the same GPU.</text>
</svg>'''

stamps_svg = f'''<svg viewBox="0 0 880 250" role="img" aria-label="One warp's loop for two consecutive tokens with the trace stamps: loop top wait, load done, stores issued, and the wait return at the next loop top which is the completion stamp of the previous token's stores">
<defs><marker id="sa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">One dispatch warp, token k and then token k+1 (time goes to the right)</text>
<line x1="20" y1="90" x2="860" y2="90" class="ln-mut"/>
<rect x="30" y="66" width="120" height="48" rx="6" class="box-warn"/><text x="90" y="86" text-anchor="middle" class="small">wait for the</text><text x="90" y="100" text-anchor="middle" class="small">previous stores</text>
<rect x="160" y="66" width="140" height="48" rx="6" class="box"/><text x="230" y="86" text-anchor="middle" class="small">load token k into</text><text x="230" y="100" text-anchor="middle" class="small">shared memory</text>
<rect x="310" y="66" width="150" height="48" rx="6" class="box-acc"/><text x="385" y="86" text-anchor="middle" class="small">store token k to each</text><text x="385" y="100" text-anchor="middle" class="small">destination GPU</text>
<rect x="470" y="66" width="170" height="48" rx="6" class="box-warn"/><text x="555" y="86" text-anchor="middle" class="small">loop top: wait until the</text><text x="555" y="100" text-anchor="middle" class="small">stores of token k are done</text>
<rect x="650" y="66" width="200" height="48" rx="6" class="box"/><text x="750" y="86" text-anchor="middle" class="small">load token k+1, store it, …</text>
<circle cx="300" cy="128" r="5" class="fill-ok"/><text x="300" y="148" text-anchor="middle" class="mono">load done</text>
<circle cx="460" cy="128" r="5" class="fill-ok"/><text x="460" y="148" text-anchor="middle" class="mono">issued</text>
<circle cx="640" cy="128" r="5" class="fill-ok"/><text x="640" y="148" text-anchor="middle" class="mono">done</text>
<path d="M300 170 L460 170" class="ln"/><path d="M300 164 L300 176 M460 164 L460 176" class="ln"/><text x="380" y="188" text-anchor="middle">store-instruction time</text>
<path d="M460 170 L640 170" class="ln-acc"/><path d="M640 164 L640 176" class="ln"/><text x="550" y="188" text-anchor="middle">wait time</text>
<text x="20" y="216" class="small">"load done", "issued" and "done" are %globaltimer stamps (ns, 32 ns steps) written into the trace for token k.</text>
<text x="20" y="232" class="small">One lane starts the store to each destination GPU, but the wait at the loop top returns for the whole warp: all lanes record the same "done".</text>
</svg>'''

predict_svg = f'''<svg viewBox="0 0 880 250" role="img" aria-label="Two predictions for the wait time of a sender at ratio 4: with a separate queue per destination, stores to the busy GPU wait long and the others short; with one shared queue, all three groups wait about the same, and longer than on a sender that sends little to the busy GPU">
<text x="20" y="22" class="head">Prediction 1: a separate queue for each destination</text>
<text x="460" y="22" class="head">Prediction 2: one queue shared by all destinations</text>
<g transform="translate(40,40)">
<path d="M0 0 L0 150 L380 150" class="ln"/><text x="-6" y="8" class="small" text-anchor="end">wait</text>
<rect x="30" y="20" width="60" height="130" class="box-bad"/><rect x="110" y="110" width="60" height="40" class="box-acc"/><rect x="190" y="115" width="60" height="35" class="box-ok"/>
<rect x="290" y="112" width="60" height="38" class="box"/>
<text x="60" y="168" text-anchor="middle" class="small">to busy</text><text x="140" y="168" text-anchor="middle" class="small">to normal</text><text x="220" y="168" text-anchor="middle" class="small">to own</text><text x="320" y="168" text-anchor="middle" class="small">sender {G(HOT)},</text><text x="320" y="182" text-anchor="middle" class="small">to normal</text>
<text x="40" y="12" class="small">busy group waits long; normal ≈ reference</text>
</g>
<g transform="translate(480,40)">
<path d="M0 0 L0 150 L380 150" class="ln"/><text x="-6" y="8" class="small" text-anchor="end">wait</text>
<rect x="30" y="40" width="60" height="110" class="box-bad"/><rect x="110" y="40" width="60" height="110" class="box-acc"/><rect x="190" y="45" width="60" height="105" class="box-ok"/>
<rect x="290" y="112" width="60" height="38" class="box"/>
<text x="60" y="168" text-anchor="middle" class="small">to busy</text><text x="140" y="168" text-anchor="middle" class="small">to normal</text><text x="220" y="168" text-anchor="middle" class="small">to own</text><text x="320" y="168" text-anchor="middle" class="small">sender {G(HOT)},</text><text x="320" y="182" text-anchor="middle" class="small">to normal</text>
<text x="40" y="22" class="small">all three groups ≈ equal, all far above reference</text>
</g>
<text x="20" y="242" class="small">"reference": stores from sender {G(HOT)} to the same normal GPUs. {G(HOT)} sends its busy share into its own memory, so few of its stores go over the busy path.</text>
</svg>'''


# ---------- source-code pointers (line numbers resolved when the report is built) ----------
E2D = 'experiments/observability-exploration/h100x4/E2-incast-victim-flows/'
CM = 'experiments/observability-exploration/h100x4/common/'
DE = 'deep_ep/include/deep_ep/'
S2 = lambda f, pat: report.src(E2D + f, pat)
SC = lambda f, pat: report.src(CM + f, pat)

# =====================================================================================================
# Test 5: clean incast sweep, constant total (results_fixedk/, run_dispatch.py --route fixedk)
# =====================================================================================================
FK = {}
for f in sorted(glob.glob(os.path.join(HERE, 'results_fixedk', '*.pt'))):
    m = re.match(r'k(\d)_ratio([\d.]+)_sms(\d+)\.pt', os.path.basename(f))
    d = torch.load(f, weights_only=False); a = d['args']; T5 = a['num_tokens']; S5 = a['num_sms']
    reps5 = {g['rank']: [rep_stats(tr, T5, S5, NR) for tr in g['traces']] for g in d['ranks']}
    dc5 = {g['rank']: g['dst_counts'].tolist() for g in d['ranks']}
    k5 = int(m.group(1)); R5 = float(m.group(2))
    rec = dict(k=k5, R=R5, time=d['time'], nrep=len(d['ranks'][0]['traces']), route=a.get('route'),
               kt=max(g['t_untraced_s'] for g in d['ranks']) * 1e6,
               to_hot=med(dc5[s][HOT] for s in NORMAL), to_other=med(dc5[s][q] for s in NORMAL for q in NORMAL if q != s),
               total=med(sum(dc5[s]) for s in range(NR)),
               into=sum(dc5[s][HOT] for s in NORMAL) * B,
               data={s: med([r['data'] for r in reps5[s]]) for s in range(NR)})
    rec['data_long'] = max(rec['data'][s] for s in NORMAL)
    rec['intake'] = rec['into'] / rec['data_long'] / 1e3
    if k5 == 1:   # every token has one destination: split the waits by destination
        w = {}
        for s in NORMAL:
            others = [q for q in NORMAL if q != s]
            for name, sel in [('busy', lambda mk: mk[:, HOT]), ('normal', lambda mk: mk[:, others].any(1)), ('own', lambda mk: mk[:, s])]:
                v = np.concatenate([r['wait'][sel(r['mask']) & (r['mask'].sum(1) == 1)] for r in reps5[s]])
                w.setdefault(name, []).append(float(np.median(v)))
        rec['wait'] = {c: (min(v), max(v), float(np.mean(v))) for c, v in w.items()}
    FK[(k5, R5)] = rec
FK1 = [FK[x] for x in sorted(FK) if x[0] == 1]; FK2 = [FK[x] for x in sorted(FK) if x[0] == 2]
t5_rows = [[str(x['k']), f'{x["R"]:g}', f'{x["to_hot"]:,.0f}', f'{x["to_other"]:,.0f}', f'{x["total"]:,.0f}', f'{x["into"] / 1e6:.1f}', f'{x["kt"]:.0f}',
            f'{x["data_long"]:.0f}', f'{x["data"][HOT]:.0f}', f'{x["intake"]:.0f}'] for x in FK1 + FK2]
t5w_rows = [[f'{x["R"]:g}'] + [f'{x["wait"][c][0]:.1f}–{x["wait"][c][1]:.1f}' for c in ('busy', 'normal', 'own')] for x in FK1]
f, axs = viz.fig(9.4, 3.5, ncols=2)
ax = axs[0]
for rows, color, lab in [(FK1, PALETTE[0], '1 GPU per token (4,096 copies)'), (FK2, PALETTE[1], '2 GPUs per token (8,192 copies)')]:
    ax.plot([x['R'] for x in rows], [x['kt'] for x in rows], marker='o', color=color, label=lab)
    ax.plot([rows[0]['R'], 4.0], [rows[0]['kt']] * 2, color=color, ls='--', lw=0.9)
ax.annotate('dashed: prediction if the senders\' output set the time\n(the output is the same at every R)', (1.0, 600), fontsize=7.5, color=MUTED, va='top')
ax.set_xticks(RATIOS); ax.set_xlabel('ratio R'); ax.set_ylabel('kernel time (µs)'); ax.set_ylim(0, 620); ax.set_title('(a) Kernel time, total traffic constant')
viz.legend_below(ax, ncol=1)
ax = axs[1]
for rows, color in [(FK1, PALETTE[0]), (FK2, PALETTE[1])]:
    ax.plot([x['R'] for x in rows], [x['intake'] for x in rows], marker='o', color=color)
ax.set_xticks(RATIOS); ax.set_xlabel('ratio R'); ax.set_ylabel(f'GB/s into {G(HOT)}'); ax.set_ylim(0, 380); ax.set_title(f'(b) Rate into {G(HOT)} during the data phase')
fig_t5 = viz.to_svg(f)
f, ax = viz.fig(6.4, 3.3)
for c, color, lab in [('busy', PALETTE[7], f'to {G(HOT)} (busy)'), ('normal', PALETTE[0], 'to the other two GPUs'), ('own', PALETTE[2], 'to own memory')]:
    ax.plot([x['R'] for x in FK1], [x['wait'][c][2] for x in FK1], marker='o', color=color, label=lab)
ax.set_xticks([x['R'] for x in FK1]); ax.set_xlabel('ratio R'); ax.set_ylabel('median wait per store (µs)'); ax.set_ylim(0, None)
ax.set_title('Wait per store by destination (senders GPU 5–7)'); ax.legend(fontsize=8, loc='upper left')
fig_t5w = viz.to_svg(f)

SRC = {
 'setup': report.source_box([
    ('the sweep: two builds × five ratios, 16 SMs, 4,096 tokens, 3 traced repeats', S2('e2_sweep.py', "ratios = [1.0, 1.5, 2.0, 3.0, 4.0]") + ', ' + S2('e2_sweep.py', "variants = [('base', [])")),
    ('one run: start four processes', SC('run_dispatch.py', 'mp.spawn(worker')),
    ('routing from DeepEP\'s unbalanced generator', SC('run_dispatch.py', 'scores = get_unbalanced_scores(')),
    ('tokens each sender sends to each GPU (dst_counts)', SC('run_dispatch.py', 'dst_counts = uniq_per_token.sum(dim=0)')),
    ('kernel time with Kineto (probes off, then on)', SC('run_dispatch.py', "t_off = bench_kineto(")),
    ('the traced dispatches', SC('run_dispatch.py', 'for r in range(args.repeats):') + ', saved at ' + SC('run_dispatch.py', 'traces.append(trace_on.detach().cpu().clone())')),
    ('the trace patch (probes) and the trace layout', SC('apply_trace_patch.py', 'def main():') + ', ' + SC('trace_layout.py', 'T_LANE_ISSUE, T_LANE_DONE, T_LANE_DST')),
    ('read every trace into the per-repeat numbers used below', S2('e2_analyze.py', 'def rep_stats(')),
 ]),
 't5': report.source_box([
    ('routing with a constant total (every token to exactly k GPUs; GPU 4 gets R times each other GPU)', SC('run_dispatch.py', 'def fixedk_routing(')),
    ('where the run script uses it', SC('run_dispatch.py', "if args.route == 'fixedk':")),
    ('the sweep: k = 1 at R = 1…4, k = 2 at R = 1…3', report.src('experiments/observability-exploration/h100x4/E2-incast-victim-flows/e2_sweep_fixedk.py', 'CASES = [')),
    ('tables and figures of this test', report.src('experiments/observability-exploration/h100x4/E2-incast-victim-flows/e2_analyze.py', '# Test 5: clean incast sweep')),
 ]),
 'gen': report.source_box([
    ('special rank is rank 0: the other ranks are drawn from 1…3', report.src('deep_ep/utils/gate.py', 'rank_perm = (torch.randperm(num_normal_ranks')),
    ('limit on destination GPUs per token', report.src('deep_ep/utils/gate.py', 'upper_bound_per_token = int(num_normal_ranks / ratio) + 1')),
    ('token order is shuffled', report.src('deep_ep/utils/gate.py', 'shuffle_indices = torch.randperm(num_tokens')),
    ('one token = 14,464 bytes', report.src(DE + 'layout/ep/token.cuh', 'get_num_bytes() const')),
 ]),
 'stamps': report.source_box([
    ('DeepEP\'s loop: wait at the loop top, then load, then store', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_wait();') + ', ' + report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr')),
    ('one lane per destination GPU (duplicates removed)', report.src(DE + 'impls/ep/dispatch.cuh', 'if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)')),
    ('stamp "done" (written into the previous token\'s record)', SC('apply_trace_patch.py', 'TOKREC(prev_token_idx)[16 + lane_idx] = t_done;   // per-lane')),
    ('stamp "load done"', SC('apply_trace_patch.py', 'TOKREC(token_idx)[5] = trace::now();')),
    ('stamp "issued" and the destination of each lane', SC('apply_trace_patch.py', 'TOKREC(token_idx)[8 + lane_idx] = dst_ptr != nullptr ? t_issue : 0;') + ', ' + SC('apply_trace_patch.py', 'TOKREC(token_idx)[24 + lane_idx] = stored_dst_rank_idx;')),
    ('"done" of each warp\'s last token, after the loop', SC('apply_trace_patch.py', "TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;")),
 ]),
 't1': report.source_box([
    ('loop over ratios (baseline build)', S2('e2_sweep.py', 'for ratio in ratios:')),
    ('tokens per destination, per sender', SC('run_dispatch.py', 'dst_counts = uniq_per_token.sum(dim=0)')),
    ('kernel time (Kineto, probes off)', SC('run_dispatch.py', "t_off = bench_kineto(")),
    ('stamps for the data phase: opening barrier released, last warp done', SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + SC('apply_trace_patch.py', "TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;")),
    ('table, Figures 5 and 6', S2('e2_analyze.py', '# Test 1: what sets the dispatch time')),
 ]),
 't2': report.source_box([
    ('stamps (see section 3)', SC('apply_trace_patch.py', 'TOKREC(token_idx)[6] = t_issue;') + ', ' + SC('apply_trace_patch.py', 'TOKREC(prev_token_idx)[16 + lane_idx] = t_done;   // per-lane')),
    ('wait time and token destinations per repeat', S2('e2_analyze.py', "wait=(done - rec[:, TL.T_ISSUE])")),
    ('groups of tokens', S2('e2_analyze.py', 'def cat_masks(')),
    ('medians, tables and Figure 8', S2('e2_analyze.py', '# Test 2: does a sender')),
 ]),
 't3': report.source_box([
    ('stamps: opening barrier released, closing barrier released', SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 10] = trace::now();')),
    ('DeepEP\'s closing barrier', report.src(DE + 'impls/ep/dispatch.cuh', 'comm::kDispatchTag1, true, true, false')),
    ('"done" time of each token after the opening barrier', S2('e2_analyze.py', "done_rel=(done - rel)")),
    ('table and Figures 9 and 10', S2('e2_analyze.py', '# Test 3: do the stores')),
 ]),
 't4': report.source_box([
    ('the build flag and the swapped wait', S2('e2_sweep.py', "('waitread', ['--wait-read'])") + ', ' + SC('apply_trace_patch.py', 'ptx::tma_store_wait_read();')),
    ('the two wait instructions', report.src(DE + 'common/ptx.cuh', 'void tma_store_wait()') + ', ' + report.src(DE + 'common/ptx.cuh', 'void tma_store_wait_read()')),
    ('the loop over builds', S2('e2_sweep.py', 'for vname, vflags in variants:')),
    ('tables and Figure 11 (slow repeats)', S2('e2_analyze.py', '# Test 4: the wait_group.read build')),
 ]),
 'deepep': report.source_box([
    ('token loop: one token per warp, warps of all SMs interleaved', report.src(DE + 'impls/ep/dispatch.cuh', 'const auto token_stride = kNumDispatchWarps * kNumSMs;')),
    ('the per-warp wait at the loop top', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_wait();')),
    ('one bulk store per destination GPU', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr')),
    ('closing barrier', report.src(DE + 'impls/ep/dispatch.cuh', 'comm::kDispatchTag1, true, true, false')),
    ('number of dispatch warps per SM', report.src('csrc/kernels/ep/dispatch.hpp', 'num_dispatch_warps = std::min<int>(')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
x1, x15, x4 = T1[1.0], T1[1.5], T1[4.0]
in_d_unb = [x['in_rate_d'] for x in unb]; in_k_unb = [x['in_rate_k'] for x in unb]
upk = {r: min(8, NR, int((NR - 1) / r) + 1) for r in RATIOS}

# ---------- Figure: what the ratio knob changes (per sender, baseline build) ----------
def _gen_rows():
    rows = []
    for R in RATIOS:
        g0 = RUNS[('base', R)]['ranks']
        rows.append(dict(R=R, pairs_hot=np.mean([g0[q]['pairs'][HOT] for q in g0]), tok_hot=np.mean([g0[q]['dst'][HOT] for q in g0]),
                         tok_total=np.mean([sum(g0[q]['dst']) for q in g0]), k=np.mean([g0[q]['k'] for q in g0])))
    return rows
GEN = _gen_rows()
f, axs = viz.fig(9.4, 3.4, ncols=2)
ax = axs[0]
ax.plot([x['R'] for x in GEN], [x['pairs_hot'] for x in GEN], marker='o', color=PALETTE[1], label='expert choices on GPU 4 (of 8 per token)')
ax.plot([x['R'] for x in GEN], [x['tok_hot'] for x in GEN], marker='o', color=PALETTE[0], label='token copies sent to GPU 4')
ax.set_xticks(RATIOS); ax.set_xlabel('ratio R'); ax.set_ylabel('count per sender'); ax.set_ylim(0, None)
ax.set_title('(a) Expert choices rise; token copies do not'); viz.legend_below(ax, ncol=1)
ax = axs[1]
ax.plot([x['R'] for x in GEN], [x['tok_total'] for x in GEN], marker='o', color=PALETTE[2], label='token copies, all destinations')
for x in GEN:
    ax.annotate(f"{x['k']:.2f} GPUs per token", (x['R'], x['tok_total']), xytext=((7, 5) if x['R'] != 2.0 else (0, -16)), textcoords='offset points', ha=('left' if x['R'] != 2.0 else 'center'), va='bottom' if x['R'] != 2.0 else 'top', fontsize=7.5)
ax.set_xticks(RATIOS); ax.set_xlabel('ratio R'); ax.set_ylabel('token copies per sender'); ax.set_ylim(0, max(x['tok_total'] for x in GEN) * 1.18); ax.set_xlim(0.8, 5.0)
ax.set_title('(b) Total copies fall as R grows')
fig_gen = viz.to_svg(f)

r1_last = all(cw[(ratio, 1)] == min(cw[(ratio, r)] for r in range(NR)) for ratio in RATIOS)
bal_out = x1['bal_out']; bal_data = {r: dp[(1.0, r)] for r in range(NR)}
bal_out_d = {r: remote_tokens(RUNS[('base', 1.0)], r) * B / bal_data[r] / 1e3 for r in range(NR)}
ratio_sms = RUNS[('base', 1.0)]['ranks'][0]['auto_sms']
d4_busy_ratio = [b / ref_normal for b in busy_v + normal_v]
split_small = min(T2s[1.5][s]['without']['n'] for s in NORMAL), max(T2s[1.5][s]['without']['n'] for s in NORMAL)

body = f'''
<div class="callout"><b>How to read this report.</b> E2 ran DeepEP's dispatch ten times with DeepEP's test generator (five routing ratios, each with two builds of the kernel), and nine more times with a routing that keeps the total traffic constant. From these runs the report answers <b>five separate questions</b>, one per section. Each section has the same parts: source code, steps, what one number means, results, reasoning, conclusion and limits. A section uses only its own numbers. Section 9 is the only place where results of different tests are put together, and there every number is repeated with the name of its test.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · what sets the time</td><td>When {G(HOT)} receives more tokens than the others, what decides how long the dispatch takes?</td><td>The bytes going into {G(HOT)}. For ratios 1.5–4 they flow in at a nearly fixed {min(in_d_unb):.0f}–{max(in_d_unb):.0f} GB/s, and the kernel time follows them.</td></tr>
<tr><td>2 · wait per destination</td><td>On a sender, does a store to a normal GPU complete faster than a store to the busy {G(HOT)}?</td><td>No. All stores of a sender wait about the same time ({min(busy_v + normal_v):.1f}–{max(busy_v + normal_v):.1f} µs at ratio 4), {min(d4_busy_ratio):.1f}–{max(d4_busy_ratio):.1f}× as long as a store from {G(HOT)} to the same GPUs.</td></tr>
<tr><td>3 · who finishes first</td><td>Do the stores to the normal GPUs finish earlier in the kernel than the stores to {G(HOT)}?</td><td>No. On every sender the stores to all destinations finish together. Only {G(HOT)} itself finishes its sending early and then waits at the end.</td></tr>
<tr><td>4 · earlier buffer reuse</td><td>Does <code>wait_group.read</code> (reuse the buffer as soon as it has been read) change anything?</td><td>No. Kernel time changes by {min(kdiff):+.1f} % to {max(kdiff):+.1f} %.</td></tr>
<tr><td>5 · constant total</td><td>With the total traffic fixed and only the share to {G(HOT)} changing, does the answer hold?</td><td>Yes. Kernel time rises with the share ({FK1[0]['kt']:.0f} → {FK1[-1]['kt']:.0f} µs at one GPU per token), the rate into {G(HOT)} climbs to about {max(x['intake'] for x in FK1 + FK2):.0f} GB/s, and stores to the busy and the other GPUs wait equally long at every R.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>Dispatch.</b> In a mixture-of-experts model every token is sent to the GPUs that hold its chosen experts. DeepEP's <code>dispatch</code> kernel does this. Here each of four GPUs ({', '.join(G(r) for r in range(NR))}) has {T:,} tokens. Each token picks 8 of 256 experts. Each GPU holds 64 experts. So a token goes to between 1 and 4 GPUs, and possibly to its own GPU. One token is {B:,} bytes.</p>
<p><b>Rank.</b> DeepEP numbers the GPUs of a run from 0. Here rank 0 is {G(0)}, rank 1 is {G(1)}, rank 2 is {G(2)} and rank 3 is {G(3)}. This report uses the GPU names.</p>
<p><b>Warp, SM and store.</b> The kernel runs on {S} SMs of each GPU. Each SM runs {nwarps // S} "dispatch warps" (a warp is 32 threads). A warp handles one token at a time. It loads the token into the SM's shared memory. Then, for each destination GPU, one thread of the warp starts a <b>bulk store</b> (<code>cp.async.bulk</code>): the SM's TMA unit copies the token from shared memory into the destination GPU's memory, over NVLink when the destination is another GPU. The warp then goes back to the top of its loop and <b>waits</b> (<code>cp.async.bulk.wait_group 0</code>) until the TMA unit reports that the stores are done. Only then can it put the next token into the same shared memory.</p>
<p><b>Busy receiver and normal receivers.</b> DeepEP has a test generator that makes routing unbalanced on purpose. With "ratio" R, every sender sends R times as many tokens to {G(HOT)} as to each of the other GPUs. We call {G(HOT)} the <b>busy receiver</b> and {G(1)}, {G(2)}, {G(3)} the <b>normal receivers</b>. Many senders writing into one receiver at the same time is called <b>incast</b>.</p>
<p><b>The question of E2.</b> When the path into {G(HOT)} is full, stores to {G(HOT)} must wait. Do stores to the normal GPUs wait as well? They would if they share a queue with the stores to {G(HOT)}: in the SM's TMA unit, in the NVLink links, or in the switch. Figure 1 shows the places. Stores that are slowed only because they share a queue with traffic to someone else are sometimes called <b>victim flows</b>. This matters for observing DeepEP: if all stores of a sender wait the same time, the sender's timing alone cannot tell which receiver is the problem.</p>
{report.figure(bg_svg, f'Figure 1. What one sending GPU does. Each of its {S} SMs runs {nwarps // S} warps. Every warp stores one token at a time, to each of the token\'s destinations. All stores of an SM go through its TMA unit; all stores to other GPUs share the GPU\'s NVLink links.')}

<h2>2. Setup shared by Tests 1–4</h2>
{SRC['setup']}
<h3>2.1 Steps of one run</h3>
{report.figure(proc_svg, 'Figure 3. The steps of one run, and the ten runs of the experiment.')}
<ol>
<li><b>Build.</b> <code>common/apply_trace_patch.py</code> takes DeepEP's unmodified dispatch kernel and inserts probes. A probe reads the GPU's nanosecond clock (<code>%globaltimer</code>, 32 ns steps) and writes it into a trace buffer. The baseline build changes nothing else. The second build also swaps one instruction (Test 4).</li>
<li><b>Start four processes</b>, one per GPU 4–7. Each makes {T:,} random tokens (7,168 BF16 values each) and routing from DeepEP's generator with the run's ratio ("precise" mode, seed 0).</li>
<li><b>Warm up</b> with 3 dispatches.</li>
<li><b>Measure the kernel time</b> with the Kineto profiler, as DeepEP's own tests do: 20 dispatches with the probes off (before each one the L2 cache is flushed and the four GPUs synchronise), then 20 with the probes on. "Kernel time" in this report is the probes-off average. The probes add {min(overhead):+.1f} % to {max(overhead):+.1f} %.</li>
<li><b>Record 3 traced dispatches.</b> Each GPU copies its trace to the host after each one.</li>
<li><b>Repeat</b> steps 2–5 for ratios 1, 1.5, 2, 3, 4 with the baseline build, then for the same ratios with the second build.</li>
</ol>
<ul>
<li><b>Hardware.</b> 4 × H100 on host GPUs 4–7, NVLink through NVSwitch. {S} SMs per GPU (DeepEP would choose {ratio_sms}). Processes pinned to CPU cores 52–103.</li>
<li><b>Clocks.</b> These runs have no cross-GPU clock calibration (it was added to the tools later). So every duration below is the difference of two stamps from the <i>same</i> GPU.</li>
<li><b>Date.</b> All runs were made on {times[0][:10]} between {times[0][11:16]} and {times[-1][11:16]}. Raw data: <code>results/*.pt</code>; log: <code>logs/sweep.log</code>.</li>
</ul>
<h3>2.2 What the routing generator does</h3>
{SRC['gen']}
<p>The generator always makes rank 0 ({G(HOT)}) the busy receiver. Each sender, including {G(HOT)} itself, sends R times as many tokens to {G(HOT)} as to each other GPU. It also limits the number of destination GPUs per token to ⌊3/R⌋ + 1. The token order is shuffled, so tokens to {G(HOT)} and to the other GPUs are mixed evenly over the run.</p>
{report.table(['ratio R', 'max destinations per token', 'mean destinations per token', f'tokens each sender sends to {G(HOT)}', 'tokens to each other GPU'],
              [[f'{x["ratio"]:g}', str(upk[x['ratio']]), f'{x["k"]:.2f}', f'{x["to_hot"]:,.0f}', f'{x["to_other"]:,.0f}'] for x in t1], num_cols=(1, 2, 3, 4))}
<div class="card"><b>Why do the tokens sent to {G(HOT)} go <i>down</i> at R = 2 and R = 4, although R grows?</b>
<p>Two different things are counted, and they behave differently.</p>
<ol>
<li><b>Expert choices.</b> Each token picks 8 experts out of 256. Each GPU holds 64 of them. The number of expert choices that fall on {G(HOT)} rises steadily with R: {', '.join(f"{x['pairs_hot']:,.0f}" for x in GEN)} per sender (Figure 2a, orange).</li>
<li><b>Token copies.</b> DeepEP sends a token to a GPU only <i>once</i>, however many of that GPU's experts the token chose. The receiving GPU then hands the one copy to all its chosen experts. So the bytes on NVLink follow the number of <i>destination GPUs</i> per token, not the number of experts. This is the "tokens sent to {G(HOT)}" column above (Figure 2a, blue).</li>
</ol>
<p>The generator reaches the ratio R in two steps (source box above):</p>
<ol>
<li>It caps the number of destination GPUs per token at ⌊3/R⌋ + 1: 4 GPUs at R = 1, 3 at R = 1.5, 2 at R = 2 and 3, 1 at R = 4. So the total number of token copies per sender falls: {', '.join(f"{x['tok_total']:,.0f}" for x in GEN)} (Figure 2b).</li>
<li>It splits those copies so that {G(HOT)} gets R parts and each other GPU 1 part: {G(HOT)} receives R/(R+3) of the total.</li>
</ol>
<p>Copies to {G(HOT)} = total × R/(R+3). The total falls while the share rises, so the product goes up and down. Example: from R = 3 to R = 4 the share rises from 3/6 to 4/7, but the total halves (8,192 → 4,096, because every token now goes to exactly one GPU). Copies to {G(HOT)} fall from 4,096 to 2,341.</p>
<p><b>What this means for E2.</b> The ratio R is not a clean "incast strength" knob. Raising R changes four things at once: the share of copies going to {G(HOT)}, the absolute number of copies into {G(HOT)} (not monotonic), the total traffic, and the number of stores per token. Results in this report are therefore compared using the measured bytes into {G(HOT)}, not R (Test 1). Results across R must not be read as "more incast → …". Test 5 repeats the question with the destinations per token fixed, so that only the share going to {G(HOT)} changes.</p></div>
{report.figure(fig_gen, f'Figure 2. What the ratio R changes, per sender (mean of the four senders, baseline build). (a) Orange: expert choices that fall on {G(HOT)}. Blue: token copies sent to {G(HOT)}; one copy per destination GPU. (b) Token copies to all destinations, with the mean number of destination GPUs per token.')}

<h2>3. The per-token stamps</h2>
{SRC['stamps']}
{report.figure(stamps_svg, 'Figure 4. The stamps recorded for each token, and the two durations computed from them.')}
<p>For every token the trace holds the stamps of Figure 4, and the destination GPU of each lane that issued a store. Two durations come from them:</p>
<ul>
<li><b>Wait time</b> = done − issued. From the moment the stores were started until the warp's wait at the loop top returned. The wait returns when the TMA unit has sent the bytes out. It does not wait for the bytes to arrive at the other GPU.</li>
<li><b>Store-instruction time</b> = issued − load done. The time inside the store instruction itself. It is long when the TMA unit has no room for a new store, because then the instruction blocks.</li>
</ul>
<p><b>An important detail.</b> The trace has one "done" stamp per lane, so it looks as if each destination had its own completion time. It does not. In all {len(RUNS) * NR * NREP} traces (10 runs × 4 GPUs × 3 repeats), the "done" stamps of all lanes of a token are identical (largest difference: {max_lane_spread} ns). The wait at the loop top returns for the whole warp at once. So when a token goes to several GPUs, the trace cannot say which of its stores finished first. Tests 2 and 3 are built around this: they compare <i>tokens</i> with different destinations, not lanes of the same token.</p>

<h2>4. Test 1 · When {G(HOT)} receives more, what sets the dispatch time?</h2>
{SRC['t1']}
<h3>Steps</h3>
<ol>
<li>Use the five baseline runs (ratio 1, 1.5, 2, 3, 4).</li>
<li>From the routing, count the bytes that {G(1)}, {G(2)} and {G(3)} send into {G(HOT)}, and the bytes the busiest sender sends to other GPUs.</li>
<li>Take the kernel time from Kineto (largest of the four GPUs).</li>
<li>From the traces, take the <b>data phase</b> of each GPU: from the release of the opening barrier (on its last SM) until its last warp's final wait returned. Take the longest data phase of {G(1)}, {G(2)}, {G(3)} in each repeat, then the median of the 3 repeats.</li>
<li>Compute the rates below and compare them across ratios.</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>Intake of {G(HOT)} (kernel time)</b> = bytes sent into {G(HOT)} by the other three GPUs ÷ kernel time. A lower estimate: the kernel time also contains the setup and the barriers.</li>
<li><b>Intake of {G(HOT)} (data phase)</b> = the same bytes ÷ longest data phase of {G(1)}–{G(3)}. All GPUs start the data phase at about the same moment, because they leave the same barrier. The stamps say when the bytes left the senders, not when they arrived, so this is the rate at which the senders pushed bytes toward {G(HOT)}.</li>
<li><b>Output of a sender</b> = bytes a sender sends to other GPUs ÷ kernel time, averaged over {G(1)}–{G(3)}.</li>
</ul>
<p>Example: "{x4['in_rate_d']:.0f} GB/s" at ratio 4 means: {x4['into_hot'] / 1e6:.0f} MB went from {G(1)}–{G(3)} into {G(HOT)} within the longest data phase of {x4['data_long']:.0f} µs.</p>
<h3>Results</h3>
{report.table(['ratio', 'destinations per token', f'tokens per sender to {G(HOT)}', 'to each other GPU', 'kernel time (µs)', f'MB into {G(HOT)}', 'MB out of busiest sender', f'intake of {G(HOT)}, kernel time (GB/s)', 'intake, data phase (GB/s)', 'output of a sender (GB/s)'], t1_rows, num_cols=range(1, 10))}
<p>Two explanations of the kernel time make different predictions. If the path <b>into {G(HOT)}</b> is the limit, the kernel time grows in proportion to the bytes going into {G(HOT)}: the points of Figure 5(a) lie on one straight line through zero. If the <b>senders</b> are the limit, the points of Figure 5(b) lie on such a line instead.</p>
{report.figure(fig_t1, f'Figure 5. Kernel time of the five baseline runs, against (a) the bytes sent into {G(HOT)} by the other three GPUs and (b) the bytes the busiest sender sends to other GPUs. One point = one run. Blue: ratio above 1; orange: ratio 1 (balanced). Dashed: a straight line through zero fitted to the blue points.')}
{report.figure(fig_t1b, f'Figure 6. The rates of the table against the ratio. The two upper lines are the intake of {G(HOT)} with the two definitions above. The lower line is how fast each of {G(1)}–{G(3)} sends to other GPUs.')}
<h3>Reasoning</h3>
<ol>
<li>In Figure 5(a) the four unbalanced runs lie close to one line through zero. Their intake of {G(HOT)} is {min(in_k_unb):.0f}–{max(in_k_unb):.0f} GB/s by kernel time and {min(in_d_unb):.0f}–{max(in_d_unb):.0f} GB/s by data phase. The bytes into {G(HOT)} change from {min(x["into_hot"] for x in unb) / 1e6:.0f} to {max(x["into_hot"] for x in unb) / 1e6:.0f} MB, so a nearly fixed rate is not a coincidence of one setting.</li>
<li>In Figure 5(b) the same runs do not lie on a line through zero. At ratio 4 the busiest sender sends only {x4["out_max"] / 1e6:.0f} MB but the kernel still takes {x4["kt"]:.0f} µs. The senders are not the limit.</li>
<li>The senders could send faster. In the balanced run each of {G(1)}–{G(3)} sends {x1["out_rate"]:.0f} GB/s (by kernel time). At ratio 4 they send only {x4["out_rate"]:.0f} GB/s ({x4["out_rate"] / x1["out_rate"] * 100:.0f} % of that).</li>
<li>So the flow into {G(HOT)} sets the time. The senders spend the run waiting for it.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> With an unbalanced ratio, the dispatch time is set by the bytes going into {G(HOT)}. They flow in at a nearly fixed {min(in_d_unb):.0f}–{max(in_d_unb):.0f} GB/s (measured from the data phase). The other GPUs send only {x4["out_rate"] / x1["out_rate"] * 100:.0f} % of their balanced rate at ratio 4.</div>
<div class="warnbox"><b>Limits of Test 1.</b>
<ul>
<li>The test shows that the flow into {G(HOT)} is the limit. It does not show that it runs at the largest possible intake of a GPU. That maximum was not measured here. For comparison, in experiment E1 (Test 5, a separate copy benchmark on the same node) one GPU pushed about 352 GB/s into one other GPU. The intake here is somewhat lower. So either three senders into one receiver use the path less well than one sender, or another limit is involved. A follow-up should measure the intake of one GPU from three senders with a plain copy benchmark.</li>
<li>The intake rates rise slowly with the ratio ({x15["in_rate_d"]:.0f} → {x4["in_rate_d"]:.0f} GB/s by data phase). The cause is not known.</li>
<li>The balanced run (ratio 1) is slower per byte than the others: {x1["in_rate_d"]:.0f} GB/s into each GPU. In the balanced run every GPU sends and receives at the same time, so it is not comparable with the incast runs. Also, even in the balanced run the GPUs are not equal: {G(1)} has the longest data phase ({bal_data[1]:.0f} µs vs {min(bal_data.values()):.0f}–{sorted(bal_data.values())[-2]:.0f} µs for the others), and it is the last GPU to finish in every run (Test 3). We do not know why.</li>
<li>Only one value of SMs (16), tokens (4,096) and GPUs (4).</li>
</ul></div>

<h2>5. Test 2 · On a sender, does a store to a normal GPU complete faster than a store to the busy GPU?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>Use the baseline run with ratio 4. There every token has exactly one destination GPU. So each token's wait time belongs to exactly one destination.</li>
<li>On every sender, put each token into one of three groups: to {G(HOT)} (the busy receiver), to one of the two other GPUs, or to the sender's own memory.</li>
<li>Pool the tokens of the 3 traced repeats. For each sender and group report the median wait time, the range of the three per-repeat medians, and the median store-instruction time.</li>
<li>As a <b>reference</b>, do the same on sender {G(HOT)}. {G(HOT)} sends its large share into its own memory, so very few of its stores go over the busy path into {G(HOT)}.</li>
<li>Second check, at ratios 1, 1.5 and 2 (tokens have several destinations): on {G(1)}–{G(3)}, split the tokens into those that include {G(HOT)} among their destinations and those that do not. Ratio 1 is a control: there {G(HOT)} is not busy, so the split should make no difference. (At ratio 3 every token includes {G(HOT)}, so it cannot be split.)</li>
</ol>
<h3>What one number means</h3>
<p>"{T2[1]["busy"]["v"]:.2f} µs" in the row "{G(1)}, to {G(HOT)}" means: for the tokens that {G(1)} sent to {G(HOT)}, the time from the start of the store until the warp's wait returned had a median of {T2[1]["busy"]["v"]:.2f} µs ({T2[1]["busy"]["n"]:,} tokens over 3 repeats).</p>
<h3>Predictions</h3>
{report.figure(predict_svg, 'Figure 7. What the two explanations predict for the ratio-4 groups. Prediction 1: only stores to the busy GPU wait long. Prediction 2: all stores of the sender wait long, because they wait in the same queue.')}
<h3>Results</h3>
{report.table(['sender', 'tokens sent', 'number of tokens', 'median wait (µs)', 'range of the 3 repeat medians', 'median store-instruction time (µs)'], t2_rows, num_cols=(2, 3, 4, 5))}
{report.table(['ratio', 'sender', f'tokens including {G(HOT)}', 'median wait (µs)', f'tokens without {G(HOT)}', 'median wait (µs)', 'difference (µs)'], t2s_rows, num_cols=(2, 3, 4, 5, 6))}
{report.figure(fig_t2, f'Figure 8. (a) Ratio 4: median wait time of each sender\'s tokens, grouped by destination. (b) Ratios 1–2: median over {G(1)}–{G(3)} of the wait time of tokens that include {G(HOT)} and of tokens that do not.')}
<h3>Reasoning</h3>
<ol>
<li><b>Busy vs normal, ratio 4.</b> On {G(1)}–{G(3)} the median wait for stores to {G(HOT)} is {min(busy_v):.2f}–{max(busy_v):.2f} µs. For stores to the other two GPUs it is {min(normal_v):.2f}–{max(normal_v):.2f} µs. Busy minus normal is {min(diff_bn):+.2f} to {max(diff_bn):+.2f} µs. That is no larger than the range of the three repeat medians in the table. So a store to a normal GPU waits as long as a store to the busy GPU. (The small difference has the same sign on all three senders: stores to the busy GPU wait slightly <i>less</i>. We do not know why.)</li>
<li><b>Against the reference.</b> On {G(HOT)} a store to the same normal GPUs waits only {ref_normal:.2f} µs, and a store to its own memory {ref_own:.2f} µs. On {G(1)}–{G(3)} the stores to normal GPUs wait {min(normal_v) / ref_normal:.1f}–{max(normal_v) / ref_normal:.1f}× as long. The destinations are the same, so the extra wait comes from what else is in the sender's queue: the stores to {G(HOT)}. This is Prediction 2.</li>
<li><b>Own memory.</b> Stores into the sender's own memory do not use NVLink at all. On {G(1)}–{G(3)} they still wait {min(own_v):.2f}–{max(own_v):.2f} µs, far above {G(HOT)}'s {ref_own:.2f} µs. So at least part of the shared waiting happens before NVLink, on the sending SM. But own-memory stores wait about {min(n - o for n, o in zip(normal_v, own_v)):.1f}–{max(n - o for n, o in zip(normal_v, own_v)):.1f} µs less than stores to other GPUs, so they do not wait in exactly the same way. We cannot explain this difference with the data.</li>
<li><b>Tokens with and without {G(HOT)}.</b> At ratios 1.5 and 2 the differences are {min(split_diffs[1.5] + split_diffs[2.0]):+.2f} to {max(split_diffs[1.5] + split_diffs[2.0]):+.2f} µs. In the control (ratio 1) they are {min(split_diffs[1.0]):+.2f} to {max(split_diffs[1.0]):+.2f} µs. So the unbalanced ratios show differences of the same size as the control, compared with waits of 4–6 µs. This agrees with point 1. (At ratio 1.5 only {split_small[0]}–{split_small[1]} tokens per sender avoid {G(HOT)}, so that row is noisy.)</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> On a sender that also sends to the busy {G(HOT)}, every store waits about the same time, whatever its destination ({min(busy_v + normal_v):.1f}–{max(busy_v + normal_v):.1f} µs median at ratio 4, including stores to normal GPUs). The same stores from a sender with little busy traffic wait {ref_normal:.1f} µs. So stores to normal GPUs are slowed because they share a queue with the stores to the busy GPU. For observation this means: a sender's wait time does not tell which receiver is slow.</div>
<div class="warnbox"><b>Limits of Test 2.</b>
<ul>
<li>The test shows that the waiting is shared. It does not show exactly where the shared queue is. The slowed own-memory stores point to the SM (the TMA unit). The NVLink links or the switch may add to it. A test that sends to {G(HOT)} and to the normal GPUs from separate SMs would separate these; it needs a kernel change.</li>
<li>The reference sender {G(HOT)} differs in more than its busy traffic: its data phase is shorter, and it sends many more stores into its own memory. The comparison is therefore strong evidence, not a controlled experiment.</li>
<li>The wait time measures when the bytes left the sender, not when they arrived. Nothing here measures the arrival at {G(HOT)} or at the normal GPUs.</li>
<li>At ratios 1–3 a token has several destinations and one shared "done" stamp (section 3). Per-lane times at these ratios cannot be compared by destination.</li>
</ul></div>

<h2>6. Test 3 · Do the stores to the normal GPUs finish earlier than the stores to {G(HOT)}?</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>Use the baseline runs. For each sender and traced repeat, take each token's "done" stamp minus the release of the opening barrier on the same GPU.</li>
<li>For each destination GPU, sort these times. Plot the fraction of the sender's tokens to that GPU that are done by each moment (Figure 9, sender {G(1)}, first repeat, ratio 1 and ratio 4). A token with several destinations counts for each of them.</li>
<li>At ratio 4, for each sender {G(1)}–{G(3)} and each destination, read the time when half and when all of its tokens to that destination were done. Report the median over the 3 repeats.</li>
<li>For every GPU and ratio, read the data phase (defined in Test 1) and the <b>closing-barrier wait</b> = release of the closing barrier (last SM) − last warp done, on the same GPU. Median over the 3 repeats.</li>
</ol>
<h3>What one number means</h3>
<p>"{t3_rows[0][1 + 2]}" in the row {G(1)}, column {G(2)}, means: half of the tokens {G(1)} sent to {G(2)} were done {t3_rows[0][1 + 2].split(' / ')[0]} µs after the opening barrier, and all of them {t3_rows[0][1 + 2].split(' / ')[1]} µs after it. The closing-barrier wait is how long a GPU that has finished its own sending waits for the others before the kernel ends.</p>
<h3>Results</h3>
{report.figure(fig_t3, f'Figure 9. Sender {G(1)}, first traced repeat. Fraction of its stores to each destination that are done, against the time after the opening barrier. (a) Ratio 1. (b) Ratio 4.')}
{report.table(['sender (ratio 4)'] + [f'to {G(d)}: half / all done (µs)' for d in range(NR)] + ['data phase (µs)'], t3_rows, num_cols=(1, 2, 3, 4, 5))}
{report.figure(fig_t3b, '(a) Data phase and (b) closing-barrier wait of every GPU, against the ratio. Median of 3 repeats.').replace('<figcaption>', '<figcaption>Figure 10. ')}
<h3>Reasoning</h3>
<ol>
<li>In Figure 9(b) the curves for all destinations rise together and end together. At ratio 4 the last store to any normal GPU or to own memory is done within {last_gap:.0f} µs of the last store to {G(HOT)}, on every sender (table). The data phases are about {min(data4[s] for s in NORMAL):.0f}–{max(data4[s] for s in NORMAL):.0f} µs, so the stores to the normal GPUs do not finish early.</li>
<li>There are two reasons, and this test cannot separate them. (a) Tokens are shuffled and each warp handles its tokens in order, so a warp cannot skip ahead to a token for a normal GPU while it waits for one to {G(HOT)}. (b) Test 2's shared waiting: even the stores to normal GPUs take as long as stores to {G(HOT)}. Either one alone would keep the curves together.</li>
<li>Figure 10 shows who waits at the end. {G(HOT)} finishes its own sending early (data phase {dp[(4.0, HOT)]:.0f} µs at ratio 4, because most of its tokens go into its own memory) and then waits {cw[(4.0, HOT)]:.0f} µs in the closing barrier. {G(1)}–{G(3)} wait only {min(cw[(4.0, r)] for r in NORMAL):.0f}–{max(cw[(4.0, r)] for r in NORMAL):.0f} µs.</li>
<li>{G(1)} has the smallest closing-barrier wait ({cw[(1.0, 1)]:.1f} µs) {"at every ratio" if r1_last else "at most ratios"}, including the balanced one: it is always the last GPU to finish. That wait is about the time a barrier needs when nobody else is late.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> With a busy receiver, no sender finishes its stores to the normal GPUs early. On {G(1)}–{G(3)} all destinations finish within {last_gap:.0f} µs of each other, at the end of a data phase of {min(data4[s] for s in NORMAL):.0f}–{max(data4[s] for s in NORMAL):.0f} µs. The only GPU that waits long at the closing barrier is the busy receiver {G(HOT)} itself ({cw[(4.0, HOT)]:.0f} µs at ratio 4), because its own sending is mostly local.</div>
<div class="warnbox"><b>Limits of Test 3.</b>
<ul>
<li>The test shows the outcome (nothing finishes early), not the cause. Point 2 above names two causes that this test cannot separate.</li>
<li>"Done" is when the bytes left the sender. Arrival times at the receivers were not measured.</li>
<li>That {G(HOT)} sends mostly to itself is a property of the generator (every sender, including {G(HOT)}, sends R times more to {G(HOT)}). In a real model the busy GPU's own sending may look different.</li>
<li>Why {G(1)} is always the last to finish, even in the balanced run, is not known.</li>
</ul></div>

<h2>7. Test 4 · Does reusing the buffer earlier (<code>wait_group.read</code>) change anything?</h2>
{SRC['t4']}
<p><code>cp.async.bulk.wait_group.read 0</code> waits only until the TMA unit has finished <i>reading</i> the shared memory. After that the warp may overwrite the buffer with the next token, even if the bytes have not yet been sent out completely. If warps lost time waiting for slow stores before they could load the next token, this build would be faster.</p>
<h3>Steps</h3>
<ol>
<li>Build the kernel with the <code>--wait-read</code> flag. It replaces the loop-top <code>wait_group 0</code> with <code>wait_group.read 0</code> and changes nothing else.</li>
<li>Run the same five ratios with the same routing (same seed), as in section 2.1.</li>
<li>Compare the Kineto kernel times of the two builds at each ratio.</li>
<li>At ratio 4, compare the median wait time per destination group (as in Test 2). In this build the "done" stamp is taken after <code>wait_group.read</code> returns.</li>
<li>For every run and repeat, take the longest data phase over the four GPUs, and the largest p99 wait time over {G(1)}–{G(3)}. Mark a repeat as <b>slow</b> if its longest data phase is more than 10 % above the fastest repeat of the same run.</li>
</ol>
<h3>What one number means</h3>
<p>"{kdiff[-1]:+.2f} %" at ratio 4 means: the average kernel time over 20 untraced dispatches was {abs(kdiff[-1]):.2f} % {"longer" if kdiff[-1] > 0 else "shorter"} with <code>wait_group.read</code> than with the baseline build (largest of the four GPUs in both).</p>
<h3>Results</h3>
{report.table(['ratio', 'baseline kernel time (µs)', 'wait_group.read kernel time (µs)', 'change', 'spread over the 4 GPUs, baseline (µs)'], t4_rows, num_cols=(1, 2, 3, 4))}
{report.table(['sender (ratio 4)', f'to {G(HOT)}: base', f'to {G(HOT)}: .read', 'to other two: base', 'to other two: .read', 'own: base', 'own: .read'], t4w_rows, num_cols=range(1, 7))}
<p class="small">Median wait time in µs, as in Test 2.</p>
{report.figure(fig_t4, 'Figure 11. Every traced repeat of every run, both builds. (a) The longest data phase over the four GPUs. (b) The largest p99 wait time over GPUs 5–7. One point = one repeat.')}
<h3>Reasoning</h3>
<ol>
<li>The kernel time changes by {min(kdiff):+.2f} % to {max(kdiff):+.2f} %. That is about 1–2 µs, the same size as the spread between the four GPUs of one run. So the build makes no difference to the kernel time.</li>
<li>The median wait times of the two builds differ by {min(w4_diff):+.2f} to {max(w4_diff):+.2f} µs. So, in this kernel, "finished reading the buffer" is reported at about the same time as "finished sending". Releasing the buffer at the read therefore frees the warp only slightly earlier.</li>
<li>Test 1 found that the flow into {G(HOT)} sets the time. A change on the sending side that does not reduce the bytes into {G(HOT)} cannot shorten the kernel. The result agrees with that.</li>
<li><b>Slow repeats.</b> Figure 11 shows that some repeats are much slower than the others of the same run. Their longest data phase is {min(extra):.0f}–{max(extra):.0f} µs longer, and their p99 wait reaches up to {max(p99_slow):.0f} µs, while in the other repeats it is at most {max(p99_fast):.0f} µs. They occur in both builds ({n_slow["base"]} of {len(RATIOS) * NREP} baseline repeats, {n_slow["waitread"]} of {len(RATIOS) * NREP} <code>.read</code> repeats). {"Most of them are the second of the three repeats" if slow_by_rep.get(1, 0) >= max(slow_by_rep.values()) else "They are spread over the repeats"} (repeat 1: {slow_by_rep.get(0, 0)}, repeat 2: {slow_by_rep.get(1, 0)}, repeat 3: {slow_by_rep.get(2, 0)}). So they are not caused by the <code>.read</code> build. Any p99 comparison between the builds is dominated by them.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> Reusing the buffer as soon as it has been read (<code>wait_group.read</code>) changes the kernel time by at most {max(abs(k) for k in kdiff):.1f} %, and the median wait time by at most {max(abs(w) for w in w4_diff):.2f} µs. It does not help when one receiver is busy.</div>
<div class="warnbox"><b>Limits of Test 4.</b>
<ul>
<li>This test does not show whether a warp loses time because one slow store holds up its next token. <code>wait_group.read</code> still waits for the stores of the whole warp to be read, and at ratio 4 a token has only one store anyway. A test of that question would need a kernel in which a warp does not wait for its own previous stores at all.</li>
<li>The slow repeats are unexplained. They hit all four GPUs in the same repeat. Three traced repeats per run are too few to say how often they happen.</li>
</ul></div>

<h2>8. Test 5 · The same question with the total traffic held constant</h2>
{SRC['t5']}
<p>Tests 1–4 used DeepEP's test generator, which reaches a ratio R partly by sending each token to fewer GPUs, so the total traffic falls as R grows (section 2.2). Test 5 repeats the question with our own routing that keeps the total fixed. Only the share of tokens that goes to {G(HOT)} changes.</p>
<h3>Steps</h3>
<ol>
<li>Every sender routes its 4,096 tokens so that each token goes to exactly k GPUs, with k the same in every run. {G(HOT)} receives R times as many tokens as each other GPU. The token's 8 experts are split evenly over its k GPUs.</li>
<li>Case k = 1: R = 1, 1.5, 2, 3, 4. Every sender sends 4,096 token copies in every run. Case k = 2: R = 1, 1.5, 2, 3, with 8,192 copies in every run. (With 4 GPUs and k = 2, {G(HOT)} cannot get more than 3 times the others, because it can receive each token at most once.)</li>
<li>Each run: baseline build, {FK1[0]['nrep']} traced dispatches and 20 Kineto timings, 16 SMs. The run script now also calibrates the GPU clocks around every traced dispatch; this test does not need cross-GPU times.</li>
<li>Run on {FK1[0]['time'][:10]}, GPUs 4–7. Results: <code>results_fixedk/</code>; log: <code>logs/sweep_fixedk.log</code>.</li>
</ol>
<h3>What the numbers mean</h3>
<ul>
<li><b>Kernel time</b>: as in Test 1, the Kineto average with probes off, the largest of the four GPUs.</li>
<li><b>Bytes into {G(HOT)}</b> = tokens the three other GPUs send to {G(HOT)} × 14,464 B.</li>
<li><b>Data phase</b> of a GPU: from the opening barrier's release to the end of its last dispatch warp (median of the traced dispatches). "Longest" is the longest among GPUs 5–7.</li>
<li><b>Rate into {G(HOT)}</b> = bytes into {G(HOT)} ÷ longest data phase.</li>
<li><b>Wait per store</b> (k = 1 only, where each token has exactly one destination): from the store being started until <code>wait_group</code> returned for that token. The median over each sender's tokens to that destination; the table gives the range over senders GPU 5–7.</li>
</ul>
<h3>Results</h3>
{report.table(['k', 'R', f'tokens to {G(HOT)} per sender', 'to each other GPU', 'total copies per sender', f'MB into {G(HOT)}', 'kernel time (µs)', 'longest data phase, GPUs 5–7 (µs)', f'data phase of {G(HOT)} (µs)', f'rate into {G(HOT)} (GB/s)'], t5_rows, num_cols=(2, 3, 4, 5, 6, 7, 8, 9))}
{report.figure(fig_t5, f'Figure 12. (a) Kernel time against R with the total traffic fixed. Dashed: what we would see if the senders’ output set the time (the output is the same at every R). (b) Bytes into {G(HOT)} divided by the longest data phase.')}
{report.table(['R (k = 1)', f'wait, stores to {G(HOT)} (µs)', 'wait, stores to the other two GPUs (µs)', 'wait, stores to own memory (µs)'], t5w_rows, num_cols=(1, 2, 3))}
{report.figure(fig_t5w, 'Figure 13. Median wait per store by destination, k = 1, mean over senders GPU 5–7.')}
<h3>Reasoning</h3>
<ol>
<li>Every sender sends the same number of bytes at every R. If the senders' output decided the time, the kernel time would stay flat (dashed lines). It does not: with k = 1 it rises from {FK1[0]['kt']:.0f} to {FK1[-1]['kt']:.0f} µs (×{FK1[-1]['kt'] / FK1[0]['kt']:.2f}); with k = 2 from {FK2[0]['kt']:.0f} to {FK2[-1]['kt']:.0f} µs (×{FK2[-1]['kt'] / FK2[0]['kt']:.2f}). Only the share going to {G(HOT)} changed, so the extra time comes from the flow into {G(HOT)}.</li>
<li>The rate into {G(HOT)} rises from {FK1[0]['intake']:.0f} GB/s (k = 1) and {FK2[0]['intake']:.0f} GB/s (k = 2) at R = 1 to {FK1[-1]['intake']:.0f} and {FK2[-1]['intake']:.0f} GB/s at the largest R, and the two cases agree at the same R. So as R grows, {G(HOT)}'s intake approaches a ceiling of about {max(x['intake'] for x in FK1 + FK2):.0f} GB/s, and the senders' data phases stretch to match it.</li>
<li>{G(HOT)}'s own data phase gets shorter as R grows ({FK1[0]['data'][HOT]:.0f} → {FK1[-1]['data'][HOT]:.0f} µs for k = 1): it keeps its own large share in its own memory and sends less to the others. It then waits for the others at the closing barrier.</li>
<li>On GPUs 5–7, a store to {G(HOT)} and a store to another GPU wait the same time at every R ({FK1[0]['wait']['busy'][2]:.1f} vs {FK1[0]['wait']['normal'][2]:.1f} µs at R = 1, {FK1[-1]['wait']['busy'][2]:.1f} vs {FK1[-1]['wait']['normal'][2]:.1f} µs at R = 4). Both waits grow with R. Stores to own memory wait slightly less but grow too.</li>
</ol>
<div class="finding"><b>Conclusion of Test 5.</b> With the total traffic fixed, sending a larger share to one GPU makes the dispatch slower in step with the bytes into that GPU: ×{FK1[-1]['kt'] / FK1[0]['kt']:.2f} at R = 4 (k = 1). The rate into {G(HOT)} climbs to about {max(x['intake'] for x in FK1 + FK2):.0f} GB/s. A sender's stores to the busy GPU and to the other GPUs wait equally long at every R, so the sender's per-store waits show that something downstream is congested, but not which receiver.</div>
<div class="warnbox"><b>Limits.</b> One build (baseline), one SM count (16), one routing seed per run, {FK1[0]['nrep']} traced dispatches. {G(HOT)} also sends its own large share into its own memory, so its local work grows with R as well. The ceiling of about {max(x['intake'] for x in FK1 + FK2):.0f} GB/s is the highest rate reached here; it was not compared with a plain copy benchmark into one GPU from three senders. Where the shared waiting happens (the sender's TMA unit, the links or the switch) is still not separated.</div>

<h2>9. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>One busy receiver slows down every sender as a whole.</b> The flow into {G(HOT)} runs at a nearly fixed {min(in_d_unb):.0f}–{max(in_d_unb):.0f} GB/s and sets the kernel time (Test 1). The other GPUs then send at {x4["out_rate"] / x1["out_rate"] * 100:.0f} % of their balanced rate at ratio 4 (Test 1).</li>
<li><b>Stores to the normal GPUs are slowed too.</b> On a sender, a store to a normal GPU waits as long as a store to {G(HOT)}: {min(normal_v):.1f}–{max(normal_v):.1f} µs vs {min(busy_v):.1f}–{max(busy_v):.1f} µs at ratio 4 (Test 2). From {G(HOT)}, which sends little over the busy path, the same kind of store waits {ref_normal:.1f} µs (Test 2).</li>
<li><b>So the normal GPUs receive their data at the pace of the busy one.</b> Their stores finish at the end of the data phase, together with the stores to {G(HOT)} (Test 3: within {last_gap:.0f} µs). Only {G(HOT)} itself finishes early and waits {cw[(4.0, HOT)]:.0f} µs at the closing barrier (Test 3).</li>
<li><b>Releasing the buffer earlier does not help</b> ({min(kdiff):+.1f} % to {max(kdiff):+.1f} % kernel time, Test 4), as expected when the limit is the flow into {G(HOT)} (Test 1).</li>
<li><b>The result holds when the total traffic is fixed.</b> DeepEP's generator lowers the total traffic as R grows (section 2.2). With our own routing that keeps the total constant, the kernel time rises with the share sent to {G(HOT)} (Test 5: ×{FK1[-1]['kt'] / FK1[0]['kt']:.2f} at R = 4 with one GPU per token), the rate into {G(HOT)} climbs to about {max(x['intake'] for x in FK1 + FK2):.0f} GB/s, and stores to the busy and the other GPUs wait equally long at every R (Test 5).</li>
<li><b>Open points.</b> Where exactly the shared queue sits (the SM's TMA unit, the links, or the switch) is not separated (Test 2). Whether {min(in_d_unb):.0f}–{max(in_d_unb):.0f} GB/s is the most a GPU can take in from three senders was not measured (Test 1). The slow repeats (Test 4) and the always-last {G(1)} (Tests 1 and 3) are unexplained.</li>
</ol>

<h2>10. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li>In DeepEP's dispatch, each warp waits once per token, at the top of its loop, for all of the token's stores together. The trace confirms this: all lanes of a token get the same completion stamp. So the kernel has no per-destination completion time, even with per-lane probes.</li>
<li>Even per token, the wait time does not point at the slow receiver. With one busy receiver, all stores of a sender wait about the same time (Test 2). To find the busy receiver, use the routing instead: the number of tokens each GPU receives is known before the kernel starts. The GPU that receives the most bytes from other GPUs, divided by about 0.3 TB/s, gives the expected dispatch time on this node with 16 SMs and this generator (Test 1).</li>
<li>A long closing-barrier wait on one GPU, while all others wait only a few µs, is the trace pattern of a busy receiver in this generator (Test 3). In a real model the busy GPU may send more to others, and the pattern may be weaker.</li>
<li>An idea that was <b>not tested</b>: if the stores to the busy GPU were issued from their own SMs, or after the others, the normal GPUs might get their data earlier. Whether this helps the next step (for example the expert computation or the combine) would need a kernel change and a new measurement.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Added (2026-10-15):</b> section 2.2 explains why the tokens sent to {G(HOT)} rise and fall with R under DeepEP's generator (it lowers the destinations per token as R grows). Test 5 is new: a sweep with our own routing that keeps the total traffic constant. It confirms the conclusions of Tests 1 and 2 without that confound.</li>
<li><b>Wrong:</b> "Hot and idle destinations coincide at every ratio (within 0.2 µs)", shown with per-lane latencies at all five ratios. All lanes of a token record the same completion stamp (section 3), so at ratios 1–3 that comparison compared tokens with themselves. <b>Now:</b> Test 2 compares different tokens: single-destination tokens at ratio 4, and tokens with and without {G(HOT)} at ratios 1–2, with {G(HOT)} as reference.</li>
<li><b>Wrong:</b> "wait_group.read raises the per-lane p99 at ratio 4 to 71 µs (baseline 31 µs): more stores sit in the same saturated queue." The high p99 comes from slow repeats, which occur in both builds (Test 4). The medians of the two builds differ by at most {max(abs(w) for w in w4_diff):.2f} µs. <b>Now:</b> no claim that the <code>.read</code> build deepens a queue.</li>
<li><b>Wrong:</b> "the idle ranks' data planes end within 168 µs of the hot rank's". That number was the spread of the per-GPU first-to-last warp spreads and measured nothing about destinations. <b>Now:</b> Test 3 reports the half and all-done times per destination.</li>
<li><b>Wrong:</b> the method said the intake was "bytes into rank 0 ÷ (last − first store to rank 0), stamps aligned with the per-run clock offsets". The code divided by the Kineto kernel time, and these runs have no clock offsets at all. The shared procedure text also described a clock calibration around every traced dispatch that these runs did not do. <b>Now:</b> both intake definitions are given (kernel time and data phase), and section 2 says that there is no cross-GPU calibration.</li>
<li><b>Wrong:</b> "the generator caps destinations per token at … 2 at ratio 1.5 to 3". At ratio 1.5 the cap is ⌊3/1.5⌋ + 1 = 3 (measured mean: {T1[1.5]["k"]:.2f}). <b>Now:</b> table in section 2.2.</li>
<li><b>Imprecise:</b> "The hot rank's intake saturates at about 321 GB/s … the link into one GPU is the resource that is full." The flow into {G(HOT)} sets the time, but it was not compared with a measured maximum, and it is below the 352 GB/s that one GPU reached into another in E1 (Test 5). <b>Now:</b> Test 1 conclusion and limits.</li>
<li><b>Not supported:</b> "the per-SM async-proxy queue is a FIFO shared by every destination … sender-side FIFO sharing in the SM's async proxy, upstream of the link". The data show that the waiting is shared, and the slowed own-memory stores point to the SM, but the location was not isolated. <b>Now:</b> Test 2 reasoning and limits.</li>
<li><b>Not supported:</b> "the warp-level coupling is real but is not where the time goes". The <code>.read</code> build does not remove that coupling, and at ratio 4 there is none within a token. <b>Now:</b> Test 4 limits.</li>
<li><b>Imprecise:</b> "16 SMs keeps the per-SM issue capacity near the link so that sender saturation does not mask destination effects" was not checked. <b>Now:</b> stated only as the chosen setting (DeepEP would choose {ratio_sms}).</li>
<li><b>Removed:</b> the "slot wait" figure. It was recorded by lane 0, which never issues a store (lane 0 issued {lane0_stores} stores in all traces), and it equals the warp's wait time, so it repeated the wait-time data. Also removed: the "first-to-last warp spread" figure, which did not address the question.</li>
<li><b>New:</b> the slow repeats; {G(1)} finishing last in every run; {G(HOT)} waiting long at the closing barrier; the comparison with {G(HOT)} as a reference sender; the prediction figures.</li>
<li><b>Removed:</b> references to "problem P1", "the analysis note" and "the queue E1 identified". The one result from E1 that is used is restated with its source.</li>
<li><b>Moved and marked as untested:</b> the suggestion to issue the busy GPU's stores last or from separate SMs.</li>
</ol></div>
'''
meta = f"experiment E2 · {len(RUNS)} runs · {times[0]} – {times[-1][11:]} · 4 × H100 on host GPUs 4–7 · scripts: e2_sweep.py, common/run_dispatch.py, common/apply_trace_patch.py (--wait-read), e2_analyze.py"
html = report.page('E2 · One busy receiver: are the other receivers slowed too?',
                   f'DeepEP dispatch on four GPUs with {G(HOT)} receiving up to four times more tokens than the others. Four tests: what sets the time, whether a sender\'s stores to the other GPUs wait too, who finishes first, and whether earlier buffer reuse helps.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
