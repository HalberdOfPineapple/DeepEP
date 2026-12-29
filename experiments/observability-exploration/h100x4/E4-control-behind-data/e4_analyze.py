"""Build report.html for E4 from the nine runs in results/*.pt.

E4 measures the small count messages that DeepEP's dispatch kernel sends between GPUs (phase E of the notify part)
and how long the receiving SM 0 waits for them (phase F). The report presents six tests, each as its own unit
(question, source code, steps, what one number means, results, reasoning, conclusion, limits). Only the section
"Putting the tests together" combines numbers from different tests, and there each number names its test.

All cross-GPU arithmetic is done on integer nanoseconds first: the raw %globaltimer stamps are about 1.8e18 ns, and
converting them to float64 before subtracting would round every result to a multiple of 256 ns (the earlier version
of this script did exactly that).
"""
import collections, glob, json, os, statistics, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, trace_layout as TL
from viz import PALETTE, INK, MUTED

HOST = [4, 5, 6, 7]                       # process rank r runs on host GPU HOST[r] (CUDA_VISIBLE_DEVICES=4,5,6,7 in e4_sweep.py)
G = lambda r: f'GPU {HOST[r]}'
NR = 4

RUNS = [('base_sms16_tok64', '64 tokens, 16 SMs'), ('base_sms16_tok256', '256 tokens, 16 SMs'),
        ('base_sms16_tok4096', '4096 tokens, 16 SMs'), ('base_sms32_tok4096', '4096 tokens, 32 SMs'),
        ('incast4_sms16_tok4096', 'incast, 4096 tokens, 16 SMs'),
        ('reloc4M_sms16_tok4096', 'array +4 MiB, 16 SMs'), ('reloc4M64_sms16_tok4096', 'array +4 MiB +64 B, 16 SMs'),
        ('reloc4M_sms32_tok4096', 'array +4 MiB, 32 SMs'), ('reloc4M64_sms32_tok4096', 'array +4 MiB +64 B, 32 SMs')]


# =====================================================================================================
# Loading: one-way samples, their split into lateness L and receiver wait W, phase stamps, calibrations
# =====================================================================================================
def load_run(name):
    d = torch.load(os.path.join(HERE, 'results', name + '.pt'), weights_only=False)
    a = d['args']; S = a['num_sms']; NLE = a['num_experts'] // NR
    cl = d['ranks'][0]['clocks']; nrep = len(d['ranks'][0]['traces'])
    smp = collections.defaultdict(list)       # per sample: rep, s, d, kind, oneway, L, W (ns)
    ranks = []                                # per (rep, rank): phase stamps and the wait decomposition of Test 6
    cal = []                                  # per repeat: calibration records
    for rep in range(nrep):
        tr = {g['rank']: g['traces'][rep] for g in d['ranks']}
        cb, ca = cl[rep]['before']['offset'], cl[rep]['after']['offset']
        off = {k: (cb[k] + ca[k]) / 2 for k in cb}                        # off[(a,b)] = clock_b - clock_a, mean of the two calibrations
        cal.append(dict(gap_s=cl[rep]['after']['host_time'] - cl[rep]['before']['host_time'], host_before=cl[rep]['before']['host_time'],
                        host_after=cl[rep]['after']['host_time'], before=cb, after=ca,
                        rtt=list(cl[rep]['before']['rtt'].values()) + list(cl[rep]['after']['rtt'].values()),
                        tri=[abs(c[(x, y)] + c[(y, z)] - c[(x, z)]) for c in (cb, ca) for x in range(NR) for y in range(NR) for z in range(NR) if len({x, y, z}) == 3]))
        sm = {r: tr[r][TL.SM:TL.SM + 32 * S].view(S, 32) for r in range(NR)}
        P = {r: int(sm[r][0, 5]) for r in range(NR)}                     # SM 0 poll start ("E issued") on the rank's own clock
        # ---- one-way samples: only the first slot each receiving thread polls (slots 0..127) ----
        for s in range(NR):
            for dd in range(NR):
                if dd == s: continue
                o = off[(s, dd)]
                pairs = [('rank', int(tr[s][TL.SEND + s]), int(tr[dd][TL.RECV + s]))]           # rank count: receiver slot s
                for le in range(NLE):
                    slot = NR + NLE * s + le                                                    # expert count: receiver slot 4 + 64 s + le
                    if slot >= 128: break
                    pairs.append(('expert', int(tr[s][TL.SEND + NR + NLE * dd + le]), int(tr[dd][TL.RECV + slot])))
                for kind, ts, trv in pairs:
                    if not (ts and trv): continue
                    smp['rep'].append(rep); smp['s'].append(s); smp['d'].append(dd); smp['kind'].append(kind)
                    smp['ow'].append((trv - ts) - o)          # one-way = RECV - SEND - offset   (integer subtraction first)
                    smp['L'].append((P[dd] - ts) - o)         # receiver lateness = poll start - SEND - offset
                    smp['W'].append(trv - P[dd])              # receiver wait = RECV - poll start (one clock)
        # ---- per-rank phases (Test 3/4 tables, Test 6) ----
        for r in range(NR):
            g = sm[r]
            open_rel = int(g[:, 2].max()); cmax = int(g[:, 3].max())
            latest_peer = max((P[s] - P[r]) - off[(r, s)] for s in range(NR) if s != r)   # latest peer's poll start, on r's clock, minus own
            ranks.append(dict(rep=rep, r=r, entry=int(g[0, 0]), open_rel=open_rel, count_us=(cmax - open_rel) / 1e3,
                              P_al=P[r] - (off[(0, r)] if r else 0), wait_us=(int(g[0, 6]) - P[r]) / 1e3, late_peer_us=latest_peer / 1e3,
                              CE_us=(P[r] - int(g[0, 3])) / 1e3, FH_us=(int(g[0, 7]) - int(g[0, 6])) / 1e3))
    smp = {k: np.array(v) for k, v in smp.items()}
    for k in ('ow', 'L', 'W'): smp[k] = smp[k] / 1e3                       # µs
    t_off = [g['t_untraced_s'] * 1e6 for g in d['ranks']]; t_on = [g['t_traced_s'] * 1e6 for g in d['ranks']]
    # poll start of each rank relative to the earliest rank, per repeat (rank-0 clock)
    rel = collections.defaultdict(list)
    for rep in range(nrep):
        rr = [x for x in ranks if x['rep'] == rep]; m = min(x['P_al'] for x in rr)
        for x in rr: rel[x['r']].append((x['P_al'] - m) / 1e3)
    return dict(name=name, args=a, S=S, nrep=nrep, smp=smp, ranks=ranks, cal=cal, t_us=statistics.mean(t_off),
                ovh=[(b / a_ - 1) * 100 for a_, b in zip(t_off, t_on)], time=d['time'], dst=[g['dst_counts'].tolist() for g in d['ranks']],
                k_mean=statistics.mean(g['k_mean'] for g in d['ranks']), poll_rel=rel,
                nwarps=int((d['ranks'][0]['traces'][0][TL.WARP:TL.WARP + 4 * 512].view(512, 4)[:, 0] > 0).sum()))


RUN = {n: load_run(n) for n, _ in RUNS}
LAB = dict(RUNS)
pc = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')
early = lambda c: c['smp']['L'] < 0


def stats_row(c):
    s = c['smp']; e = early(c); ow = s['ow']
    per_rep = [np.median(ow[e & (s['rep'] == r)]) for r in range(c['nrep']) if (e & (s['rep'] == r)).sum() >= 5]
    return dict(n=len(ow), p50=pc(ow, 50), p90=pc(ow, 90), p99=pc(ow, 99), mx=ow.max(), ne=int(e.sum()), fe=e.mean(),
                e50=pc(ow[e], 50), e90=pc(ow[e], 90), e99=pc(ow[e], 99), erep=(min(per_rep), max(per_rep)) if per_rep else (np.nan, np.nan),
                l50=pc(ow[~e], 50), lW50=pc(s['W'][~e], 50), lW90=pc(s['W'][~e], 90), Wmin=s['W'].min())


ST = {n: stats_row(RUN[n]) for n in RUN}


def row_cells(n, first=None):
    x = ST[n]
    return [first or LAB[n], f'{x["n"]:,}', f'{x["p50"]:.2f}', f'{x["p90"]:.2f}', f'{x["p99"]:.2f}', f'{x["mx"]:.1f}',
            f'{x["ne"]:,} ({x["fe"] * 100:.0f} %)', f'{x["e50"]:.2f}', f'{x["e99"]:.2f}', f'{x["erep"][0]:.2f}–{x["erep"][1]:.2f}']


ROW_HDR = ['run', 'samples', 'one-way p50 (µs)', 'p90 (µs)', 'p99 (µs)', 'max (µs)', 'receiver already polling', 'those: p50 (µs)', 'those: p99 (µs)', 'per-repeat p50 range (µs)']


def scatter_points(ax, c, color_by_receiver=False, color=None, label=None, alpha=0.45):
    """One point per sample (duplicates on the 32 ns grid merged). x = lateness L, y = one-way time."""
    s = c['smp']
    groups = [(r, s['d'] == r, PALETTE[r], f'into {G(r)}') for r in range(NR)] if color_by_receiver else [(None, np.ones(len(s['ow']), bool), color, label)]
    for _, m, col, lab in groups:
        xy = np.unique(np.round(np.stack([s['L'][m], s['ow'][m]], 1) * 1000 / 32).astype(np.int64), axis=0) * 32 / 1000
        ax.scatter(xy[:, 0], xy[:, 1], s=9, color=col, alpha=alpha, linewidths=0, label=lab)


def diag(ax, lo, hi):
    xs = np.array([max(lo, 0), hi]); ax.plot(xs, xs, color=INK, lw=0.9, ls='--')
    ax.axvline(0, color=MUTED, lw=0.8)


# =====================================================================================================
# Test 1: clock calibration
# =====================================================================================================
allcal = [(c['host_before'], c['before']) for n in RUN for c in RUN[n]['cal']] + [(c['host_after'], c['after']) for n in RUN for c in RUN[n]['cal']]
allcal.sort(key=lambda t: t[0])
t0 = allcal[0][0]
drift_fit = {}
for b in (1, 2, 3):
    tt = np.array([t - t0 for t, _ in allcal]); yy = np.array([o[(0, b)] for _, o in allcal], dtype=np.float64)
    k, c0 = np.polyfit(tt, yy - yy[0], 1); drift_fit[b] = (k, np.std(yy - yy[0] - (k * tt + c0)), tt, yy - yy[0])
span_s = allcal[-1][0] - t0
diffs = [abs(c['after'][k] - c['before'][k]) for n in RUN for c in RUN[n]['cal'] for k in c['before']]
gaps_ms = [c['gap_s'] * 1e3 for n in RUN for c in RUN[n]['cal']]
d01 = [(c['gap_s'] * 1e3, c['after'][(0, 1)] - c['before'][(0, 1)]) for n in RUN for c in RUN[n]['cal']]
tri_all = [v for n in RUN for c in RUN[n]['cal'] for v in c['tri']]
rtt_all = [v for n in RUN for c in RUN[n]['cal'] for v in c['rtt']]
rtt_half = statistics.median(rtt_all) / 2
E1 = json.load(open(os.path.join(ROOT, 'E1-bulk-store-completion', 'results', 'e1_results.json')))
e1_off01 = next(p['offset_b_minus_a_median'] for p in E1['pingpong'] if p['a'] == 0 and p['b'] == 1)
e1_time = time.mktime(time.strptime(E1['meta']['time'], '%Y-%m-%d %H:%M:%S'))
first_off01 = allcal[0][1][(0, 1)]
e1_gap_s = t0 - e1_time
cal_rows = []
for n, lab in RUNS:
    c = RUN[n]['cal']; dd = [abs(x['after'][k] - x['before'][k]) for x in c for k in x['before']]
    cal_rows.append([lab, time.strftime('%H:%M:%S', time.localtime(c[0]['host_before'])), f'{statistics.median(x["gap_s"] for x in c) * 1e3:.0f}',
                     f'{statistics.median(dd):.0f}', f'{max(dd):.0f}', f'{statistics.median(v for x in c for v in x["tri"]):.0f}', f'{max(v for x in c for v in x["tri"]):.0f}',
                     f'{statistics.median(v for x in c for v in x["rtt"]):.0f}'])
f, axs = viz.fig(9.4, 3.6, ncols=2)
ax = axs[0]
for b, col in zip((1, 2, 3), (PALETTE[0], PALETTE[1], PALETTE[2])):
    k, res, tt, yy = drift_fit[b]
    ax.plot(tt, yy / 1e3, marker='o', ms=2.5, lw=1, color=col)
    viz.end_label(ax, tt[-1], yy[-1] / 1e3, f'{G(b)} − {G(0)}', col)
ax.set_xlabel('seconds since the first calibration'); ax.set_ylabel('offset change (µs)')
ax.set_title('(a) Clock offset to GPU 4, over the 9 runs')
ax = axs[1]
gx = np.array([g for g, _ in d01]); gy = np.array([abs(v) for _, v in d01])
ax.scatter(gx, gy, s=14, color=PALETTE[0], alpha=0.7, linewidths=0)
xs = np.array([0, gx.max() * 1.05]); ax.plot(xs, xs * abs(drift_fit[1][0]) / 1e3, color=INK, lw=0.9, ls='--')
ax.annotate(f'line: {abs(drift_fit[1][0]) / 1e3:.2f} ns per ms', (xs[1] * 0.55, xs[1] * 0.55 * abs(drift_fit[1][0]) / 1e3), xytext=(-110, 10), textcoords='offset points', fontsize=8.5, color=INK)
ax.set_xlim(0, None); ax.set_ylim(0, None)
ax.set_xlabel('time between the two calibrations (ms)'); ax.set_ylabel('|after − before| (ns)')
ax.set_title(f'(b) {G(1)} − {G(0)}: change within one repeat')
fig_cal = viz.to_svg(f)

# =====================================================================================================
# Test 2: quiet (64 and 256 tokens)
# =====================================================================================================
q64, q256 = RUN['base_sms16_tok64'], RUN['base_sms16_tok256']
f, axs = viz.fig(9.4, 3.8, ncols=2)
ax = axs[0]
scatter_points(ax, q64, color=PALETTE[0], label='64 tokens'); scatter_points(ax, q256, color=PALETTE[1], label='256 tokens')
lo = min(q64['smp']['L'].min(), q256['smp']['L'].min()); hi = max(q64['smp']['L'].max(), q256['smp']['L'].max())
diag(ax, lo, hi); ax.set_ylim(0, None)
ax.set_xlabel('receiver lateness L (µs)'); ax.set_ylabel('one-way time (µs)'); ax.set_title('(a) Every sample, two runs')
ax.legend(fontsize=8, loc='upper left', markerscale=1.5)
ax = axs[1]
M = np.full((NR, NR), np.nan); Nn = np.zeros((NR, NR), int)
s = q64['smp']
for a_ in range(NR):
    for b in range(NR):
        m = (s['s'] == a_) & (s['d'] == b)
        if m.any(): M[a_, b] = np.median(s['ow'][m]); Nn[a_, b] = m.sum()
ax.imshow(M, cmap='Blues', vmin=0, vmax=np.nanmax(M) * 1.4)
for a_ in range(NR):
    for b in range(NR):
        if not np.isnan(M[a_, b]): ax.text(b, a_, f'{M[a_, b]:.2f}\nn={Nn[a_, b]}', ha='center', va='center', fontsize=8, color=INK)
ax.set_xticks(range(NR)); ax.set_yticks(range(NR)); ax.set_xticklabels([G(r) for r in range(NR)], fontsize=8); ax.set_yticklabels([G(r) for r in range(NR)], fontsize=8)
ax.set_xlabel('receiver'); ax.set_ylabel('sender'); ax.set_title('(b) 64 tokens: median one-way per pair (µs)'); ax.grid(False)
fig_t2 = viz.to_svg(f)
pairavg = []
for a_ in range(NR):
    for b in range(a_ + 1, NR):
        pairavg.append(((M[a_, b] + M[b, a_]) / 2, a_, b))
dirdiff = [M[a_, b] - M[b, a_] for a_ in range(NR) for b in range(a_ + 1, NR)]

# =====================================================================================================
# Tests 3 and 4: per-receiver tables
# =====================================================================================================
def per_gpu_rows(c):
    rows = []
    s = c['smp']
    for r in range(NR):
        cnt = [x['count_us'] for x in c['ranks'] if x['r'] == r]
        m = s['d'] == r
        rows.append([G(r), f'{statistics.median(cnt):.1f}', f'{statistics.median(c["poll_rel"][r]):.1f}', f'{min(c["poll_rel"][r]):.1f}–{max(c["poll_rel"][r]):.1f}',
                     f'{pc(s["ow"][m], 50):.2f}', f'{pc(s["W"][m], 50):.2f}', f'{(s["L"][m] < 0).mean() * 100:.0f} %'])
    return rows


GPU_HDR = ['receiving GPU', 'counting phase (µs)', 'poll start after earliest GPU, median (µs)', 'range over 8 repeats (µs)', 'one-way p50 into it (µs)', 'receiver wait W p50 (µs)', 'samples with receiver already polling']
f16, f32 = RUN['base_sms16_tok4096'], RUN['base_sms32_tok4096']
f, axs = viz.fig(9.4, 3.9, ncols=2, sharey=True)
for ax, c, t in zip(axs, (f16, f32), ('(a) 4096 tokens, 16 SMs', '(b) 4096 tokens, 32 SMs')):
    scatter_points(ax, c, color_by_receiver=True)
    diag(ax, c['smp']['L'].min(), c['smp']['L'].max()); ax.set_title(t); ax.set_xlabel('receiver lateness L (µs)')
axs[0].set_ylabel('one-way time (µs)'); axs[0].set_ylim(0, None)
axs[0].legend(fontsize=8, loc='upper left', markerscale=1.5)
fig_t3 = viz.to_svg(f)
inc = RUN['incast4_sms16_tok4096']
f, ax = viz.fig(6.4, 3.9)
scatter_points(ax, inc, color_by_receiver=True)
diag(ax, inc['smp']['L'].min(), inc['smp']['L'].max()); ax.set_ylim(0, None)
ax.set_xlabel('receiver lateness L (µs)'); ax.set_ylabel('one-way time (µs)'); ax.set_title('Incast run, 4096 tokens, 16 SMs')
ax.legend(fontsize=8, loc='upper left', markerscale=1.5)
fig_t4 = viz.to_svg(f)
inc_into0 = inc['smp']['d'] == 0
inc_e = early(inc)

# =====================================================================================================
# Test 5: relocated receive array
# =====================================================================================================
f, axs = viz.fig(9.4, 3.5, ncols=2, sharey=True)
for ax, sms in zip(axs, (16, 32)):
    for n, col, lab in [(f'base_sms{sms}_tok4096', PALETTE[0], 'normal address'), (f'reloc4M_sms{sms}_tok4096', PALETTE[1], '+4 MiB'), (f'reloc4M64_sms{sms}_tok4096', PALETTE[2], '+4 MiB + 64 B')]:
        c = RUN[n]; v = np.sort(c['smp']['ow'][early(c)])
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=col, lw=1.6, label=lab)
    ax.set_title(f'({"a" if sms == 16 else "b"}) 4096 tokens, {sms} SMs'); ax.set_xlabel('one-way time (µs), receiver already polling')
    ax.set_xlim(0, None)
axs[0].set_ylabel('fraction of samples ≤ x'); axs[0].legend(fontsize=8, loc='lower right')
fig_t5 = viz.to_svg(f)

# =====================================================================================================
# Test 6: SM 0's wait for all counts
# =====================================================================================================
GROUPS = [('64 and 256 tokens', ['base_sms16_tok64', 'base_sms16_tok256'], PALETTE[2]),
          ('4096 tokens (normal and relocated array)', ['base_sms16_tok4096', 'base_sms32_tok4096', 'reloc4M_sms16_tok4096', 'reloc4M64_sms16_tok4096', 'reloc4M_sms32_tok4096', 'reloc4M64_sms32_tok4096'], PALETTE[0]),
          ('incast', ['incast4_sms16_tok4096'], PALETTE[1])]
f, ax = viz.fig(7.4, 4.0)
allx = []; ally = []
for lab, names, col in GROUPS:
    xs = [x['late_peer_us'] for n in names for x in RUN[n]['ranks']]; ys = [x['wait_us'] for n in names for x in RUN[n]['ranks']]
    ax.scatter(xs, ys, s=16, color=col, alpha=0.65, linewidths=0, label=lab); allx += xs; ally += ys
xx = np.linspace(min(allx), max(allx), 50); ax.plot(xx, np.maximum(xx, 0), color=INK, lw=0.9, ls='--')
ax.set_xlabel('latest peer’s poll start − own poll start (µs)'); ax.set_ylabel('own wait, poll start → F done (µs)')
ax.set_title('SM 0 wait for all counts, one point per GPU and repeat'); ax.legend(fontsize=8, loc='upper left')
fig_t6 = viz.to_svg(f)
t6_rows = []
for n, lab in RUNS:
    rs = RUN[n]['ranks']; w = [x['wait_us'] for x in rs]; lp = [max(x['late_peer_us'], 0) for x in rs]; rest = [a_ - b for a_, b in zip(w, lp)]
    t6_rows.append([lab, f'{RUN[n]["t_us"]:.0f}', f'{statistics.median(w):.1f}', f'{max(w):.1f}', f'{statistics.median(lp):.1f}', f'{statistics.median(rest):.1f}', f'{min(rest):.1f} – {max(rest):.1f}',
                    f'{statistics.median(x["CE_us"] for x in rs):.1f}', f'{statistics.median(x["FH_us"] for x in rs):.2f}'])
rest_all = {n: [x['wait_us'] - max(x['late_peer_us'], 0) for x in RUN[n]['ranks']] for n in RUN}

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
bg_svg = f'''<svg viewBox="0 0 880 350" role="img" aria-label="Timeline of SM 0 on two GPUs during the notify part of dispatch: counting, sending 260 count stores, polling the receive array, writing the host mailbox; dispatch warps send token data at the same time">
<defs><marker id="bga" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-warn"/></marker></defs>
<text x="20" y="24" class="head">Sending GPU (for example {G(0)}), SM 0</text>
<rect x="20" y="36" width="250" height="40" rx="6" class="box"/><text x="145" y="54" text-anchor="middle">C · count tokens</text><text x="145" y="69" text-anchor="middle" class="small">all SMs add partial counts; SM 0 waits for all</text>
<rect x="280" y="36" width="120" height="40" rx="6" class="box-warn"/><text x="340" y="54" text-anchor="middle">E · send counts</text><text x="340" y="69" text-anchor="middle" class="small">260 stores of 8 B</text>
<rect x="410" y="36" width="250" height="40" rx="6" class="box-acc"/><text x="535" y="54" text-anchor="middle">F · poll own receive array</text><text x="535" y="69" text-anchor="middle" class="small">until every peer's counts are there</text>
<rect x="670" y="36" width="190" height="40" rx="6" class="box"/><text x="765" y="54" text-anchor="middle">H · counts for the CPU</text><text x="765" y="69" text-anchor="middle" class="small">sum, write host mailbox</text>
<rect x="20" y="104" width="840" height="22" rx="4" class="box-type"/><text x="400" y="119" class="small">meanwhile, on every SM: 15 dispatch warps copy tokens (about 14 KB each)</text>
<text x="20" y="190" class="head">Receiving GPU (for example {G(1)}), SM 0</text>
<rect x="20" y="202" width="330" height="40" rx="6" class="box"/><text x="185" y="220" text-anchor="middle">C · count tokens</text><text x="185" y="235" text-anchor="middle" class="small">may finish later than on the sender</text>
<rect x="360" y="202" width="110" height="40" rx="6" class="box-warn"/><text x="415" y="220" text-anchor="middle">E · send</text><text x="415" y="235" text-anchor="middle" class="small">its own counts</text>
<rect x="480" y="202" width="200" height="40" rx="6" class="box-acc"/><text x="580" y="220" text-anchor="middle">F · poll</text><text x="580" y="235" text-anchor="middle" class="small">slot t, then t+128, then t+256</text>
<rect x="690" y="202" width="170" height="40" rx="6" class="box"/><text x="775" y="220" text-anchor="middle">H</text>
<path d="M340 78 C360 140 470 150 520 198" class="ln-warn" marker-end="url(#bga)"/><text x="440" y="140" class="small">one count store crosses NVLink</text>
<circle cx="340" cy="78" r="5" class="fill-warn"/><text x="350" y="96" class="mono">SEND</text>
<circle cx="480" cy="202" r="5" class="fill-ok"/><text x="474" y="262" text-anchor="end" class="mono">P = poll start</text>
<circle cx="560" cy="202" r="5" class="fill-bad"/><text x="556" y="262" class="mono">RECV</text>
<text x="20" y="298" class="small">SEND: clock right after the store instruction (on the sender).</text>
<text x="20" y="314" class="small">P: clock right before SM 0 starts polling (on the receiver). RECV: clock when a polling thread first sees its slot filled (on the receiver).</text>
<text x="20" y="330" class="small">Each GPU plays both roles at once: it sends its counts to the three others and waits for theirs.</text>
</svg>'''

meas_svg = '''<svg viewBox="0 0 880 300" role="img" aria-label="Two situations. Left: the receiver is already polling when the store is sent; the one-way time is the travel time plus at most one check. Right: the receiver starts polling after the store has arrived; the one-way time is the receiver's lateness plus the first check">
<defs><marker id="ma" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-warn"/></marker></defs>
<text x="20" y="22" class="head">(a) Receiver already polling (L &lt; 0)</text><text x="460" y="22" class="head">(b) Receiver starts polling late (L &gt; 0)</text>
<g transform="translate(20,40)">
<text x="0" y="24" class="small">sender</text><line x1="60" y1="20" x2="400" y2="20" class="ln"/>
<text x="0" y="124" class="small">receiver</text><line x1="60" y1="120" x2="400" y2="120" class="ln"/>
<rect x="120" y="108" width="280" height="24" rx="4" class="box-acc"/><text x="260" y="148" text-anchor="middle" class="small">polling (one check after another)</text>
<circle cx="180" cy="20" r="5" class="fill-warn"/><text x="180" y="10" text-anchor="middle" class="mono">SEND</text>
<circle cx="120" cy="120" r="5" class="fill-ok"/><text x="120" y="170" text-anchor="middle" class="mono">P</text>
<path d="M184 24 L292 114" class="ln-warn" marker-end="url(#ma)"/><text x="250" y="60" class="small">travel</text>
<circle cx="310" cy="120" r="5" class="fill-bad"/><text x="318" y="170" text-anchor="middle" class="mono">RECV</text>
<path d="M180 190 L310 190" class="ln"/><path d="M180 184 L180 196 M310 184 L310 196" class="ln"/><text x="245" y="208" text-anchor="middle" class="small">one-way = travel + at most one check</text>
<path d="M120 228 L180 228" class="ln-mut"/><text x="150" y="244" text-anchor="middle" class="small">L &lt; 0</text>
</g>
<g transform="translate(460,40)">
<text x="0" y="24" class="small">sender</text><line x1="60" y1="20" x2="400" y2="20" class="ln"/>
<text x="0" y="124" class="small">receiver</text><line x1="60" y1="120" x2="400" y2="120" class="ln"/>
<rect x="60" y="108" width="190" height="24" rx="4" class="box"/><text x="155" y="124" text-anchor="middle" class="small">still counting (phase C)</text>
<circle cx="90" cy="20" r="5" class="fill-warn"/><text x="90" y="10" text-anchor="middle" class="mono">SEND</text>
<path d="M94 24 L150 104" class="ln-warn" marker-end="url(#ma)"/><text x="130" y="56" class="small">arrives early</text>
<circle cx="260" cy="120" r="5" class="fill-ok"/><text x="260" y="170" text-anchor="middle" class="mono">P</text>
<circle cx="300" cy="120" r="5" class="fill-bad"/><text x="308" y="170" text-anchor="middle" class="mono">RECV</text>
<path d="M90 190 L300 190" class="ln"/><path d="M90 184 L90 196 M300 184 L300 196" class="ln"/><text x="195" y="208" text-anchor="middle" class="small">one-way = L + first check</text>
<path d="M90 228 L260 228" class="ln-mut"/><text x="175" y="244" text-anchor="middle" class="small">L &gt; 0: the receiver's lateness</text>
<path d="M260 262 L300 262" class="ln-mut"/><text x="280" y="278" text-anchor="middle" class="small">W</text>
</g>
</svg>'''

cal_svg = f'''<svg viewBox="0 0 880 210" role="img" aria-label="Clock calibration by ping-pong: GPU a writes k into GPU b's memory and reads its clock; b sees it, reads its clock, writes back and reads its clock; a sees the reply and reads its clock. Four clock readings give the offset">
<defs><marker id="ca" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="44" class="head">GPU a, one thread</text><text x="20" y="144" class="head">GPU b, one thread</text>
<line x1="170" y1="40" x2="860" y2="40" class="ln-mut"/><line x1="170" y1="140" x2="860" y2="140" class="ln-mut"/>
<circle cx="220" cy="40" r="6" class="fill-ok"/><text x="220" y="26" text-anchor="middle" class="mono">a1</text><text x="240" y="26" class="small">read clock, write k into b</text>
<path d="M226 46 L410 134" class="ln-acc" marker-end="url(#ca)"/>
<circle cx="420" cy="140" r="6" class="fill-warn"/><text x="408" y="164" text-anchor="middle" class="mono">b1</text><text x="350" y="182" class="small">loop sees k, read clock</text>
<circle cx="470" cy="140" r="6" class="fill-warn"/><text x="482" y="164" text-anchor="middle" class="mono">b2</text><text x="470" y="198" class="small">write k into a, read clock</text>
<path d="M476 134 L660 46" class="ln-acc" marker-end="url(#ca)"/>
<circle cx="670" cy="40" r="6" class="fill-ok"/><text x="670" y="26" text-anchor="middle" class="mono">a2</text><text x="690" y="26" class="small">loop sees k, read clock</text>
<text x="560" y="110" class="small">offset(a→b) = ((b1 − a1) − (a2 − b2)) / 2</text><text x="560" y="126" class="small">round trip = a2 − a1</text>
</svg>'''

pred3_svg = '''<svg viewBox="0 0 880 250" role="img" aria-label="Two predictions for the scatter of one-way time against receiver lateness. Hypothesis A, stores wait behind data: high points also at negative lateness. Hypothesis B, the receiver is late: points follow the diagonal for positive lateness and stay low for negative lateness">
<text x="20" y="20" class="head">Hypothesis A: the count store waits behind data</text><text x="20" y="36" class="small">(in the sender's queue or on the link)</text>
<text x="460" y="20" class="head">Hypothesis B: the receiver starts polling late</text><text x="460" y="36" class="small">(the store has already arrived)</text>
<g transform="translate(40,50)">
<path d="M0 0 L0 160 L380 160" class="ln"/><text x="-6" y="10" class="small" text-anchor="end">y</text><text x="380" y="178" class="small" text-anchor="end">L →</text>
<path d="M150 0 L150 160" class="ln-mut"/><text x="150" y="178" class="small" text-anchor="middle">0</text>
<path d="M150 160 L310 0" class="ln-mut"/><text x="300" y="20" class="small">y = L</text>
<circle cx="40" cy="40" r="4" class="fill-warn"/><circle cx="70" cy="30" r="4" class="fill-warn"/><circle cx="100" cy="55" r="4" class="fill-warn"/><circle cx="120" cy="140" r="4" class="fill-warn"/><circle cx="60" cy="145" r="4" class="fill-warn"/>
<circle cx="200" cy="35" r="4" class="fill-warn"/><circle cx="240" cy="50" r="4" class="fill-warn"/><circle cx="210" cy="140" r="4" class="fill-warn"/>
<text x="10" y="80" class="small">large values</text><text x="10" y="94" class="small">also where L &lt; 0</text>
</g>
<g transform="translate(480,50)">
<path d="M0 0 L0 160 L380 160" class="ln"/><text x="-6" y="10" class="small" text-anchor="end">y</text><text x="380" y="178" class="small" text-anchor="end">L →</text>
<path d="M150 0 L150 160" class="ln-mut"/><text x="150" y="178" class="small" text-anchor="middle">0</text>
<path d="M150 160 L310 0" class="ln-mut"/>
<circle cx="40" cy="146" r="4" class="fill-acc"/><circle cx="80" cy="142" r="4" class="fill-acc"/><circle cx="120" cy="148" r="4" class="fill-acc"/>
<circle cx="200" cy="105" r="4" class="fill-acc"/><circle cx="240" cy="66" r="4" class="fill-acc"/><circle cx="285" cy="20" r="4" class="fill-acc"/>
<text x="10" y="128" class="small">small where L &lt; 0</text><text x="200" y="140" class="small">on y ≈ L + first check</text>
</g>
<text x="20" y="242" class="small">y = measured one-way time, L = how much later the receiver started polling than the sender sent. The measured scatter is in Figure 7.</text>
</svg>'''

# =====================================================================================================
# Source-code pointers (line numbers resolved when the report is built)
# =====================================================================================================
E4D = 'experiments/observability-exploration/h100x4/E4-control-behind-data/'
CM = 'experiments/observability-exploration/h100x4/common/'
DE = 'deep_ep/include/deep_ep/'
S4 = lambda pat, lab='': report.src(E4D + 'e4_analyze.py', pat, lab)
SW = lambda pat, lab='': report.src(E4D + 'e4_sweep.py', pat, lab)
PT = lambda pat, lab='': report.src(CM + 'apply_trace_patch.py', pat, lab)
RD = lambda pat, lab='': report.src(CM + 'run_dispatch.py', pat, lab)
CS = lambda pat, lab='': report.src(CM + 'clocksync.py', pat, lab)
DS = lambda pat, lab='': report.src(DE + 'impls/ep/dispatch.cuh', pat, lab)
STAMPS = (('stamp SEND after each count store', PT('if (tr_on) TR[trace::kSend + i * 0 + rank_idx] = trace::now();') + ' (rank count), ' + PT('if (tr_on) TR[trace::kSend + kNumRanks + i] = trace::now();') + ' (expert count)'),
          ('stamp P (poll start) and RECV (slot first seen filled)', PT('if (tr_on and thread_idx == 0) TR[trace::kSM + 5] = trace::now();') + ', ' + PT('if (tr_on) TR[trace::kRecv + i] = trace::now();')))
SRC = {
 'setup': report.source_box([
    ('the sweep: list of runs, patch flags, 8 traced repeats per run', SW('plan = [') + ', ' + SW("'--repeats', '8'")),
    ('insert the probes into the dispatch kernel', PT('def main():')),
    ('one run: warm-up, Kineto timing, traced repeats', RD('def worker(') + ', warm-up ' + RD('# warm-up (JIT compile + first-touch)') + ', Kineto ' + RD("t_off = bench_kineto(") + ', repeats ' + RD('for r in range(args.repeats):')),
    ('trace layout (SEND, RECV and SM stamp regions)', report.src(CM + 'trace_layout.py', 'HDR, SM, SEND, RECV, WARP')),
    STAMPS[0], STAMPS[1],
    ('read a run; one-way, L and W per sample', S4('def load_run(') + ', ' + S4("smp['ow'].append(")),
    ('build this page', S4('html = report' + '.page(')),
 ]),
 't1': report.source_box([
    ('calibration before and after every traced dispatch', RD('c0 = cs.measure()') + ', ' + RD('c1 = cs.measure()')),
    ('the ping-pong for each ordered pair, 400 rounds, first 50 dropped', CS('def measure(self, iters=400):') + ', ' + CS("rec_ns.cpu().view(-1, 2)[50:]")),
    ('offset and round trip formula (integer ns)', CS('off = ((rb[:, 0] - ra[:, 0]) - (ra[:, 1] - rb[:, 1])) // 2')),
    ('the ping-pong kernel (one thread per GPU)', report.src('experiments/observability-exploration/h100x4/E1-bulk-store-completion/e1_bulk.cu', '__global__ void pingpong_kernel(')),
    ('mean of the two offsets used for each repeat', S4('off = {k: (cb[k] + ca[k]) / 2 for k in cb}')),
    ('table, drift fit and Figure 4', S4('# Test 1: clock calibration')),
 ]),
 't2': report.source_box([
    ('the count stores in DeepEP (phase E)', DS('// Issue scaleup rank count writes to peers')),
    ('one count store = one 8-byte st.relaxed.sys through a peer pointer', report.src(DE + 'comm/handle.cuh', 'ptx::st_relaxed_sys(dst_ptr, value);')),
    ('the polling loop (phase F)', DS('// Wait for rank and expert count')),
    STAMPS[0], STAMPS[1],
    ('runs with 64 and 256 tokens', SW("('base', [], [(16, 64), (16, 256), (16, 4096), (32, 4096)])")),
    ('samples used: first slot of each polling thread only', S4('if slot >= 128: break')),
    ('table and Figure 5', S4('# Test 2: quiet') + ', ' + S4('def stats_row(')),
 ]),
 't3': report.source_box([
    STAMPS[0], STAMPS[1],
    ('stamps for the counting phase (opening barrier release, C done on every SM)', PT('if (tr_on and thread_idx == 0) TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + PT('if (tr_on and thread_idx == 0) TR[trace::kSM + sm_idx * 32 + 3] = trace::now();')),
    ('runs with 4096 tokens at 16 and 32 SMs', SW("('base', [], [(16, 64), (16, 256), (16, 4096), (32, 4096)])")),
    ('lateness L and wait W per sample', S4("smp['L'].append(") + ', ' + S4("smp['W'].append(")),
    ('per-GPU table and Figure 7', S4('def per_gpu_rows(') + ', ' + S4('# Tests 3 and 4: per-receiver tables')),
 ]),
 't4': report.source_box([
    ('incast run: routing ratio 4, normal kernel', SW("('incast4', ['--ratio-run'], [(16, 4096)])") + ', ' + SW("extra = ['--ratio', '4', '--precise', '1']")),
    ('routing generator (DeepEP)', report.src('deep_ep/utils/gate.py', 'def get_precise_unbalanced_scores(')),
    STAMPS[0], STAMPS[1],
    ('table and Figure 8', S4('inc = RUN[\'incast4_sms16_tok4096\']')),
 ]),
 't5': report.source_box([
    ('patch option that moves the receive array', PT('#define RECV_COUNT_PTR() (reinterpret_cast')),
    ('runs with +4 MiB and +4 MiB + 64 B', SW("('reloc4M', ['--relocate-recv', str(4 << 20)]") + ', ' + SW("('reloc4M64', ['--relocate-recv'")),
    ('Figure 9 (receiver-already-polling samples only)', S4('# Test 5: relocated receive array')),
 ]),
 't6': report.source_box([
    ('stamps P (poll start) and F done on SM 0', PT('if (tr_on and thread_idx == 0) TR[trace::kSM + 5] = trace::now();') + ', ' + PT('if (tr_on and thread_idx == 0) TR[trace::kSM + 6] = trace::now();')),
    ('latest peer poll start, on the waiting GPU\'s clock', S4('latest_peer = max(')),
    ('table and Figure 10', S4('# Test 6: SM 0')),
 ]),
 'deepep': report.source_box([
    ('notify warps per SM (4) and dispatch warps (the rest of 32, limited by shared memory)', report.src('csrc/kernels/ep/dispatch.hpp', 'constexpr int kNumNotifyWarps = 4;') + ', ' + report.src('csrc/kernels/ep/dispatch.hpp', 'num_dispatch_warps = std::min<int>(')),
    ('phase C: count tokens, grid reduction, SM 0 waits for all SMs', DS('// Do full-grid reduction') + ', ' + DS("// Reduce all SM's count")),
    ('phase E: count stores to every GPU', DS('// Issue scaleup rank count writes to peers')),
    ('phase F: poll the receive array', DS('// Wait for rank and expert count') + ', start clock of the timeout ' + DS('const auto start_clock = clock64();')),
    ('phase H: counts for the CPU', DS('// Write host workspace')),
    ('dispatch warps run at the same time on every SM', DS('// Iterate all tokens')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
x64, x256, x16, x32, xi = ST['base_sms16_tok64'], ST['base_sms16_tok256'], ST['base_sms16_tok4096'], ST['base_sms32_tok4096'], ST['incast4_sms16_tok4096']
ovh = [v for n in RUN for v in RUN[n]['ovh']]
ovh64 = RUN['base_sms16_tok64']['ovh']; ovh4k = [v for n in RUN if 'tok4096' in n for v in RUN[n]['ovh']]
f16_rel = {r: statistics.median(f16['poll_rel'][r]) for r in range(NR)}
late16 = max(f16_rel, key=f16_rel.get)
inc_rel = {r: statistics.median(inc['poll_rel'][r]) for r in range(NR)}
inc_cnt = {r: statistics.median(x['count_us'] for x in inc['ranks'] if x['r'] == r) for r in range(NR)}
f16_cnt = {r: statistics.median(x['count_us'] for x in f16['ranks'] if x['r'] == r) for r in range(NR)}
e_inc0 = inc['smp']['ow'][inc_e & inc_into0]
q_into0 = q64['smp']['ow'][q64['smp']['d'] == 0]
reloc_cmp = {sms: [(n, ST[n]['e50'], ST[n]['erep']) for n in (f'base_sms{sms}_tok4096', f'reloc4M_sms{sms}_tok4096', f'reloc4M64_sms{sms}_tok4096')] for sms in (16, 32)}
w_quiet = statistics.median(x['wait_us'] for n in ('base_sms16_tok64',) for x in RUN[n]['ranks'])
w_full = statistics.median(x['wait_us'] for x in f16['ranks']); w_inc = statistics.median(x['wait_us'] for x in inc['ranks'])
rest_quiet = statistics.median(rest_all['base_sms16_tok64']); rest_full = statistics.median(rest_all['base_sms16_tok4096']); rest_inc = statistics.median(rest_all['incast4_sms16_tok4096'])
lp_full = statistics.median(max(x['late_peer_us'], 0) for x in f16['ranks']); lp_inc = statistics.median(max(x['late_peer_us'], 0) for x in inc['ranks'])
dmax = max(diffs); dmed = statistics.median(diffs)
inc_dst = RUN['incast4_sms16_tok4096']['dst'][1]
drift_us_s = drift_fit[1][0] / 1e3                      # ns per s -> µs per s

body = f'''
<div class="callout"><b>How to read this report.</b> E4 is <b>six separate tests</b> on the small "count" messages that DeepEP's dispatch kernel sends between GPUs. Test 1 checks the clocks, because every other test compares a clock reading on one GPU with a clock reading on another GPU. Each test has its own section with the same parts: question, source code, steps, what one number means, results, reasoning, conclusion and limits. A test's section uses only that test's numbers. Section 9 is the only place where results from different tests meet; there every number names the test it comes from.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · clock calibration</td><td>Can a clock reading on one GPU be compared with a clock reading on another GPU?</td><td>Yes, if the offset between the clocks is measured right before and right after each dispatch. The offsets drift by up to {max(abs(drift_fit[b][0]) for b in (1, 2, 3)) / 1e3:.1f} µs per second, so an offset from an earlier run is wrong by milliseconds.</td></tr>
<tr><td>2 · little data traffic</td><td>How long does one count store take from the sending GPU until the receiver sees it, when little token data is moving?</td><td>Median {x64['p50']:.2f} µs (64 tokens) and {x256['p50']:.2f} µs (256 tokens); p99 below {max(x64['p99'], x256['p99']):.1f} µs.</td></tr>
<tr><td>3 · full data traffic</td><td>With 4096 tokens moving at the same time, are count stores delayed?</td><td>The p99 rises to {x16['p99']:.0f} µs, but these large values are not travel time. They appear only when the receiving GPU started polling late. When the receiver was already polling, the median was {x16['e50']:.2f} µs (16 SMs) and {x32['e50']:.2f} µs (32 SMs).</td></tr>
<tr><td>4 · incast</td><td>When every GPU sends most tokens to {G(0)}, are count stores delayed?</td><td>Values up to {xi['mx']:.0f} µs, again caused by late receivers. Stores into {G(0)}, which was already polling, took a median of {pc(e_inc0, 50):.2f} µs.</td></tr>
<tr><td>5 · other address</td><td>Does moving the receive array to another address change the time?</td><td>No change larger than the spread between repeats, for the two offsets tried.</td></tr>
<tr><td>6 · wait for all counts</td><td>How long does SM 0 wait for all peers' counts, and what sets this time?</td><td>{w_quiet:.1f} µs (64 tokens) to {w_inc:.0f} µs (incast), median. The wait follows how late the last peer started its own polling, plus about {min(rest_quiet, rest_full):.0f}–{max(rest_quiet, rest_full, rest_inc):.0f} µs.</td></tr>
</tbody></table>

<h2>1. Background: the count exchange inside dispatch</h2>
<p><b>Dispatch.</b> In expert parallelism, each GPU holds some "experts". Every token chooses 8 experts. DeepEP's dispatch kernel sends every token to the GPUs that hold its experts. Here, four GPUs ({', '.join(G(r) for r in range(NR))}) each run one process. Each GPU holds 64 of the 256 experts.</p>
<p><b>SM and warp.</b> A GPU has 132 SMs ("streaming multiprocessors"). Each SM runs groups of 32 threads called warps. The dispatch kernel uses 16 or 32 SMs. On each SM, 4 warps are <b>notify warps</b> and 15 warps are <b>dispatch warps</b>.</p>
<p><b>Count.</b> Before a GPU can receive tokens into its output buffer, it must know how many tokens will come. So every GPU sends counts to every GPU: one <b>rank count</b> ("I send you n tokens") and 64 <b>expert counts</b> ("n of them are for your expert e"). That is 4 + 256 = 260 counts per GPU. 65 of them go to the GPU's own memory and 195 go over NVLink to the three other GPUs.</p>
<p><b>The phases on SM 0.</b> The notify warps work in phases. This report uses the names of the trace stamps:</p>
<ul>
<li><b>C · count.</b> On every SM, the 4 notify warps count tokens per GPU and per expert, then add their partial counts to one shared array. SM 0 waits until all SMs have added theirs.</li>
<li><b>E · send counts.</b> The 128 notify threads of SM 0 store the 260 counts into the <b>receive arrays</b> of the GPUs. One count is one 8-byte store instruction (<code>st.relaxed.sys</code>) through a pointer into the other GPU's memory. The sender stores the count in a coded form that is never 0.</li>
<li><b>F · poll.</b> The receive array starts at 0. Thread t of SM 0 reads slot t in a loop until it is no longer 0 ("polling"). Then it reads slot t + 128, then t + 256. Phase F ends when all 260 slots are filled.</li>
<li><b>H · counts for the CPU.</b> SM 0 sums the counts and writes them where the CPU can read them. The CPU needs them to size the output.</li>
</ul>
<p>While this happens, the 15 dispatch warps on every SM already copy tokens (about 14 KB each) to the other GPUs. So the count stores travel while token data is moving.</p>
{report.figure(bg_svg, 'Figure 1. The count exchange on SM 0 of two GPUs. Every GPU is a sender and a receiver at the same time. The three stamps SEND, P and RECV are used by Tests 2–6.')}
<p><b>The question of E4.</b> How long does one count store take from SEND until the receiver sees it (RECV)? Does the token data delay it? And what decides how long SM 0 waits in phase F? This matters because every GPU's output size, and the CPU, wait for phase F. It also matters for observing DeepEP: E4 is the first experiment that compares clock readings taken on two different GPUs.</p>

<h2>2. Setup shared by all six tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> 4 × NVIDIA H100 80 GB (host GPUs 4–7), connected by NVLink through NVSwitch. One process per GPU; process rank r runs on GPU 4 + r.</li>
<li><b>Kernel.</b> DeepEP's own dispatch kernel, with probes added by <code>common/apply_trace_patch.py</code>. A probe reads the GPU's nanosecond timer (<code>%globaltimer</code>, steps of 32 ns) and writes it to a trace buffer. The kernel logic is unchanged. With the probes on, the kernel took {min(ovh):+.1f} % to {max(ovh):+.1f} % longer than with the probes off (Kineto, 20 dispatches each; {min(ovh64):+.1f} % to {max(ovh64):+.1f} % at 64 tokens, {min(ovh4k):+.1f} % to {max(ovh4k):+.1f} % at 4096 tokens).</li>
<li><b>Tokens and routing.</b> Each GPU dispatches T tokens of 7168 BF16 values, top-8 of 256 experts, made by DeepEP's own test generator (<code>get_precise_unbalanced_scores</code>). With ratio 1 each token goes to {RUN['base_sms16_tok4096']['k_mean']:.2f} GPUs on average. With ratio 4 ("incast") each token goes to exactly one GPU, and each GPU sends {inc_dst[0]:,} of its 4,096 tokens to {G(0)} and {inc_dst[1]:,} to each other GPU.</li>
</ul>
<h3>2.1 Steps of one run</h3>
<ol>
<li><code>e4_sweep.py</code> writes the probe version of the kernel (and, for Test 5, moves the receive array), then starts <code>common/run_dispatch.py</code> with one process per GPU.</li>
<li>Three warm-up dispatches (compile, first touch of memory).</li>
<li>20 dispatches with probes off and 20 with probes on, timed by the Kineto profiler. "Kernel µs" in the tables is the mean over the 4 GPUs of the probes-off time.</li>
<li>8 traced repeats. Each repeat: measure the clock offsets of all GPU pairs (Test 1), clear the trace, barrier, one dispatch with probes on, copy the trace to the host, measure the clock offsets again.</li>
<li>Save everything to one <code>.pt</code> file in <code>results/</code>. This page is built from those files by <code>e4_analyze.py</code>. No repeat is dropped.</li>
</ol>
<h3>2.2 The nine runs</h3>
{report.table(['run', 'tokens per GPU', 'SMs', 'routing', 'receive array', 'used in', 'kernel µs', 'recorded'],
    [[LAB[n], f'{RUN[n]["args"]["num_tokens"]:,}', RUN[n]['S'], f'ratio {RUN[n]["args"]["ratio"]:.0f}', ('+4 MiB + 64 B' if 'reloc4M64' in n else '+4 MiB' if 'reloc4M' in n else 'normal'),
      ('Tests 1, 2, 6' if 'tok64' in n or 'tok256' in n else 'Tests 1, 4, 6' if 'incast' in n else 'Tests 1, 5, 6' if 'reloc' in n else 'Tests 1, 3, 5, 6'), f'{RUN[n]["t_us"]:.0f}', RUN[n]['time'][11:]] for n, _ in RUNS], num_cols=(1, 2, 6))}
<p class="small">All runs were recorded on {RUN['base_sms16_tok64']['time'][:10]}. <code>logs/sweep.log</code> holds the console output that matches these files. <code>logs/sweep2.log</code> holds the output of another run of seven of the configurations; its kernel times differ by up to 0.5 µs and its traces are not in <code>results/</code>.</p>
<h3>2.3 The three stamps and what they measure</h3>
<ul>
<li><b>SEND</b>: on the sending GPU, the thread that stores a count reads the clock right after the store instruction.</li>
<li><b>P</b> (poll start): on the receiving GPU, thread 0 of SM 0 reads the clock right before the polling loop starts. All 128 polling threads start at this moment.</li>
<li><b>RECV</b>: on the receiving GPU, the polling thread reads the clock in the first loop pass that finds its slot filled.</li>
</ul>
<p>From these, for every count store from GPU s to GPU d:</p>
<ul>
<li><b>one-way time</b> = RECV − SEND − offset(s→d). The offset converts the receiver's clock to the sender's clock (Test 1).</li>
<li><b>receiver lateness L</b> = P − SEND − offset(s→d). It says how much later the receiver started polling than the sender sent the count. L &lt; 0 means the receiver was already polling.</li>
<li><b>receiver wait W</b> = RECV − P. Both stamps are on the receiver, so W needs no offset.</li>
<li>So <b>one-way = L + W</b>.</li>
</ul>
{report.figure(meas_svg, 'Figure 2. What the one-way time contains. (a) The receiver is already polling: the one-way time is the travel time plus at most one check of the slot. (b) The receiver starts polling after the count has arrived: the one-way time is the lateness L plus the first check. Then it says nothing about the travel time, except that the travel time is not larger.')}
<p>The one-way time is always an <b>upper bound</b> on the travel time. It is close to the travel time only in case (a). That is why every test reports the samples with L &lt; 0 ("receiver already polling") separately.</p>
<p><b>Which stores are used.</b> Only the first slot each polling thread checks (slots 0–127). Later slots are checked only after the earlier slot was filled, so their RECV stamp can be late for a reason unrelated to the store. Slots 0–3 hold the rank counts of the four senders. Slots 4–67 hold {G(0)}'s expert counts. Slots 68–127 hold 60 of {G(1)}'s 64 expert counts. So per dispatch: {G(0)} and {G(1)} each contribute 65 and 61 stores to every other GPU, while {G(2)} and {G(3)} contribute only their one rank count to each. Per run (8 repeats) this gives 3,072 samples; a pair with {G(2)} or {G(3)} as sender has only 8.</p>

<h2>3. Test 1 · Can clock readings on two GPUs be compared?</h2>
{SRC['t1']}
<p>Each GPU's <code>%globaltimer</code> counts nanoseconds from its own starting point. Here the timers of different GPUs differ by up to {max(abs(v) for _, o in allcal for v in o.values()) / 1e9:.1f} seconds. Tests 2–6 need the difference, the <b>offset</b>, to within a fraction of a microsecond.</p>
<h3>Steps</h3>
{report.figure(cal_svg, 'Figure 3. One ping-pong round between GPU a and GPU b. Each side waits by reading its own memory in a loop.')}
<ol>
<li>Before each traced dispatch, for each of the 12 ordered GPU pairs (a, b), one thread on a and one thread on b run 400 ping-pong rounds (Figure 3). The other two processes wait at a barrier.</li>
<li>The first 50 rounds are dropped. For each remaining round, compute the offset with the formula in Figure 3. Take the median over the 350 rounds.</li>
<li>After the dispatch and the trace copy, repeat steps 1–2.</li>
<li>For the dispatch, use the mean of the "before" and "after" offsets.</li>
<li>Checks: (a) how much the offset changed from "before" to "after"; (b) the triangle check: for three GPUs a, b, c, offset(a→b) + offset(b→c) should equal offset(a→c); (c) the offset at every calibration of the whole sweep against the host time, with a straight line fitted to it.</li>
</ol>
<h3>What one number means</h3>
<p><b>Offset(a→b)</b> = ((b1 − a1) − (a2 − b2)) / 2 = clock of b − clock of a, if the trip a→b takes as long as the trip b→a. <b>"|after − before| = {dmed:.0f} ns"</b> means: in the time between the two calibrations of one repeat, the offset of one pair changed by {dmed:.0f} ns. <b>Drift rate</b> = slope of the fitted line, in µs of offset change per second.</p>
<h3>Results</h3>
{report.table(['run', 'first calibration', 'time between calibrations, median (ms)', '|after − before|, median (ns)', 'max (ns)', 'triangle error, median (ns)', 'max (ns)', 'round trip, median (ns)'], cal_rows, num_cols=(2, 3, 4, 5, 6, 7))}
{report.figure(fig_cal, f'Figure 4. (a) Offset of {G(1)}, {G(2)} and {G(3)} relative to {G(0)}, minus its first value, at every calibration of the sweep (two per repeat, {len(allcal)} in total over {span_s:.0f} s). (b) For the pair {G(0)}→{G(1)}: how much the offset changed between the two calibrations of a repeat, against the time between them. The dashed line is the drift rate from (a).')}
<h3>Reasoning</h3>
<ol>
<li>Figure 4(a): the offsets change steadily. Fitted drift rates: {', '.join(f'{G(b)} − {G(0)}: {drift_fit[b][0] / 1e3:+.2f} µs/s' for b in (1, 2, 3))}. The scatter around the line: {', '.join(f'{drift_fit[b][1]:.0f} ns' for b in (1, 2, 3))} (standard deviation). For {G(2)} the points deviate more from the line, so its rate changed slightly during the {span_s:.0f} s; the change is still steady on the scale of one repeat (step 2).</li>
<li>Figure 4(b): the change inside one repeat grows with the time between the two calibrations and lies near the line from step 1. So the "before"/"after" difference is real drift, not measurement noise.</li>
<li>Error of the offset used: if the drift is steady, the mean of "before" and "after" is off by at most half their difference. Over all runs, repeats and pairs, half the difference is {dmed / 2:.0f} ns (median) and {dmax / 2:.0f} ns (largest).</li>
<li>An offset measured once per session is not good enough. A separate ping-pong program run earlier on the same GPUs (experiment E1, file <code>E1-bulk-store-completion/results/e1_results.json</code>, at {E1['meta']['time'][11:]}) measured offset({G(0)}→{G(1)}) = {e1_off01 / 1e6:,.3f} ms. The first calibration of this sweep, {e1_gap_s:.0f} s later, measured {first_off01 / 1e6:,.3f} ms: {(first_off01 - e1_off01) / 1e6:.2f} ms more, which is {(first_off01 - e1_off01) / e1_gap_s / 1e3:.2f} µs per second, close to the drift rate in step 1. With the old offset, every {G(0)}→{G(1)} one-way time would be wrong by {(first_off01 - e1_off01) / 1e6:.1f} ms.</li>
<li>The triangle error is at most {max(tri_all)} ns. This shows the 12 offsets of one calibration agree with each other. It cannot show a different error: the formula assumes that a→b and b→a take equal time. If they do not, the offset is wrong by half the difference. The two trips add up to the round trip, so this error is at most half the round trip: {rtt_half:.0f} ns (median round trip {2 * rtt_half:.0f} ns). The triangle check cannot see this error, because it cancels around a triangle when it comes from one GPU's side.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> GPU clocks on this machine drift against each other by up to {max(abs(drift_fit[b][0]) for b in (1, 2, 3)) / 1e3:.1f} µs per second. A ping-pong calibration right before and right after each dispatch gives offsets whose drift error is {dmed / 2:.0f} ns typically and {dmax / 2:.0f} ns at most. A second, unknown error from unequal trip directions can be up to {rtt_half:.0f} ns.</div>
<div class="warnbox"><b>Limits of Test 1.</b> The direction error (up to {rtt_half:.0f} ns) cannot be measured with a ping-pong. It matters for one-way times of 1–3 µs (Tests 2–5), not for the effects of 10 µs and more. The average of the two directions of a GPU pair cancels it; Test 2 uses this. The time between the two calibrations of a repeat (table) contains one whole calibration plus the dispatch and the trace copy, so one calibration takes at most about {min(gaps_ms):.0f} ms.</div>

<h2>4. Test 2 · How long does one count store take when little data is moving?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>Run dispatch with 64 tokens per GPU at 16 SMs (8 traced repeats). With so few tokens, the dispatch warps have little to send.</li>
<li>Run again with 256 tokens per GPU.</li>
<li>For every used count store (section 2.3), compute one-way time, L and W.</li>
<li>Pool all samples of a run (8 repeats, all pairs). Report percentiles. Report the samples with L &lt; 0 separately, and the range of their median over the 8 repeats.</li>
<li>For the 64-token run, also take the median for each (sender, receiver) pair.</li>
</ol>
<h3>What one number means</h3>
<p>"One-way p50 = {x64['p50']:.2f} µs" means: half of the {x64['n']:,} count stores of the 64-token run were seen by the receiver at most {x64['p50']:.2f} µs after the sender's store instruction returned (after converting the receiver's clock with the offset of Test 1's procedure). "Receiver already polling" counts the samples with L &lt; 0.</p>
<h3>Results</h3>
{report.table(ROW_HDR, [row_cells('base_sms16_tok64'), row_cells('base_sms16_tok256')], num_cols=(1, 2, 3, 4, 5, 6, 7, 8, 9))}
{report.figure(fig_t2, 'Figure 5. (a) One point per count store (points on the same 32 ns grid position are drawn once): x = receiver lateness L, y = one-way time. Dashed line: y = L. Points left of the vertical line had the receiver already polling. (b) Median one-way time per (sender, receiver) pair in the 64-token run; n = number of samples.')}
<h3>Reasoning</h3>
<ol>
<li>With little data, L is small: between {q64['smp']['L'].min():.1f} and {q64['smp']['L'].max():.1f} µs (64 tokens). All GPUs reach the polling loop within about a microsecond of each other. So the one-way time here is mostly travel time plus checking, not lateness.</li>
<li>The samples with the receiver already polling give {x64['e50']:.2f} µs (64 tokens) and {x256['e50']:.2f} µs (256 tokens) at the median. The per-repeat medians range over {x64['erep'][0]:.2f}–{x64['erep'][1]:.2f} µs and {x256['erep'][0]:.2f}–{x256['erep'][1]:.2f} µs. The two ranges overlap, so the difference between 64 and 256 tokens is within the repeat-to-repeat spread.</li>
<li>Figure 5(b): stores sent by {G(0)} look about 1 µs faster than stores sent to {G(0)}. The one-way times of the two directions of a pair differ by {min(dirdiff):+.2f} to {max(dirdiff):+.2f} µs. Test 1 allows an offset error of up to {rtt_half:.0f} ns per direction from unequal trip times, which would make one direction look faster and the other slower by the same amount. So this difference may be partly or fully a clock error. The average of the two directions cancels that error: {min(p[0] for p in pairavg):.2f}–{max(p[0] for p in pairavg):.2f} µs over the six GPU pairs. Stores <i>into</i> {G(0)}, from all three senders, took {pc(q_into0, 50):.2f} µs at the median ({len(q_into0)} samples).</li>
<li>The smallest receiver wait W over both runs is {min(x64['Wmin'], x256['Wmin']):.2f} µs. So even when the count is already there, the first check takes about this long after P. It is part of every one-way time.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> With little token data moving, a count store is seen by the receiver {x64['p50']:.2f} µs (64 tokens) or {x256['p50']:.2f} µs (256 tokens) after it is sent (median); 99 % take less than {max(x64['p99'], x256['p99']):.1f} µs. Averaged over the two directions of each GPU pair, which removes the clock-direction error, the median is {min(p[0] for p in pairavg):.2f}–{max(p[0] for p in pairavg):.2f} µs.</div>
<div class="warnbox"><b>Limits of Test 2.</b> The time includes at least {min(x64['Wmin'], x256['Wmin']):.2f} µs of checking on the receiver, so the bare hardware travel time is shorter. Why stores sent by {G(0)} look faster is not explained; it may be the clock-direction error. Pairs with {G(2)} or {G(3)} as sender rest on 8 samples each.</div>

<h2>5. Test 3 · Are count stores delayed when 4096 tokens are moving?</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>Run dispatch with 4096 tokens per GPU at 16 SMs ({f16['nwarps']} dispatch warps per GPU), then at 32 SMs ({f32['nwarps']} dispatch warps). 8 traced repeats each.</li>
<li>Compute one-way time, L and W for every used count store, as in Test 2.</li>
<li>Draw one-way time against L (Figure 7), coloured by the receiving GPU.</li>
<li>For each GPU, compute: the length of its counting phase (from the release of the opening barrier to the moment the last SM added its partial count); how much later its SM 0 started polling than the earliest GPU (on {G(0)}'s clock); the medians of one-way time and W of the stores it received.</li>
</ol>
<h3>What one number means</h3>
<p>One-way time, L and W as in section 2.3. "Poll start after earliest GPU = {f16_rel[late16]:.1f} µs" means: in the median repeat, SM 0 of {G(late16)} started polling {f16_rel[late16]:.1f} µs after the first GPU did. "Counting phase = {f16_cnt[late16]:.1f} µs" means: on {G(late16)}, {f16_cnt[late16]:.1f} µs passed between leaving the opening barrier and the last SM finishing its count (median of 8 repeats).</p>
<h3>Results</h3>
{report.table(ROW_HDR, [row_cells('base_sms16_tok4096'), row_cells('base_sms32_tok4096')], num_cols=(1, 2, 3, 4, 5, 6, 7, 8, 9))}
<p><b>Per receiving GPU, 16 SMs:</b></p>
{report.table(GPU_HDR, per_gpu_rows(f16), num_cols=(1, 2, 3, 4, 5, 6))}
<p><b>Per receiving GPU, 32 SMs:</b></p>
{report.table(GPU_HDR, per_gpu_rows(f32), num_cols=(1, 2, 3, 4, 5, 6))}
<h3>Reasoning</h3>
<p>The p99 of the one-way time is {x16['p99']:.1f} µs (16 SMs). Two explanations are possible, and they predict different shapes in a plot of one-way time against L (Figure 6).</p>
{report.figure(pred3_svg, 'Figure 6. Predictions. A: the stores wait behind token data, so large values appear whether or not the receiver was polling. B: the receiver started polling late, so large values appear only where L &gt; 0, on the line y = L plus the first check.')}
{report.figure(fig_t3, 'Figure 7. One point per count store: x = receiver lateness L, y = one-way time; colour = receiving GPU. Dashed line: y = L. (a) 16 SMs. (b) 32 SMs.')}
<ol>
<li>Figure 7 has the shape of prediction B. The points with large one-way times lie on the dashed line y = L. Points with L &lt; 0 stay low.</li>
<li>In numbers (16 SMs): for samples with L &gt; 0 the median one-way time is {x16['l50']:.2f} µs, but the median W is only {x16['lW50']:.2f} µs ({x16['lW90']:.2f} µs at p90). So the count was already there when the receiver began polling, or arrived during its first checks. For samples with L &lt; 0 the one-way time is {x16['e50']:.2f} µs at the median and {x16['e99']:.2f} µs at p99.</li>
<li>Prediction A would need high points at L &lt; 0. The highest one-way time with L &lt; 0 is {RUN['base_sms16_tok4096']['smp']['ow'][early(f16)].max():.2f} µs (16 SMs) and {RUN['base_sms32_tok4096']['smp']['ow'][early(f32)].max():.2f} µs (32 SMs). So no store was delayed by more than a few microseconds while the receiver was waiting for it.</li>
<li>Which receivers were late? At 16 SMs, {G(late16)} started polling {f16_rel[late16]:.1f} µs after the earliest GPU (median), because its counting phase took {f16_cnt[late16]:.1f} µs instead of {min(f16_cnt.values()):.1f}–{sorted(f16_cnt.values())[-2]:.1f} µs. The large one-way values are the stores into {G(late16)}. At 32 SMs two GPUs are late (table).</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> With 4096 tokens moving, the large one-way values (p99 {x16['p99']:.1f} µs at 16 SMs, {x32['p99']:.1f} µs at 32 SMs) are explained by receiving GPUs that started polling late, because their counting phase took longer. They are not evidence of stores waiting behind token data: for those stores the travel time is only known to be at most the measured value. When the receiver was already polling, a count store took {x16['e50']:.2f} µs (16 SMs) and {x32['e50']:.2f} µs (32 SMs) at the median, and at most {max(RUN['base_sms16_tok4096']['smp']['ow'][early(f16)].max(), RUN['base_sms32_tok4096']['smp']['ow'][early(f32)].max()):.1f} µs.</div>
<div class="warnbox"><b>Limits of Test 3.</b> The samples with L &lt; 0 are not a random choice of stores: they are the stores <i>from</i> late GPUs <i>to</i> early GPUs. The travel time of stores into a late GPU cannot be measured, only bounded. Why {G(late16)}'s counting phase is the longest in every repeat is not known; the counting warps share the SM with 15 dispatch warps, but this test does not show which resource slows them.</div>

<h2>6. Test 4 · Are count stores delayed under incast?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>Run dispatch with 4096 tokens per GPU at 16 SMs, with routing ratio 4: each GPU sends {inc_dst[0]:,} tokens to {G(0)} and {inc_dst[1]:,} to each other GPU. {G(0)} is the "hot" receiver. 8 traced repeats.</li>
<li>Compute one-way time, L and W as in Test 2. Draw one-way time against L, coloured by receiving GPU.</li>
<li>Compute the per-GPU table as in Test 3.</li>
</ol>
<h3>What one number means</h3>
<p>As in Test 3. "Into {G(0)}, receiver already polling, median {pc(e_inc0, 50):.2f} µs" means: of the count stores sent to {G(0)} while its SM 0 was already polling, half were seen within {pc(e_inc0, 50):.2f} µs.</p>
<h3>Results</h3>
{report.table(ROW_HDR, [row_cells('incast4_sms16_tok4096')], num_cols=(1, 2, 3, 4, 5, 6, 7, 8, 9))}
{report.table(GPU_HDR, per_gpu_rows(inc), num_cols=(1, 2, 3, 4, 5, 6))}
{report.figure(fig_t4, 'Figure 8. Incast run. One point per count store: x = receiver lateness L, y = one-way time; colour = receiving GPU. Dashed line: y = L.')}
<h3>Reasoning</h3>
<ol>
<li>The one-way median is {xi['p50']:.1f} µs and the largest value {xi['mx']:.1f} µs. Figure 8 again has the shape of prediction B (Figure 6): the large values lie on y = L, with median W {xi['lW50']:.2f} µs for the samples with L &gt; 0.</li>
<li>{G(0)}, the hot receiver, started polling first. Its counting phase took {inc_cnt[0]:.1f} µs. The other GPUs took {min(inc_cnt[r] for r in (1, 2, 3)):.1f}–{max(inc_cnt[r] for r in (1, 2, 3)):.1f} µs and started polling {min(inc_rel[r] for r in (1, 2, 3)):.0f}–{max(inc_rel[r] for r in (1, 2, 3)):.0f} µs later. So every store into {G(1)}, {G(2)} or {G(3)} shows that GPU's lateness, not travel time.</li>
<li>The samples with the receiver already polling are of two kinds: stores into {G(0)} ({(inc_into0[inc_e]).mean() * 100:.0f} % of them), and stores into {G(2)} and {G(3)}, mostly from {G(1)}, the last GPU to start polling. The stores into {G(0)} took {pc(e_inc0, 50):.2f} µs at the median and {pc(e_inc0, 99):.2f} µs at p99. They reach {G(0)} while three GPUs send most of their tokens to it.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> Under incast, the one-way values of up to {xi['mx']:.0f} µs are again explained by receiver lateness, not by travel: the three GPUs that send most tokens to {G(0)} finish counting {min(inc_rel[r] for r in (1, 2, 3)):.0f}–{max(inc_rel[r] for r in (1, 2, 3)):.0f} µs after {G(0)}. Count stores into the hot receiver {G(0)} took {pc(e_inc0, 50):.2f} µs (median) and {pc(e_inc0, 99):.2f} µs (p99).</div>
<div class="warnbox"><b>Limits of Test 4.</b> One run, 8 repeats. Stores into {G(1)}–{G(3)} can only be bounded. Why the senders' counting phase is slower under incast is not measured here.</div>

<h2>7. Test 5 · Does the address of the receive array change the time?</h2>
{SRC['t5']}
<p>An address may decide which memory partition or which internal path a store takes. If that were true, moving the receive array could change the travel time.</p>
<h3>Steps</h3>
<ol>
<li>Change the kernel so that the receive array lies inside an unused region of DeepEP's buffer (the hybrid-mode signal area), 4 MiB from its start. The same offset is used on every GPU, so the address of the array is still the same on all GPUs, as DeepEP requires.</li>
<li>Run 4096 tokens at 16 SMs and at 32 SMs, 8 traced repeats each.</li>
<li>Repeat with 4 MiB + 64 B.</li>
<li>Compare the one-way times of the samples with L &lt; 0 against the normal-address runs of the same SM count (the runs of Test 3).</li>
</ol>
<h3>What one number means</h3>
<p>As in Test 2. Only samples with the receiver already polling are compared, because the other samples measure lateness, which depends on the counting phase and not on the address.</p>
<h3>Results</h3>
{report.table(ROW_HDR, [row_cells(n) for n in ('base_sms16_tok4096', 'reloc4M_sms16_tok4096', 'reloc4M64_sms16_tok4096', 'base_sms32_tok4096', 'reloc4M_sms32_tok4096', 'reloc4M64_sms32_tok4096')], num_cols=(1, 2, 3, 4, 5, 6, 7, 8, 9))}
{report.figure(fig_t5, 'Figure 9. Cumulative distribution of the one-way time, samples with the receiver already polling only. (a) 16 SMs. (b) 32 SMs. One line per receive-array address.')}
<h3>Reasoning</h3>
<ol>
<li>16 SMs: medians {', '.join(f'{v:.2f} µs' for _, v, _ in reloc_cmp[16])} (normal, +4 MiB, +4 MiB + 64 B). Per-repeat ranges: {', '.join(f'{r[0]:.2f}–{r[1]:.2f}' for _, _, r in reloc_cmp[16])} µs. The ranges overlap.</li>
<li>32 SMs: medians {', '.join(f'{v:.2f} µs' for _, v, _ in reloc_cmp[32])}. Per-repeat ranges: {', '.join(f'{r[0]:.2f}–{r[1]:.2f}' for _, _, r in reloc_cmp[32])} µs. The ranges overlap.</li>
<li>So for these two offsets, the difference is not larger than the spread between repeats.</li>
</ol>
<div class="finding"><b>Conclusion of Test 5.</b> Moving the receive array by 4 MiB or by 4 MiB + 64 B did not change the one-way time of count stores beyond the repeat-to-repeat spread.</div>
<div class="warnbox"><b>Limits of Test 5.</b> This is a negative result for two offsets only. It does not show that the address never matters: how the hardware maps addresses to paths is not known, and the 260 counts already cover many cache lines, so a median over them mixes many addresses. The test also has little to detect: Test 5's own normal-address runs show no large travel delays in the first place.</div>

<h2>8. Test 6 · How long does SM 0 wait for all peers' counts, and why?</h2>
{SRC['t6']}
<h3>Steps</h3>
<ol>
<li>Use all nine runs. For each GPU and each repeat, take SM 0's stamps P (poll start) and "F done" (all 260 slots filled).</li>
<li><b>Wait</b> = F done − P, on the GPU's own clock.</li>
<li><b>Latest peer</b> = the latest poll start P among the three other GPUs, converted to this GPU's clock, minus this GPU's own P. A peer sends its counts just before its own P, so this says how long this GPU must wait at least for the last peer to send.</li>
<li><b>Rest</b> = wait − max(latest peer, 0): the part of the wait that is not explained by a late peer.</li>
</ol>
<h3>What one number means</h3>
<p>"Wait = {w_full:.1f} µs" (4096 tokens, 16 SMs) means: in the median of 32 cases (4 GPUs × 8 repeats), SM 0 polled for {w_full:.1f} µs until all counts were there.</p>
<h3>Results</h3>
{report.table(['run', 'kernel µs', 'wait, median (µs)', 'wait, max (µs)', 'latest peer, median (µs)', 'rest, median (µs)', 'rest, range (µs)', 'C done → P, median (µs)', 'F done → H done, median (µs)'], t6_rows, num_cols=range(1, 9))}
{report.figure(fig_t6, 'Figure 10. One point per GPU and repeat, all nine runs. x = how much later the last other GPU started polling; y = this GPU’s wait in phase F. Dashed line: y = max(x, 0).')}
<h3>Reasoning</h3>
<ol>
<li>If a GPU starts polling before the last peer has even sent its counts, it must wait at least until that peer sends. So the wait cannot be much below the dashed line. Figure 10 shows that the points lie a few microseconds above it.</li>
<li>The rest, the part not explained by a late peer, is {rest_quiet:.1f} µs (64 tokens), {rest_full:.1f} µs (4096 tokens, 16 SMs) and {rest_inc:.1f} µs (incast) at the median. The large waits ({w_full:.1f} µs median at 4096 tokens, {w_inc:.1f} µs under incast) are mostly the "latest peer" part ({lp_full:.1f} and {lp_inc:.1f} µs).</li>
<li>The GPU that starts polling last waits the least: its peers' counts are already there.</li>
</ol>
<div class="finding"><b>Conclusion of Test 6.</b> SM 0's wait for all counts is set mainly by how late the slowest other GPU reaches its own polling, that is, by the slowest counting phase. The remaining part is a few microseconds ({rest_quiet:.1f} µs median with 64 tokens, {rest_full:.1f} µs with 4096 tokens, {rest_inc:.1f} µs under incast).</div>
<div class="warnbox"><b>Limits of Test 6.</b> "Latest peer" uses the peer's P stamp, which comes after the peer has issued all 260 stores (a few tenths of a µs). The rest includes travel, checking and this small gap; the test cannot split them. The clock errors of Test 1 apply to the x axis.</div>

<h2>9. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>Cross-GPU stamps need a calibration around every dispatch.</b> The GPU clocks drift against each other by up to {max(abs(drift_fit[b][0]) for b in (1, 2, 3)) / 1e3:.1f} µs per second; with a calibration before and after each dispatch, the drift error is {dmed / 2:.0f} ns typically and the direction error at most {rtt_half:.0f} ns (Test 1).</li>
<li><b>A count store's travel time stays a few microseconds in every condition tested.</b> With the receiver already polling, the median one-way time was {x64['e50']:.2f} µs with 64 tokens (Test 2), {x16['e50']:.2f} µs with 4096 tokens at 16 SMs and {x32['e50']:.2f} µs at 32 SMs (Test 3), and {pc(e_inc0, 50):.2f} µs into the hot {G(0)} under incast (Test 4).</li>
<li><b>Under incast, stores into the hot GPU may be about {pc(e_inc0, 50) - pc(q_into0, 50):.1f} µs slower.</b> Stores into {G(0)} took {pc(q_into0, 50):.2f} µs with 64 tokens (Test 2) and {pc(e_inc0, 50):.2f} µs under incast (Test 4). Both numbers are for the same direction (into {G(0)}), so the clock-direction error of Test 1 (up to {rtt_half:.0f} ns) mostly cancels, as long as it stayed the same between the two runs. Each number comes from one run, so this is an indication, not a firm result. The values {x64['e50']:.2f}, {x16['e50']:.2f} and {x32['e50']:.2f} µs in the previous item mix directions and differ by less than twice that error ({2 * rtt_half / 1e3:.1f} µs), so they cannot show a difference between little and full token traffic.</li>
<li><b>The large one-way values are receiver lateness, not travel.</b> With 4096 tokens the p99 was {x16['p99']:.1f} µs (Test 3), under incast the maximum was {xi['mx']:.1f} µs (Test 4); in both, the samples with L &gt; 0 had a median receiver wait of only {x16['lW50']:.2f} and {xi['lW50']:.2f} µs.</li>
<li><b>The receive-array address made no visible difference</b> for the two offsets tried (Test 5).</li>
<li><b>The count exchange costs what the slowest counting phase costs.</b> SM 0's wait in phase F follows the latest peer's poll start, plus a median of {min(statistics.median(v) for v in rest_all.values()):.1f}–{max(statistics.median(v) for v in rest_all.values()):.1f} µs depending on the run (Test 6). The lateness comes from the counting phase: {f16_cnt[late16]:.1f} µs on the slowest GPU against {min(f16_cnt.values()):.1f} µs on the fastest with 4096 tokens (Test 3), {max(inc_cnt.values()):.1f} µs against {inc_cnt[0]:.1f} µs under incast (Test 4).</li>
</ol>

<h2>10. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li>In DeepEP's dispatch, the counting phase (C) runs in 4 notify warps per SM. They share the SM with the dispatch warps, which start sending tokens at the same moment. With many tokens, the counting phase of one GPU can end tens of microseconds after another's (Tests 3, 4). Every other GPU then waits for that GPU's counts in phase F (Test 6). The NVLink travel of the counts themselves is a few microseconds (Tests 2–4).</li>
<li>For observing the system: a pair of stamps "sent on GPU A, first seen on GPU B" is only an upper bound on the travel time. To read it, one also needs the moment B started looking (here P). DeepEP's polling loop already keeps a start clock for its timeout (<code>start_clock</code>), but it is a cycle counter local to the SM and is not recorded.</li>
<li>Any cross-GPU timing needs an offset calibrated close in time to the measurement (Test 1).</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Wrong explanation of the large values.</b> The earlier report said the delays (p99 18 µs with full data, median 31 µs and p99 70 µs under incast) came from count stores queuing behind token data in the sender SM's store queue. The data do not support this: the large values appear only when the receiver started polling late, and then the count was already there (Tests 3, 4). For the stores whose travel time can be measured (receiver already polling), it stays a few µs.</li>
<li><b>Wrong per-pair claim.</b> The earlier report said the inflation was "uniform across destinations". It is concentrated on the late receivers ({G(late16)} at 16 SMs, Test 3; {G(1)}–{G(3)} under incast, Test 4).</li>
<li><b>Arithmetic error.</b> The earlier script subtracted a float offset from integer stamps of about 1.8 × 10<sup>18</sup> ns. In float64 this rounds every one-way time to a multiple of 256 ns. Every number has been recomputed with integer subtraction first; for example the quiet median is {x64['p50']:.2f} µs, not 1.79 µs.</li>
<li><b>Wrong description of the data.</b> The earlier text said the light-data and incast runs were taken from other experiments (E0, E2), recorded without in-run calibration, and left out. In fact both were recorded by this experiment's own sweep, with calibration, and both are used. The heading also said "a one-time clock calibration"; the calibration is done before and after every traced dispatch.</li>
<li><b>Sample counts.</b> The earlier text said 128 stores per receiver per dispatch. It is 63, 67, 127 and 127 for {G(0)}–{G(3)}, and {G(2)} and {G(3)} contribute only one store per receiver per dispatch (section 2.3).</li>
<li><b>Count stores to "peers".</b> Of the 260 counts per GPU, 65 go to the GPU's own memory; 195 cross NVLink.</li>
<li><b>Removed claims that no test supports</b>: that the host "learns the output sizes early enough in prefill"; that with 64 tokens "the count exchange and the barriers are most of the kernel" (the wait in phase F is {w_quiet:.1f} µs of a {RUN['base_sms16_tok64']['t_us']:.0f} µs kernel); a comparison with an external tool's drift figures; "triangle closure ≈ 100 ns" as an accuracy statement (it cannot see the direction error, Test 1); half the ping-pong round trip as "the reference for an unloaded store" (the ping-pong includes polling loops on both sides, and the in-kernel time includes at least {min(x64['Wmin'], x256['Wmin']):.2f} µs of checking, Test 2).</li>
<li><b>Clock drift numbers.</b> The earlier text said the GPU 4/GPU 5 offset moved "by about 8 ms over an hour" and that the offsets moved by at most 0.8 µs "within one dispatch". The measured rate is {drift_us_s:.2f} µs per second, about {drift_us_s * 3.6:.0f} ms per hour (Test 1). The 0.8 µs is the change between the two calibrations, up to {max(gaps_ms):.0f} ms apart, not within one dispatch; the error of the mean offset is at most half of it. The calibration cost "about 12 ms" was not measured; the data bound it by about {min(gaps_ms):.0f} ms.</li>
<li><b>Relocation.</b> The earlier conclusion "the address does not pick a path" is now limited to the two offsets tested and compared only on samples that measure travel (Test 5). The run "+4 MiB + 64 B at 32 SMs", recorded but not shown before, is now included.</li>
<li><b>New</b>: Test 1 (calibration quality and drift rate), the split of every one-way time into lateness and receiver wait, and Test 6.</li>
</ol></div>
'''
HEADLINE = (f"A count store reaches another GPU in {min(ST[n]['e50'] for n in ('base_sms16_tok64', 'base_sms16_tok256', 'base_sms16_tok4096', 'base_sms32_tok4096')):.1f}–{max(ST[n]['e50'] for n in ('base_sms16_tok64', 'base_sms16_tok256', 'base_sms16_tok4096', 'base_sms32_tok4096')):.1f} µs (median, receiver already polling; {pc(e_inc0, 50):.1f} µs into the incast-hot GPU). "
            f"The large one-way values (p99 {x16['p99']:.0f} µs with 4096 tokens, up to {xi['mx']:.0f} µs under incast) are the receiving GPU's lateness, not travel time: it started polling late because its counting phase finished later. "
            f"SM 0's wait for all counts follows the slowest GPU's counting phase. Moving the receive array changed nothing. Cross-GPU stamps need a calibration around every dispatch: clocks drift by up to {max(abs(drift_fit[b][0]) for b in (1, 2, 3)) / 1e3:.1f} µs/s.")
meta = f"experiment E4 · 9 runs recorded {RUN['base_sms16_tok64']['time']} to {RUN['reloc4M64_sms32_tok4096']['time'][11:]} · 4 × H100 on host GPUs 4–7 · scripts: e4_sweep.py, common/apply_trace_patch.py, common/run_dispatch.py, common/clocksync.py, e4_analyze.py"
html = report.page('E4 · How long do dispatch count messages take between GPUs?',
                   'Six tests on the 8-byte count stores that DeepEP’s dispatch sends to every GPU before the tokens can be placed: clock calibration, travel time with little and with heavy token traffic, incast, a moved receive array, and the wait for all counts.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
open(os.path.join(HERE, 'summary.txt'), 'w').write(HEADLINE + '\n')
print('wrote', os.path.join(HERE, 'report.html'))
print('HEADLINE:', HEADLINE)
