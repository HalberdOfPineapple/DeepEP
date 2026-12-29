"""Build report.html for E7 from results/*.pt here and E2's base ratio sweep.

E7 asks why some dispatch warps finish much later than others on the same GPU. The report presents five
separate tests (spread, warp work, block, physical SM, time course). Each test section uses only its own
numbers; section 8 is the only place where they meet, and there every number is repeated with its test.
"""
import glob, os, sys, statistics, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, traceload as TLD, trace_layout as TL
from viz import PALETTE, MUTED

NW_PER_BLOCK = 15          # dispatch warps per block (DeepEP picks 15 for 14,464-byte tokens on H100, see section 9)
TOKEN_BYTES = 14464        # bytes moved by one bulk store (one token incl. its metadata)
HOT = 0                    # rank 0 (GPU 4) is the hot destination when ratio > 1
GPU = lambda r: f'GPU {4 + r}'
SM_ORDER = [124, 125, 126, 127, 128, 129, 130, 131, 0, 1, 2, 3, 4, 5, 6, 7]


# =====================================================================================================
# Load every run. One "dispatch" = one GPU (rank) in one traced repeat of one run.
# =====================================================================================================
def load_runs():
    files = [(f, 'E2') for f in sorted(glob.glob(os.path.join(ROOT, 'E2-incast-victim-flows', 'results', 'base_ratio*.pt')))]
    files += [(f, 'E7') for f in sorted(glob.glob(os.path.join(HERE, 'results', '*.pt')))]
    runs = []
    for f, src in files:
        run = TLD.load(f); a = run['args']; K = a['topk']
        dispatches = []
        for r in range(run['NR']):
            for i, rep in enumerate(run['ranks'][r]['reps']):
                ph = TLD.phase_durations(rep); t0 = ph['open_release']          # time zero: opening barrier released on this GPU
                w = rep['warp']; rec = rep['tok']
                # subtract in int64 first: the stamps are ~1.8e18 ns, where float64 resolves only 256 ns
                fin = (w[:, 1] - t0).double().numpy() / 1e3                  # warp finish (us)
                start = (w[:, 0] - t0).double().numpy() / 1e3
                hi = (w[:, 3] >> 32).numpy()
                smid = hi if (hi > 0).any() else None                          # %smid recorded only in the *_smid runs
                gw = ((rec[:, TL.T_ID] >> 32) * NW_PER_BLOCK + (rec[:, TL.T_ID] & 0xffffffff)).numpy()
                issued = rec[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + K].numpy() > 0
                dst = rec[:, TL.T_LANE_DST:TL.T_LANE_DST + K].numpy()
                nw = w.shape[0]
                tokens = np.bincount(gw, minlength=nw).astype(float)
                stores = np.bincount(gw, weights=issued.sum(1), minlength=nw)
                hot = np.bincount(gw, weights=(issued & (dst == HOT)).sum(1), minlength=nw)
                remote = np.bincount(gw, weights=(issued & (dst != r)).sum(1), minlength=nw)
                blk = np.arange(nw) // NW_PER_BLOCK
                bm = np.array([np.median(fin[blk == b]) for b in range(run['sms'])])
                dispatches.append(dict(rank=r, rep=i, fin=fin, start=start, tokens=tokens, stores=stores, hot=hot, remote=remote,
                                       blk=blk, d=np.arange(nw) % NW_PER_BLOCK, smid=smid, bm=bm, close_wait=ph['E_wait_us'],
                                       tok=rec, t0=t0, gw=gw, issued=issued, dst=dst))
        name = os.path.basename(f)[:-3]
        runs.append(dict(name=name, src=src, ratio=float(a['ratio']), seed=int(a['seed']), has_smid=dispatches[0]['smid'] is not None,
                         time=run['raw'].get('time', ''), kineto=not a.get('no_kineto'), dispatches=dispatches, sms=run['sms'], K=K,
                         dst_counts=[run['ranks'][r]['dst_counts'].tolist() for r in range(run['NR'])], k_mean=[run['ranks'][r]['k_mean'] for r in range(run['NR'])]))
    runs.sort(key=lambda r: (r['ratio'], r['seed'], r['name']))
    return runs


runs = load_runs()
RATIOS = sorted({r['ratio'] for r in runs})
ALL = [(run, d) for run in runs for d in run['dispatches']]
N_DISP = len(ALL)
smid_runs = [r for r in runs if r['has_smid']]
R1S = next(r for r in runs if r['name'] == 'ratio1_smid')
R3S = next(r for r in runs if r['name'] == 'ratio3_smid')


def rname(run):
    return f'{run["src"]} {run["name"]}'


# =====================================================================================================
# Test 1: how far apart do the warps of one GPU finish?
# =====================================================================================================
def spread(d):
    f = d['fin']
    return dict(first=f.min(), median=float(np.median(f)), p90=viz.pct(f, 90), last=f.max(), tail=(f.max() - np.median(f)) / f.max(), close=d['close_wait'])


t1_rows = []
for run in runs:
    S = [spread(d) for d in run['dispatches']]
    md = lambda k: statistics.median(s[k] for s in S)
    t1_rows.append([rname(run), f'{run["ratio"]:g}', str(run['seed']), f'{md("first"):.0f}', f'{md("median"):.0f}', f'{md("p90"):.0f}', f'{md("last"):.0f}',
                    f'{md("tail") * 100:.0f}', f'{md("close"):.0f}'])
r1_runs = [r for r in runs if r['ratio'] == 1.0]
t1_gpu = {}
for g in range(4):
    S = [spread(d) for run in r1_runs for d in run['dispatches'] if d['rank'] == g]
    t1_gpu[g] = {k: statistics.median(s[k] for s in S) for k in S[0]}
t1_gpu_rows = [[GPU(g), f'{t1_gpu[g]["first"]:.0f}', f'{t1_gpu[g]["median"]:.0f}', f'{t1_gpu[g]["last"]:.0f}', f'{t1_gpu[g]["last"] / t1_gpu[g]["first"]:.2f}',
                f'{t1_gpu[g]["tail"] * 100:.0f}', f'{t1_gpu[g]["close"]:.0f}'] for g in range(4)]
tail_r1 = statistics.median(spread(d)['tail'] for run in r1_runs for d in run['dispatches'])
N_R1_DISP = sum(len(r['dispatches']) for r in r1_runs)
# anomaly: E2 runs, second traced repeat, one long first iteration
def first_iter_median(run, rep):
    xs = []
    for d in run['dispatches']:
        if d['rep'] != rep: continue
        rec = d['tok']; st = (rec[:, TL.T_SLOTWAIT_START] - d['t0']).double().numpy(); it = (rec[:, TL.T_ISSUE] - rec[:, TL.T_SLOTWAIT_START]).double().numpy() / 1e3
        for g in range(240):
            m = d['gw'] == g
            if m.any(): xs.append(it[m][np.argmin(st[m])])
    return float(np.median(xs))
e2_runs = [r for r in runs if r['src'] == 'E2']
first_it = {rep: statistics.median(first_iter_median(r, rep) for r in e2_runs) for rep in range(3)}
first_it_e7 = statistics.median(first_iter_median(r, rep) for r in runs if r['src'] == 'E7' for rep in range(3))
shift_e2 = statistics.median(float(np.median(d1['fin'] - d0['fin'])) for r in e2_runs
                             for d1 in r['dispatches'] if d1['rep'] == 1 for d0 in r['dispatches'] if d0['rep'] == 0 and d0['rank'] == d1['rank'])

# Figure 2: CDF of warp finish, (a) four GPUs, ratio 1, (b) GPU 5 for each ratio
f, axs = viz.fig(9.4, 3.5, ncols=2, sharey=True)
ax = axs[0]
for g in range(4):
    d = next(d for d in R1S['dispatches'] if d['rank'] == g and d['rep'] == 0)
    xs = np.sort(d['fin']); ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), drawstyle='steps-post', color=PALETTE[g], lw=1.6, label=GPU(g))
ax.set_xlabel('warp finish (µs after time zero)'); ax.set_ylabel('fraction of the 240 warps finished'); ax.set_title('(a) Four GPUs, uniform routing (ratio 1)')
ax.legend(fontsize=8, loc='lower right')
ax = axs[1]
for j, ra in enumerate(RATIOS):
    run = next(r for r in runs if r['ratio'] == ra and r['src'] == 'E2')
    d = next(d for d in run['dispatches'] if d['rank'] == 1 and d['rep'] == 0)
    xs = np.sort(d['fin']); ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), drawstyle='steps-post', color=PALETTE[j], lw=1.6, label=f'ratio {ra:g}')
ax.set_xlabel('warp finish (µs after time zero)'); ax.set_title('(b) GPU 5, five routing ratios'); ax.legend(fontsize=8, loc='lower right')
fig_t1 = viz.to_svg(f)


# =====================================================================================================
# Test 2: does the warp's own work explain its finish time?
# =====================================================================================================
def ss_fit(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum()), float(((y - y.mean()) ** 2).sum())


def r2_pooled(disps, colfn):
    res = tot = 0.0
    for d in disps:
        a, b = ss_fit(d['fin'], colfn(d)); res += a; tot += b
    return 1 - res / tot


M1 = lambda d: [d['tokens']]
M2 = lambda d: [d['tokens'], d['stores'], d['hot'], d['remote']]
t2 = {}
for ra in RATIOS:
    ds = [d for run, d in ALL if run['ratio'] == ra]
    st = np.concatenate([d['stores'] for d in ds]); hot = np.concatenate([d['hot'] for d in ds]); rem = np.concatenate([d['remote'] for d in ds])
    # spread of finish that the store count would cause if every store took the same (average) time
    sd_pred = statistics.median(float(np.std(d['stores'] * (d['fin'] / d['stores']).mean())) for d in ds)
    sd_fin = statistics.median(float(np.std(d['fin'])) for d in ds)
    t2[ra] = dict(n=len(ds), r1=r2_pooled(ds, M1), r2=r2_pooled(ds, M2), st=(st.min(), st.mean(), st.max()), hot=(hot.min(), hot.max()), rem=(rem.min(), rem.max()),
                  sd_pred=sd_pred, sd_fin=sd_fin)
t2_rows = [[f'{ra:g}', str(t2[ra]['n']), f'{t2[ra]["st"][0]:.0f} / {t2[ra]["st"][1]:.1f} / {t2[ra]["st"][2]:.0f}', f'{t2[ra]["hot"][0]:.0f}–{t2[ra]["hot"][1]:.0f}',
            f'{t2[ra]["rem"][0]:.0f}–{t2[ra]["rem"][1]:.0f}', f'{t2[ra]["r1"] * 100:.1f}', f'{t2[ra]["r2"] * 100:.1f}', f'{t2[ra]["sd_fin"]:.0f}', f'{t2[ra]["sd_pred"]:.0f}'] for ra in RATIOS]
CH1, CH4 = 1 / 239 * 100, 4 / 239 * 100
r2_work_max = max(t2[ra]['r2'] for ra in RATIOS) * 100
d_ex = next(d for d in R1S['dispatches'] if d['rank'] == 1 and d['rep'] == 0)
f, axs = viz.fig(9.4, 3.5, ncols=2)
ax = axs[0]
rng = np.random.default_rng(0)
ax.scatter(d_ex['stores'] + rng.uniform(-0.2, 0.2, 240), d_ex['fin'], s=10, color=PALETTE[0], alpha=0.7, linewidths=0)
ax.set_xlabel('bulk stores issued by the warp'); ax.set_ylabel('warp finish (µs)'); ax.set_title('(a) GPU 5, one dispatch, ratio 1: 240 warps')
ax = axs[1]
x = np.arange(len(RATIOS)); wdt = 0.36
ax.bar(x - wdt / 2, [t2[ra]['r1'] * 100 for ra in RATIOS], wdt, color=PALETTE[0], label='tokens only')
ax.bar(x + wdt / 2, [t2[ra]['r2'] * 100 for ra in RATIOS], wdt, color=PALETTE[1], label='tokens + stores + hot + remote')
ax.axhline(CH1, color=PALETTE[0], lw=1, ls=':'); ax.axhline(CH4, color=PALETTE[1], lw=1, ls=':')
ax.text(len(RATIOS) - 0.5, CH4 + 0.1, 'chance level, 4 counts', fontsize=8, ha='right', va='bottom', color=MUTED)
ax.set_xticks(x); ax.set_xticklabels([f'{ra:g}' for ra in RATIOS]); ax.set_xlabel('routing ratio'); ax.set_ylabel('R² (%)'); ax.set_ylim(0, 5)
ax.set_title('(b) Share of the spread explained by work'); ax.legend(fontsize=8, loc='upper left')
fig_t2 = viz.to_svg(f)


# =====================================================================================================
# Test 3: does the block explain the finish time?
# =====================================================================================================
def r2_block(disps, extra=False):
    res = tot = 0.0
    for d in disps:
        y = d['fin']; g = d['blk'] * 2 + ((d['d'] % 4 == 3) if extra else 0)
        yhat = np.zeros_like(y)
        for k in np.unique(g): yhat[g == k] = y[g == k].mean()
        res += float(((y - yhat) ** 2).sum()); tot += float(((y - y.mean()) ** 2).sum())
    return 1 - res / tot


t3 = {ra: dict(b=r2_block([d for run, d in ALL if run['ratio'] == ra]), b3=r2_block([d for run, d in ALL if run['ratio'] == ra], True), n=sum(1 for run, d in ALL if run['ratio'] == ra)) for ra in RATIOS}
CH16 = 15 / 239 * 100
t3_rows = [[f'{ra:g}', str(t3[ra]['n']), f'{t3[ra]["b"] * 100:.1f}', f'{t3[ra]["b3"] * 100:.1f}'] for ra in RATIOS]
r2b_all = r2_block([d for run, d in ALL]); r2b3_all = r2_block([d for run, d in ALL], True)
dev = {k: [] for k in range(NW_PER_BLOCK)}
for run, d in ALL:
    for b in range(run['sms']):
        m = d['blk'] == b; med = np.median(d['fin'][m])
        for k in range(NW_PER_BLOCK): dev[k].append(float(d['fin'][m][k] - med))
dev_med = {k: float(np.median(v)) for k, v in dev.items()}; dev_p10 = {k: viz.pct(v, 10) for k, v in dev.items()}; dev_p90 = {k: viz.pct(v, 90) for k, v in dev.items()}
dev_g3 = float(np.median(dev[3] + dev[7] + dev[11])); dev_w0 = dev_med[0]
others = [k for k in range(NW_PER_BLOCK) if k % 4 != 3]
within12 = statistics.median(float(np.ptp([d['fin'][d['blk'] == b][k] for k in others])) for run, d in ALL for b in range(run['sms']))
iter_mean = statistics.median(float(np.median(d['fin'] / d['tokens'])) for run, d in ALL if run['ratio'] == 1.0)
f, axs = viz.fig(9.4, 3.6, ncols=2)
ax = axs[0]
g3 = d_ex['d'] % 4 == 3
xj = d_ex['blk'] + (d_ex['d'] - 7) * 0.03
ax.scatter(xj[~g3], d_ex['fin'][~g3], s=9, color=PALETTE[0], linewidths=0, label='dispatch warps 0–2, 4–6, 8–10, 12–14')
ax.scatter(xj[g3], d_ex['fin'][g3], s=12, color=PALETTE[1], marker='D', linewidths=0, label='dispatch warps 3, 7, 11')
ax.set_xticks(range(16)); ax.set_xlabel('block'); ax.set_ylabel('warp finish (µs)'); ax.set_title('(a) GPU 5, one dispatch: finish by block')
viz.legend_below(ax, ncol=1)
ax = axs[1]
ks = np.arange(NW_PER_BLOCK)
cols = [PALETTE[1] if k % 4 == 3 else PALETTE[0] for k in ks]
ax.bar(ks, [dev_med[k] for k in ks], color=cols, width=0.65)
ax.errorbar(ks, [dev_med[k] for k in ks], yerr=[[dev_med[k] - dev_p10[k] for k in ks], [dev_p90[k] - dev_med[k] for k in ks]], fmt='none', ecolor=MUTED, elinewidth=1, capsize=2)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(ks); ax.set_xlabel('dispatch warp number inside the block'); ax.set_ylabel('finish − block median (µs)')
ax.set_title(f'(b) All {N_DISP} dispatches: median, 10th–90th percentile')
fig_t3 = viz.to_svg(f)


# =====================================================================================================
# Test 4: block number or physical SM?
# =====================================================================================================
def znorm(bm):
    return (bm - bm.min()) / (bm.max() - bm.min())


zsm = {g: {} for g in range(4)}
maps = []
for run in smid_runs:
    for g in range(4):
        reps = [d for d in run['dispatches'] if d['rank'] == g]
        sm_of_block = [tuple(int(d['smid'][b * NW_PER_BLOCK]) for b in range(16)) for d in reps]
        maps.append((run, g, sm_of_block))
        for d in reps:
            z = znorm(d['bm'])
            for b in range(16): zsm[g].setdefault(int(d['smid'][b * NW_PER_BLOCK]), []).append(z[b])
ZSM = {g: {s: float(np.median(v)) for s, v in zsm[g].items()} for g in range(4)}
all_sms = sorted({s for g in range(4) for s in ZSM[g]})
assert sorted(all_sms) == sorted(SM_ORDER), all_sms
maps_same_within_run = all(len(set(m)) == 1 for _, _, m in maps)
FIRST8 = maps[0][2][0][:8]
first8_same = all(m[0][:8] == FIRST8 for _, _, m in maps)
pair_diff = max(abs(ZSM[g][2 * k] - ZSM[g][2 * k + 1]) for g in range(4) for k in list(range(4)) + list(range(62, 66)))


def maptxt(m):
    return f'{" ".join(str(s) for s in m[:8])} | {" ".join(str(s) for s in m[8:])}'


t4_map_rows = [[rname(run), GPU(g), maptxt(m[0]), 'yes' if len(set(m)) == 1 else 'no'] for run, g, m in maps]
# levels per GPU in ratio-1 runs
nlev = {}
for g in range(4):
    zs = sorted(ZSM[g].values()); gaps = [b - a for a, b in zip(zs, zs[1:])]
    nlev[g] = 1 + sum(1 for x in gaps if x > 0.25)
ratio_lvl = {g: statistics.median(float(d['bm'].max() / d['bm'].min()) for run in r1_runs for d in run['dispatches'] if d['rank'] == g) for g in range(4)}
slow_sms = {g: [s for s in SM_ORDER if ZSM[g][s] > 0.8] for g in range(4)}
fast_sms = {g: [s for s in SM_ORDER if ZSM[g][s] < 0.2] for g in range(4)}
t4_lvl_rows = [[GPU(g), str(nlev[g]), ', '.join(map(str, fast_sms[g])), ', '.join(map(str, slow_sms[g])), f'{ratio_lvl[g]:.2f}'] for g in range(4)]
# natural experiment: GPU 4, ratio1_smid vs ratio3_smid
nat = {}
for run in (R1S, R3S):
    ds = [d for d in run['dispatches'] if d['rank'] == 0]
    nat[run['name']] = dict(z=np.median([znorm(d['bm']) for d in ds], axis=0), sm=[int(ds[0]['smid'][b * NW_PER_BLOCK]) for b in range(16)])
slow_blocks_nat = {k: [b for b in range(8, 16) if v['z'][b] > 0.5] for k, v in nat.items()}
slow_sms_nat = {k: [v['sm'][b] for b in slow_blocks_nat[k]] for k, v in nat.items()}
# rotation fit for runs without %smid: blocks 0-7 fixed, blocks 8-15 -> SM (j + k) % 8
fit = []
for run in runs:
    if run['has_smid']: continue
    for d in run['dispatches']:
        g = d['rank']; z = znorm(d['bm']); best = None
        for k in range(8):
            pred = np.array([ZSM[g][s] for s in FIRST8] + [ZSM[g][(j + k) % 8] for j in range(8)])
            err = float(np.abs(pred - z).max())
            if best is None or err < best[0]: best = (err, k)
        fit.append(dict(run=run, g=g, rep=d['rep'], err=best[0], k=best[1], lvl=float(d['bm'].max() / d['bm'].min())))
fit_ok = [x for x in fit if x['err'] <= 0.2]
fit_bad = [x for x in fit if x['err'] > 0.2]
rots = sorted({x['k'] for x in fit_ok})
# Figure 6: heat map GPU x SM
f, ax = viz.fig(9.4, 2.4)
M = np.array([[ZSM[g][s] for s in SM_ORDER] for g in range(4)])
im = ax.imshow(M, aspect='auto', cmap='Blues', vmin=-0.15, vmax=1.05)
for g in range(4):
    for j, s in enumerate(SM_ORDER):
        ax.text(j, g, f'{M[g, j]:.2f}', ha='center', va='center', fontsize=7.5, color='white' if M[g, j] > 0.6 else '#17202A')
ax.set_xticks(range(16)); ax.set_xticklabels([str(s) for s in SM_ORDER]); ax.set_yticks(range(4)); ax.set_yticklabels([GPU(g) for g in range(4)])
ax.set_xlabel('physical SM number (%smid)'); ax.grid(False); ax.set_title('Level of each physical SM: 0 = fastest block, 1 = slowest block')
for sp in ax.spines.values(): sp.set_visible(False)
fig_t4_heat = viz.to_svg(f)
# Figure 7: the natural experiment on GPU 4
f, axs = viz.fig(9.4, 3.3, ncols=2, sharey=True)
for ax, key, xl in [(axs[0], 'block', 'block number'), (axs[1], 'sm', 'physical SM number (%smid)')]:
    for j, (nm, lab) in enumerate([('ratio1_smid', 'run ratio1_smid'), ('ratio3_smid', 'run ratio3_smid')]):
        v = nat[nm]
        if key == 'block':
            xs = np.arange(16); ys = v['z']
        else:
            pos = {s: i for i, s in enumerate(SM_ORDER)}; order = np.argsort([pos[s] for s in v['sm']]); xs = np.arange(16); ys = v['z'][order]
        ax.plot(xs + (j - 0.5) * 0.12, ys, marker='o', ms=5, lw=1.2, color=PALETTE[j], label=lab)
    ax.set_xticks(range(16)); ax.set_xticklabels([str(b) for b in range(16)] if key == 'block' else [str(s) for s in SM_ORDER], fontsize=8, rotation=0 if key == 'block' else 90)
    ax.set_xlabel(xl)
axs[0].set_ylabel('level (0 fast, 1 slow)'); axs[0].set_title('(a) Against block number: the two runs differ')
axs[1].set_title('(b) Against physical SM: the two runs agree'); axs[0].legend(fontsize=8, loc='center left')
fig_t4_nat = viz.to_svg(f)


# =====================================================================================================
# Test 5: time course. Is a slow SM slow on its own, or only while other SMs send?
# =====================================================================================================
def groups_of(d):
    """Split the 16 blocks into speed groups at gaps of more than 40 us between sorted block medians."""
    order = np.sort(d['bm']); cuts = [(a + b) / 2 for a, b in zip(order, order[1:]) if b - a > 40]
    return np.searchsorted(cuts, d['bm']), len(cuts) + 1


BIN = 50
t5 = {}
for g in range(4):
    ds = [d for d in R1S['dispatches'] if d['rank'] == g]
    ng = {groups_of(d)[1] for d in ds}; assert len(ng) == 1, (g, ng); ng = ng.pop()
    rows = {k: [] for k in range(ng)}; grp_sms = {k: set() for k in range(ng)}; ends = {k: [] for k in range(ng)}
    rate_all, rate_mid, rate_alone, persm_all, persm_alone, remote_bytes, lastfin = [], [], [], {k: [] for k in range(ng)}, [], [], []
    series_rate = []
    for d in ds:
        gb, _ = groups_of(d)
        for k in range(ng):
            grp_sms[k] |= {int(d['smid'][b * NW_PER_BLOCK]) for b in range(16) if gb[b] == k}
            ends[k].append(float(d['bm'][gb == k].max()))
        rec = d['tok']
        st = (rec[:, TL.T_SLOTWAIT_START] - d['t0']).double().numpy() / 1e3
        it = (rec[:, TL.T_ISSUE] - rec[:, TL.T_SLOTWAIT_START]).double().numpy() / 1e3
        tg = gb[d['gw'] // NW_PER_BLOCK]
        for k in range(ng): rows[k].append((st[tg == k], it[tg == k]))
        # remote bytes issued per time bin, from the per-lane issue stamps
        li = (rec[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + R1S['K']] - d['t0']).double().numpy() / 1e3
        rm = d['issued'] & (d['dst'] != g)
        lane_blk = np.repeat((d['gw'] // NW_PER_BLOCK)[:, None], R1S['K'], axis=1)
        t_all_end = float(d['bm'].min()) - 20              # until here all 16 SMs are sending
        def rate(a, b, extra=None):
            m = rm & (li >= a) & (li < b)
            if extra is not None: m &= extra
            return m.sum() * TOKEN_BYTES / ((b - a) * 1e3)
        rate_all.append(rate(20, t_all_end))
        for k in range(ng): persm_all[k].append(rate(20, t_all_end, np.isin(lane_blk, np.where(gb == k)[0])) / (gb == k).sum())
        prev_end = float(d['bm'][gb == ng - 2].max()) + 10; slow_end = float(d['bm'][gb == ng - 1].min()) - 30
        rate_alone.append(rate(prev_end, slow_end)); persm_alone.append(rate(prev_end, slow_end) / (gb == ng - 1).sum())
        if ng == 3:
            a = float(d['bm'][gb == 0].max()) + 10; b = float(d['bm'][gb == 1].min()) - 30
            rate_mid.append(rate(a, b))
        remote_bytes.append(rm.sum() * TOKEN_BYTES); lastfin.append(float(d['fin'].max()))
        edges = np.arange(0, 650, 25); h, _ = np.histogram(li[rm], edges); series_rate.append(h * TOKEN_BYTES / 25e3)
    # median iteration duration per group in 50-us bins of iteration start
    curves = {}
    for k in range(ng):
        st = np.concatenate([a for a, _ in rows[k]]); it = np.concatenate([b for _, b in rows[k]])
        cs = []
        for a in range(0, 650, BIN):
            m = (st >= a) & (st < a + BIN)
            if m.sum() >= 20: cs.append((a + BIN / 2, float(np.median(it[m]))))
        curves[k] = cs
    t_all = statistics.median(float(d['bm'].min()) - 20 for d in ds)
    early = {}
    for k in range(ng):
        st = np.concatenate([a for a, _ in rows[k]]); it = np.concatenate([b for _, b in rows[k]])
        early[k] = float(np.median(it[(st >= 20) & (st < t_all)]))
    st = np.concatenate([a for a, _ in rows[ng - 1]]); it = np.concatenate([b for _, b in rows[ng - 1]])
    prev = statistics.median(float(np.median(e)) for e in [ends[ng - 2]])
    late_slow = float(np.median(it[st >= prev + 10]))
    t5[g] = dict(ng=ng, sms={k: sorted(grp_sms[k]) for k in range(ng)}, ends={k: float(np.median(ends[k])) for k in range(ng)}, curves=curves, early=early,
                 late_slow=late_slow, rate_all=float(np.median(rate_all)), rate_alone=float(np.median(rate_alone)), rate_mid=float(np.median(rate_mid)) if rate_mid else None,
                 persm_all={k: float(np.median(v)) for k, v in persm_all.items()}, persm_alone=float(np.median(persm_alone)),
                 bound=float(np.median(remote_bytes)) / (float(np.median(rate_all)) * 1e3), last=float(np.median(lastfin)), series=np.median(np.array(series_rate), axis=0))


def smlist(s):
    s = sorted(s, key=lambda x: SM_ORDER.index(x)); out = []; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and SM_ORDER.index(s[j + 1]) == SM_ORDER.index(s[j]) + 1 and s[j + 1] == s[j] + 1: j += 1
        out.append(f'{s[i]}–{s[j]}' if j > i else f'{s[i]}'); i = j + 1
    return ', '.join(out)


GN = {2: ['fast', 'slow'], 3: ['fast', 'middle', 'slow']}
t5_rows = []
for g in range(4):
    T = t5[g]; names = GN[T['ng']]
    for k in range(T['ng']):
        t5_rows.append([GPU(g) if k == 0 else '', names[k], smlist(T['sms'][k]), f'{T["ends"][k]:.0f}', f'{T["early"][k]:.1f}', f'{T["persm_all"][k]:.1f}',
                        (f'{T["late_slow"]:.1f}' if k == T['ng'] - 1 else '—'), (f'{T["persm_alone"]:.1f}' if k == T['ng'] - 1 else '—')])
t5_rate_rows = [[GPU(g), f'{t5[g]["rate_all"]:.0f}', (f'{t5[g]["rate_mid"]:.0f}' if t5[g]['rate_mid'] is not None else '—'), f'{t5[g]["rate_alone"]:.0f}'] for g in range(4)]
# Figure 9: iteration time vs time, one panel per GPU
f, axs = viz.fig(9.4, 5.6, ncols=2, nrows=2, sharex=True, sharey=True)
GCOL = {'fast': PALETTE[0], 'middle': PALETTE[2], 'slow': PALETTE[1]}
ymax = max(y for g in range(4) for k in t5[g]['curves'] for _, y in t5[g]['curves'][k])
for g, ax in zip(range(4), axs.flat):
    T = t5[g]; names = GN[T['ng']]
    for k in range(T['ng']):
        xs, ys = zip(*T['curves'][k]); ax.plot(xs, ys, marker='o', ms=3, lw=1.6, color=GCOL[names[k]], label=f'{names[k]} SMs')
        if k < T['ng'] - 1: ax.axvline(T['ends'][k], color=GCOL[names[k]], lw=0.9, ls='--')
    ax.set_title(f'{GPU(g)}', fontsize=10); ax.set_ylim(0, ymax * 1.08); ax.set_xlim(0, 620)
for ax in axs[1]: ax.set_xlabel('time the iteration started (µs)')
for ax in axs[:, 0]: ax.set_ylabel('iteration duration (µs)')
axs[0, 1].legend(fontsize=8, loc='upper right')
fig_t5 = viz.to_svg(f)
# Figure 10: remote sending rate of the whole GPU against time
f, ax = viz.fig(9.4, 3.3)
edges = np.arange(0, 650, 25)
for g in range(4):
    s = t5[g]['series']; xs = edges[:-1] + 12.5; keep = xs < max(t5[g]['ends'].values()) + 25
    ax.plot(xs[keep], s[keep], lw=1.6, marker='o', ms=3, color=PALETTE[g], label=GPU(g))
ax.set_xlabel('time (µs after time zero), 25 µs bins'); ax.set_ylabel('remote GB/s issued by all SMs'); ax.set_ylim(0, None)
ax.set_title('Bytes sent to the other three GPUs per µs, whole GPU (median of 3 repeats)'); ax.legend(fontsize=8, loc='lower left', ncol=4)
fig_t5_rate = viz.to_svg(f)
G5 = t5[1]


# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
bg_svg = '''<svg viewBox="0 0 880 360" role="img" aria-label="One GPU runs the dispatch kernel on 16 SMs. Each SM runs one block of 19 warps: 4 notify warps and 15 dispatch warps. Dispatch warp d of block b handles tokens b + 16 d, then every 240th token after that. For each token it issues one bulk store per destination GPU: its own GPU and the three others.">
<defs><marker id="bg1" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-acc"/></marker></defs>
<rect x="15" y="15" width="560" height="300" rx="10" class="ln-mut"/><text x="30" y="38" class="head">One GPU (for example GPU 5), dispatch kernel on 16 SMs</text>
<rect x="30" y="52" width="250" height="210" rx="8" class="box"/><text x="42" y="72" class="head">SM 128 runs block 2</text>
<rect x="42" y="84" width="226" height="30" rx="5" class="box-type"/><text x="155" y="104" text-anchor="middle" class="small">4 notify warps (count the tokens)</text>
<rect x="42" y="122" width="226" height="88" rx="5" class="box-acc"/><text x="155" y="140" text-anchor="middle">15 dispatch warps, d = 0 … 14</text>
<text x="155" y="160" text-anchor="middle" class="small">warp d of block b sends tokens</text><text x="155" y="176" text-anchor="middle" class="mono">b + 16·d, then +240, +480, …</text>
<text x="155" y="196" text-anchor="middle" class="small">→ 17 tokens each (18 for d = 0)</text>
<rect x="42" y="218" width="226" height="34" rx="5" class="box"/><text x="155" y="232" text-anchor="middle" class="small">per token: one bulk store to each</text><text x="155" y="246" text-anchor="middle" class="small">destination GPU (1 to 4 stores)</text>
<rect x="300" y="52" width="120" height="44" rx="6" class="box"/><text x="360" y="72" text-anchor="middle" class="small">SM 129: block 3</text><text x="360" y="86" text-anchor="middle" class="small">19 warps</text>
<rect x="440" y="52" width="120" height="44" rx="6" class="box"/><text x="500" y="72" text-anchor="middle" class="small">SM 130: block 4</text><text x="500" y="86" text-anchor="middle" class="small">19 warps</text>
<text x="430" y="122" text-anchor="middle" class="small">… 16 blocks in total, one per SM,</text><text x="430" y="138" text-anchor="middle" class="small">on SMs 124–131 and 0–7</text>
<rect x="300" y="160" width="260" height="100" rx="8" class="box-warn"/><text x="430" y="182" text-anchor="middle" class="head">shared by all 16 SMs</text>
<text x="430" y="202" text-anchor="middle" class="small">the paths from the SMs to the GPU's</text><text x="430" y="218" text-anchor="middle" class="small">NVLink ports, the ports, the links</text>
<text x="430" y="240" text-anchor="middle" class="small">(not visible in the trace)</text>
<path d="M268 235 L298 222" class="ln-acc" marker-end="url(#bg1)"/>
<path d="M560 200 L640 70" class="ln-acc" marker-end="url(#bg1)"/><path d="M560 210 L640 140" class="ln-acc" marker-end="url(#bg1)"/><path d="M560 220 L640 210" class="ln-acc" marker-end="url(#bg1)"/>
<rect x="640" y="45" width="220" height="44" rx="6" class="box"/><text x="750" y="72" text-anchor="middle">other GPU</text>
<rect x="640" y="115" width="220" height="44" rx="6" class="box"/><text x="750" y="142" text-anchor="middle">other GPU</text>
<rect x="640" y="185" width="220" height="44" rx="6" class="box"/><text x="750" y="212" text-anchor="middle">other GPU</text>
<text x="30" y="290" class="small">The local copy (the destination is the GPU itself) goes to its own memory and does not use NVLink.</text>
<text x="30" y="335" class="small">A warp's finish time = the moment its last bulk store has left the SM. The dispatch can end only after the last warp of every GPU has finished.</text>
</svg>'''

timeline_svg = '''<svg viewBox="0 0 880 200" role="img" aria-label="Time line of one dispatch on one GPU: time zero is the release of the opening barrier; each warp then runs its token loop; the warp finish stamp is taken after its last wait_group; the closing barrier waits for every warp on every GPU">
<defs><marker id="tl1" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<path d="M40 150 L860 150" class="ln" marker-end="url(#tl1)"/><text x="850" y="170" text-anchor="end" class="small">time</text>
<path d="M120 40 L120 160" class="ln-mut"/><text x="120" y="182" text-anchor="middle" class="small">time zero: opening</text><text x="120" y="195" text-anchor="middle" class="small">barrier released</text>
<rect x="120" y="44" width="300" height="22" rx="4" class="box-ok"/><text x="270" y="60" text-anchor="middle" class="small">a fast warp: 17 iterations of the token loop</text>
<circle cx="420" cy="55" r="5" class="fill-ok"/><text x="430" y="59" class="small">finish</text>
<rect x="120" y="76" width="460" height="22" rx="4" class="box-acc"/><text x="350" y="92" text-anchor="middle" class="small">a middle warp</text>
<circle cx="580" cy="87" r="5" class="fill-acc"/>
<rect x="120" y="108" width="580" height="22" rx="4" class="box-bad"/><text x="410" y="124" text-anchor="middle" class="small">the last warp on this GPU</text>
<circle cx="700" cy="119" r="5" class="fill-bad"/>
<rect x="720" y="40" width="130" height="90" rx="6" class="box-warn"/><text x="785" y="66" text-anchor="middle" class="small">closing barrier:</text><text x="785" y="82" text-anchor="middle" class="small">waits for the last</text><text x="785" y="98" text-anchor="middle" class="small">warp of every GPU</text>
<text x="40" y="24" class="head">One dispatch on one GPU</text>
</svg>'''

pred4_svg = '''<svg viewBox="0 0 880 250" role="img" aria-label="Two predictions for GPU 4. If the block number decides the level, the slow blocks among 8 to 15 are the same block numbers in both runs. If the physical SM decides, the slow blocks move together with SMs 0 and 1 when the block-to-SM order changes.">
<text x="20" y="22" class="head">The two runs place blocks 8–15 on SMs 0–7 in a different order:</text>
<text x="20" y="44" class="mono">run ratio1_smid: block 8→SM 2, 9→3, 10→4, 11→5, 12→6, 13→7, 14→0, 15→1</text>
<text x="20" y="62" class="mono">run ratio3_smid: block 8→SM 4, 9→5, 10→6, 11→7, 12→0, 13→1, 14→2, 15→3</text>
<rect x="20" y="80" width="410" height="160" rx="8" class="box"/><text x="35" y="102" class="head">Prediction A: the block number decides</text>
<text x="35" y="124" class="small">A slow block stays slow whatever SM it runs on.</text>
<text x="35" y="142" class="small">So the slow blocks among 8–15 are the same</text><text x="35" y="158" class="small">block numbers in both runs.</text>
<text x="35" y="188" class="small">Plot against block number: the two runs agree.</text><text x="35" y="206" class="small">Plot against SM number: the two runs differ.</text>
<rect x="450" y="80" width="410" height="160" rx="8" class="box-acc"/><text x="465" y="102" class="head">Prediction B: the physical SM decides</text>
<text x="465" y="124" class="small">A slow SM makes any block on it slow.</text>
<text x="465" y="142" class="small">So the slow blocks among 8–15 move with</text><text x="465" y="158" class="small">the slow SMs when the order changes.</text>
<text x="465" y="188" class="small">Plot against block number: the two runs differ.</text><text x="465" y="206" class="small">Plot against SM number: the two runs agree.</text>
</svg>'''

pred5_svg = '''<svg viewBox="0 0 880 270" role="img" aria-label="Two predictions for the time course. If a slow SM is slow on its own, its iteration duration stays the same from start to end. If it only gets a smaller share of something all SMs use, its iteration duration drops when the faster SMs finish.">
<text x="20" y="20" class="head">Prediction A: the slow SM is slow on its own</text><text x="20" y="36" class="small">(for example, its own path to the ports is slower)</text>
<text x="460" y="20" class="head">Prediction B: it gets a smaller share of a shared limit</text><text x="460" y="36" class="small">(all SMs compete; the slow ones lose)</text>
<g transform="translate(40,55)">
<path d="M0 0 L0 150 L380 150" class="ln"/><text x="6" y="10" class="small">iteration duration</text><text x="380" y="168" class="small" text-anchor="end">time →</text>
<path d="M0 120 L150 120" class="ln-acc"/><text x="80" y="112" class="small">fast SMs</text>
<path d="M0 40 L340 40" class="ln-warn"/><text x="160" y="32" class="small">slow SMs: the same all the way</text>
<path d="M150 0 L150 150" class="ln-mut"/><text x="156" y="140" class="small">fast SMs done</text>
</g>
<g transform="translate(480,55)">
<path d="M0 0 L0 150 L380 150" class="ln"/><text x="6" y="10" class="small">iteration duration</text><text x="380" y="168" class="small" text-anchor="end">time →</text>
<path d="M0 120 L150 120" class="ln-acc"/><text x="80" y="112" class="small">fast SMs</text>
<path d="M0 40 L150 40 L150 115 L300 115" class="ln-warn"/><text x="10" y="32" class="small">slow SMs</text><text x="160" y="106" class="small">drop to the fast value</text>
<path d="M150 0 L150 150" class="ln-mut"/><text x="156" y="140" class="small">fast SMs done</text>
</g>
<text x="20" y="262" class="small">"Iteration" = the time one dispatch warp needs for one token. The measured curves are in Figure 10.</text>
</svg>'''


# ---------- source-code pointers (line numbers resolved when the report is built) ----------
E7D = 'experiments/observability-exploration/h100x4/E7-tail-attribution/'
CM = 'experiments/observability-exploration/h100x4/common/'
S = lambda f, pat: report.src(E7D + f, pat)
C = lambda f, pat: report.src(CM + f, pat)
DE = 'deep_ep/include/deep_ep/impls/ep/dispatch.cuh'
SRC = {
 'setup': report.source_box([
    ('E7 sweep: ratios 1 and 3, seeds 1 and 2', S('e7_sweep.py', 'for ratio in (1, 3):') + ', ' + S('e7_sweep.py', "cases.append((f'ratio{ratio}_seed{seed}'")),
    ('sweep runner: patch the kernel, run each case, skip existing results', C('sweep.py', 'def run_cases(')),
    ('one process per GPU, random tokens and routing (seed, ratio)', C('run_dispatch.py', 'torch.manual_seed(args.seed * 1000 + rank)') + ', ' + C('run_dispatch.py', 'scores = get_unbalanced_scores(')),
    ('traced repeats: clock calibration, zero the trace, dispatch, copy the trace', C('run_dispatch.py', 'for r in range(args.repeats):') + ', ' + C('run_dispatch.py', 'handle = buffer.dispatch(x, topk_idx=topk_idx')),
    ('the clock read by every probe (%globaltimer)', C('apply_trace_patch.py', 'mov.u64 %0, %globaltimer;')),
    ('time zero: opening barrier released', C('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', taken as the latest SM in ' + C('traceload.py', 'def phase_durations(rep):')),
    ('warp record: loop entry and %smid', C('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 0] = trace::now();')),
    ('warp finish: after the final wait_group of the warp', C('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('load all traces into per-warp records', S('e7_analyze.py', 'def load_runs():') + ', ' + C('traceload.py', 'def load(path):')),
 ]),
 't1': report.source_box([
    ('warp finish stamp', C('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('closing barrier arrive and release stamps', C('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 9] = trace::now();') + ', ' + C('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 10] = trace::now();')),
    ('closing wait = release − last warp finish', C('traceload.py', 'E_wait_us=(max(sm[10]) - last_warp) / 1e3')),
    ('tables and Figure 3', S('e7_analyze.py', '# Test 1: how far apart')),
 ]),
 't2': report.source_box([
    ('which lanes issued a store, per token', C('apply_trace_patch.py', 'TOKREC(token_idx)[8 + lane_idx] = dst_ptr != nullptr ? t_issue : 0;')),
    ('destination GPU of each lane', C('apply_trace_patch.py', 'TOKREC(token_idx)[24 + lane_idx] = stored_dst_rank_idx')),
    ('which warp handled the token (block, dispatch warp)', C('apply_trace_patch.py', 'TOKREC(token_idx)[0] = (static_cast<int64_t>(sm_idx) << 32) | dispatch_warp_idx;')),
    ('per-warp counts: tokens, stores, stores to GPU 4, remote stores', S('e7_analyze.py', 'tokens = np.bincount(gw')),
    ('least-squares fits, pooled R², table and Figure 4', S('e7_analyze.py', '# Test 2: does the warp')),
 ]),
 't3': report.source_box([
    ('block and dispatch-warp number of each warp record', C('apply_trace_patch.py', 'const int global_dispatch_warp = sm_idx * kNumDispatchWarps + dispatch_warp_idx;')),
    ('R² of the block means; within-block deviations; Figure 5', S('e7_analyze.py', '# Test 3: does the block')),
 ]),
 't4': report.source_box([
    ('read the physical SM number', C('apply_trace_patch.py', 'mov.u32 %0, %smid;')),
    ('store it in the warp record (high 32 bits) next to the block number', C('apply_trace_patch.py', '(static_cast<int64_t>(trace::smid()) << 32) | sm_idx')),
    ('per-SM levels, the two-run comparison, the rotation fit; Figures 6–8', S('e7_analyze.py', '# Test 4: block number or physical SM?')),
 ]),
 't5': report.source_box([
    ('iteration start and end stamps', C('apply_trace_patch.py', 'if (tr_on) t_slot_wait_start = trace::now();') + ', ' + C('apply_trace_patch.py', 'TOKREC(token_idx)[6] = t_issue;')),
    ('per-lane store issue stamps and destinations', C('apply_trace_patch.py', 'TOKREC(token_idx)[8 + lane_idx] = dst_ptr != nullptr ? t_issue : 0;') + ', ' + C('apply_trace_patch.py', 'TOKREC(token_idx)[24 + lane_idx] = stored_dst_rank_idx')),
    ('speed groups, time bins, rates; table and Figures 9–10', S('e7_analyze.py', '# Test 5: time course')),
 ]),
 'deepep': report.source_box([
    ('static token assignment: warp d of block b starts at token b + 16·d, stride 240', report.src(DE, 'const auto token_start = dispatch_warp_idx * kNumSMs + sm_idx;') + ', ' + report.src(DE, 'const auto token_stride = kNumDispatchWarps * kNumSMs;')),
    ('4 notify warps, then dispatch warps', report.src('csrc/kernels/ep/dispatch.hpp', 'constexpr int kNumNotifyWarps = 4;') + ', ' + report.src(DE, 'const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;')),
    ('number of dispatch warps chosen by shared-memory size (15 here)', report.src('csrc/kernels/ep/dispatch.hpp', 'num_dispatch_warps = std::min<int>(')),
    ('the bulk store of one token to one destination', report.src(DE, 'ptx::tma_store_1d(dst_ptr')),
    ('closing barrier: waits for every warp of every GPU', report.src(DE, '// Barrier to ensure data arrival') + ', ' + report.src(DE, 'comm::kDispatchTag1')),
 ]),
}


# =====================================================================================================
# Text
# =====================================================================================================
g5_early = G5['early']; g5n = GN[G5['ng']]
gain = {g: 1 - t5[g]['bound'] / t5[g]['last'] for g in range(4)}
nat1, nat3 = slow_sms_nat['ratio1_smid'], slow_sms_nat['ratio3_smid']
nb1, nb3 = slow_blocks_nat['ratio1_smid'], slow_blocks_nat['ratio3_smid']
gpu4_hot = {ra: statistics.median(f['lvl'] for f in fit if f['g'] == 0 and f['run']['ratio'] == ra) if any(f['g'] == 0 and f['run']['ratio'] == ra for f in fit) else None for ra in RATIOS}
lvl_gpu4_r3 = statistics.median(float(d['bm'].max() / d['bm'].min()) for run in runs if run['ratio'] == 3.0 for d in run['dispatches'] if d['rank'] == 0)
lvl_gpu4_r4 = statistics.median(float(d['bm'].max() / d['bm'].min()) for run in runs if run['ratio'] == 4.0 for d in run['dispatches'] if d['rank'] == 0)
lvl_gpu4_r1 = statistics.median(float(d['bm'].max() / d['bm'].min()) for run in r1_runs for d in run['dispatches'] if d['rank'] == 0)
local_frac_gpu4 = {ra: statistics.median(float(1 - d['remote'].sum() / d['stores'].sum()) for run in runs if run['ratio'] == ra for d in run['dispatches'] if d['rank'] == 0) for ra in RATIOS}
smid_disp = sum(len(r['dispatches']) for r in smid_runs)
run_rows = [[rname(r), f'{r["ratio"]:g}', str(r['seed']), 'yes' if r['has_smid'] else 'no', 'yes' if r['kineto'] else 'no', r['time']] for r in runs]
kmean = {ra: statistics.median(k for r in runs if r['ratio'] == ra for k in r['k_mean']) for ra in RATIOS}

body = f'''
<div class="callout"><b>How to read this report.</b> E7 asks why some dispatch warps finish much later than others on the same GPU. It runs <b>five separate tests</b> on the same recorded traces. Each test has its own section with the same parts: the question, the source code, the steps, what one number means, the results, the reasoning, a conclusion and the limits. A test's section uses only that test's numbers. Section 8 is the only place where results from different tests are put together; there every number is repeated with the name of its test.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · spread</td><td>How far apart do the 240 dispatch warps of one GPU finish?</td><td>Far. With uniform routing the last warp finishes {tail_r1 * 100:.0f} % of the data-plane time after the median warp. On GPU 5 the last warp needs {t1_gpu[1]["last"] / t1_gpu[1]["first"]:.1f} times as long as the first.</td></tr>
<tr><td>2 · the warp's own work</td><td>Do warps with more tokens or more stores finish later?</td><td>No. The work counts explain at most {r2_work_max:.1f} % of the spread. That is chance level.</td></tr>
<tr><td>3 · the block</td><td>Do warps of the same block finish together?</td><td>Yes. The block explains {r2b_all * 100:.0f} % of the spread. Inside a block, warps 3, 7 and 11 finish about {-dev_g3:.0f} µs earlier than the rest; with them split off, {r2b3_all * 100:.1f} %.</td></tr>
<tr><td>4 · the physical SM</td><td>Is the level set by the block number or by the physical SM the block runs on?</td><td>By the physical SM. Each GPU has its own fixed set of slow SMs.</td></tr>
<tr><td>5 · time course</td><td>Is a slow SM slow on its own, or only while the other SMs are also sending?</td><td>Only while the others send. When the faster SMs finish, the slow SMs speed up to about the same per-token time.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>GPU, SM, warp.</b> An H100 GPU has 132 <b>SMs</b> ("streaming multiprocessors"). An SM runs groups of 32 threads called <b>warps</b>. Each SM has four <b>warp schedulers</b>. A warp scheduler picks, every clock cycle, one of its warps to run the next instruction. The hardware gives each SM a number, which a program can read from the register <code>%smid</code>. We call it the <b>physical SM number</b>.</p>
<p><b>Block.</b> A kernel is started as a number of blocks. The DeepEP dispatch kernel starts 16 blocks here, numbered 0 to 15. Each block runs on its own SM. The block number is chosen by the program. The SM it lands on is chosen by the hardware.</p>
<p><b>TPC and GPC.</b> NVIDIA groups SMs in pairs called TPCs, and TPCs into larger groups called GPCs. The trace does not record the TPC or GPC of an SM. Where this report says that SMs 2k and 2k+1 form a pair, that is an assumption based on the numbering, not a measurement.</p>
<p><b>Dispatch warp, token loop, bulk store.</b> Each block has 4 notify warps and 15 dispatch warps (Figure 1). The notify warps count tokens. The dispatch warps send the tokens. A token is one row of 7,168 BF16 numbers plus a small header, 14,464 bytes in total. Dispatch warp d of block b handles the fixed list of tokens b + 16·d, b + 16·d + 240, b + 16·d + 480, and so on. With 4,096 tokens this gives 17 tokens to every warp, and 18 tokens to warp 0 of each block (4,096 = 17 × 240 + 16). For each token, the warp starts one <b>bulk store</b> (<code>cp.async.bulk</code>) to each GPU that needs the token: its own GPU and between zero and three other GPUs. A bulk store is done in the background by the SM. The warp later calls <code>wait_group</code>, which returns when the bytes have left the SM.</p>
<p><b>Routing and routing ratio.</b> Each token goes to 8 of 256 experts. The experts are spread over the four GPUs, 64 per GPU. The routing ratio says how much more traffic GPU 4 (the "hot" GPU) gets than the others. Ratio 1 means uniform routing: a token goes on average to {kmean[1.0]:.2f} GPUs. Ratio 3 means every token goes to GPU 4, and on average to {kmean[3.0]:.2f} GPUs in total.</p>
<p><b>Warp finish.</b> The time when a warp's last bulk store has left the SM (Figure 2). Times are measured from <b>time zero</b>, the moment the opening barrier of the kernel was released on that GPU. The <b>data plane</b> of a GPU is the time from time zero to the finish of its last warp.</p>
<p><b>R² (share of the spread explained).</b> Take the 240 finish times f of one GPU in one dispatch. The spread is the sum of (f − mean f)² over the warps. A model predicts a value f̂ for each warp. R² = 1 − Σ (f − f̂)² ÷ Σ (f − mean f)². R² = 100 % means the model predicts every warp exactly. R² = 0 % means it does no better than the mean. In this report the sums are added over all dispatches of a group before dividing ("pooled").</p>
{report.figure(bg_svg, 'Figure 1. How one GPU runs the dispatch. Each of the 16 SMs runs one block. Each block has 4 notify warps and 15 dispatch warps. Every dispatch warp sends its own fixed list of tokens. All SMs share the path from the SMs to the other GPUs.')}
{report.figure(timeline_svg, 'Figure 2. One dispatch on one GPU. All warps start at time zero. They finish at different times. The kernel can only end when the last warp on every GPU has finished.')}
<p><b>The question of E7.</b> Every warp starts at time zero and has almost the same amount of work. Yet some warps finish much later than others. The dispatch has to wait for the last one. What decides when a warp finishes: its own work (Test 2), the block it belongs to (Test 3), the physical SM under the block (Test 4), or what the other SMs are doing at the same time (Test 5)? If the cause is known before the kernel runs, the library could plan around it. If it is not, a tool must measure it.</p>

<h2>2. Setup shared by all five tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> Four H100 GPUs, host GPUs 4–7, connected by NVLink through NVSwitch. GPU 4 is DeepEP rank 0, GPU 5 is rank 1, and so on.</li>
<li><b>Kernel.</b> DeepEP's dispatch kernel with trace probes added by <code>common/apply_trace_patch.py</code>. A probe reads the GPU's nanosecond clock (<code>%globaltimer</code>, steps of 32 ns) and writes it to a trace buffer. The kernel logic is unchanged.</li>
<li><b>Workload.</b> 4,096 tokens per GPU, hidden size 7,168, top-8 of 256 experts, 16 SMs, DeepEP's own routing generator.</li>
<li><b>Dates.</b> The E2 runs were recorded on 2026-10-12, the E7 runs on 2026-10-13 (table below).</li>
</ul>
<h3>Steps of one run</h3>
<ol>
<li>Build the instrumented kernel.</li>
<li>Start four processes, one per GPU. Each draws random tokens and random routing with the given seed and routing ratio.</li>
<li>Run three untraced dispatches as warm-up.</li>
<li>Only in the E2 runs: time 20 untraced dispatches with the Kineto profiler. The E7 runs skip this step (<code>--no-kineto 1</code>).</li>
<li>Run three <b>traced dispatches</b>. Before and after each one, measure the clock offsets between the GPUs. Zero the trace buffer, run one dispatch, and copy the trace to the host.</li>
<li>Save all four GPUs' traces in one <code>.pt</code> file.</li>
</ol>
<p>One <b>dispatch</b> in this report means one GPU in one traced repeat. A run therefore gives 4 × 3 = 12 dispatches. Every test uses only stamps from the same GPU, so the clock offsets between GPUs are not needed.</p>
<h3>Runs used</h3>
{report.table(['run', 'routing ratio', 'seed', '%smid recorded', 'Kineto step', 'recorded'], run_rows)}
<p>The five E2 runs come from experiment E2 (<code>E2-incast-victim-flows/results/base_ratio*.pt</code>, the unmodified kernel variant). The runs <code>ratio1_seed1</code> to <code>ratio3_seed2</code> come from <code>e7_sweep.py</code>. The two runs <code>ratio1_smid</code> and <code>ratio3_smid</code> were recorded after the probe that stores <code>%smid</code> was added. They were started by hand with the same arguments as the sweep and seed 0 (the arguments are saved in the files). Their command is not in <code>e7_sweep.py</code>. In total: {len(runs)} runs, {N_DISP} dispatches, {N_DISP * 240:,} warp finish times.</p>
<h3>What is recorded for each warp</h3>
<ul>
<li><b>Warp record</b> (one per dispatch warp): the time it entered the token loop; the time after its final <code>wait_group</code> (the finish); its block number; and, in the two <code>_smid</code> runs, the physical SM number.</li>
<li><b>Token record</b> (one per token): which block and warp handled it; for each of the 8 lanes, the destination GPU and whether a store was started; and stamps at the boundaries of the loop iteration (used in Test 5).</li>
</ul>

<h2>3. Test 1 · How far apart do the warps of one GPU finish?</h2>
{SRC['t1']}
<h3>Steps</h3>
<ol>
<li>For each dispatch, take the 240 warp finish times f (µs after time zero).</li>
<li>Compute the first (smallest) f, the median, the 90th percentile, and the last (largest) f. The last f is the data plane of that GPU.</li>
<li>Compute the <b>tail share</b> = (last − median) ÷ last.</li>
<li>Compute the <b>closing wait</b> = the time from this GPU's last warp finish to the release of the closing barrier. It is the time this GPU waits for the other GPUs.</li>
<li>Report the median of each number over the 12 dispatches of a run (first table), and over the {N_R1_DISP} uniform-routing dispatches of each GPU (second table).</li>
</ol>
<h3>What one number means</h3>
<p>"Tail share {tail_r1 * 100:.0f} %" means: the last warp finished {tail_r1 * 100:.0f} % of the data-plane time after the median warp. If all warps had finished with the median warp, the data plane would have been {tail_r1 * 100:.0f} % shorter.</p>
<h3>Results</h3>
{report.table(['run', 'ratio', 'seed', 'first finish (µs)', 'median (µs)', 'p90 (µs)', 'last = data plane (µs)', 'tail share (%)', 'closing wait (µs)'], t1_rows, num_cols=(1, 2, 3, 4, 5, 6, 7, 8))}
<p>Uniform routing (ratio 1) only, by GPU, median of {N_R1_DISP // 4} dispatches per GPU:</p>
{report.table(['GPU', 'first finish (µs)', 'median (µs)', 'last (µs)', 'last ÷ first', 'tail share (%)', 'closing wait (µs)'], t1_gpu_rows, num_cols=(1, 2, 3, 4, 5, 6))}
{report.figure(fig_t1, 'Figure 3. Cumulative share of warps that have finished, against time. One curve is one dispatch (repeat 1). (a) The four GPUs with uniform routing. (b) GPU 5 at each routing ratio. Look at the shape: the curves rise in a few steep steps, not smoothly.')}
<h3>Reasoning</h3>
<ol>
<li>Every warp starts at time zero. Every warp has 17 or 18 tokens. So a large spread of finish times is not explained by start times or by the token count alone.</li>
<li>The spread is large: on GPU 5 the last warp needs {t1_gpu[1]["last"] / t1_gpu[1]["first"]:.1f} times as long as the first one.</li>
<li>The curves in Figure 3 rise in a few steep steps. Many warps finish at almost the same moment, then there is a gap, then the next group finishes. A smooth curve would be expected if each warp were delayed by independent random amounts. The steps suggest that warps finish in groups. Test 3 checks which groups.</li>
<li>The closing wait is largest on the GPUs whose last warp finishes earliest. These GPUs wait for GPU 5, whose last warp is the latest.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> The warps of one GPU finish far apart. With uniform routing the tail share is {tail_r1 * 100:.0f} %. On GPU 5 the last warp finishes at {t1_gpu[1]["last"]:.0f} µs and the first at {t1_gpu[1]["first"]:.0f} µs. The finish times form a few steps, not a smooth spread.</div>
<div class="warnbox"><b>Limits of Test 1.</b>
<ul>
<li>"Finish" means the bytes have left the SM. It is not the moment the bytes arrive at the other GPU. (E1, Test 1, showed that <code>wait_group</code> returns when the bytes have left the sending SM, without waiting for a reply from the receiver.)</li>
<li><b>Anomaly.</b> In the five E2 runs, the second traced repeat is shifted: the median warp finishes about {shift_e2:.0f} µs later than in the first repeat. The extra time sits in the first loop iteration of every warp (median first iteration {first_it[1]:.0f} µs, against {first_it[0]:.0f} µs and {first_it[2]:.0f} µs in the other two repeats, and {first_it_e7:.0f} µs in the E7 runs). We do not know the cause. Tests 2–4 compare warps inside one dispatch, so a shift of the whole dispatch does not affect them.</li>
</ul></div>

<h2>4. Test 2 · Do warps with more work finish later?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>For each warp, count from the token records: <b>tokens</b> (17 or 18); <b>stores</b> (the number of bulk stores started, one per destination GPU of each token); <b>hot stores</b> (stores to GPU 4); <b>remote stores</b> (stores to a GPU other than the warp's own).</li>
<li>For each dispatch separately, fit two straight-line models by least squares over its 240 warps:
<ul><li>Model 1: f = a + b·tokens.</li><li>Model 2: f = a + b·tokens + c·stores + d·hot stores + e·remote stores.</li></ul></li>
<li>Compute R² for each model, pooled over all dispatches with the same routing ratio.</li>
<li>Compare with the <b>chance level</b>. A model with p counts fitted to n = 240 random numbers explains on average p ÷ (n − 1) of their spread: {CH1:.1f} % for Model 1, {CH4:.1f} % for Model 2.</li>
<li>Check how strong the test is. Suppose every store took the same time t̄ = mean of (f ÷ stores) over the 240 warps. Then the store count alone would give finish times t̄ · stores. Compute the standard deviation of these predicted times and compare it with the standard deviation of the real finish times.</li>
</ol>
<h3>What one number means</h3>
<p>"R² = {t2[1.0]["r2"] * 100:.1f} %" (model 2, ratio 1) means: over all dispatches with ratio 1, the model's predictions remove {t2[1.0]["r2"] * 100:.1f} % of the sum of squared differences between the finish times and their mean. {100 - t2[1.0]["r2"] * 100:.1f} % remain.</p>
<h3>Results</h3>
{report.table(['ratio', 'dispatches', 'stores per warp: min / mean / max', 'hot stores per warp', 'remote stores per warp', 'R² model 1 (%)', 'R² model 2 (%)', 'std of real finish (µs)', 'std if finish ∝ stores (µs)'], t2_rows, num_cols=(1, 5, 6, 7, 8))}
{report.figure(fig_t2, f'Figure 4. (a) Each warp’s finish against the number of bulk stores it started, for one dispatch (GPU 5, run ratio1_smid, repeat 1). Points are shifted a little sideways so they do not hide each other. (b) R² of the two models at each routing ratio. Dotted lines: chance level ({CH1:.1f} % and {CH4:.1f} %).')}
<h3>Reasoning</h3>
<ol>
<li>If more work made a warp later, Figure 4(a) would show the points rising from left to right. They do not. Warps with the same store count are spread over the whole range of finish times.</li>
<li>Both models explain at most {r2_work_max:.1f} %. This is the size expected from chance alone. So the work counts carry no information about the finish time.</li>
<li>Is the test strong enough to see an effect? The work hardly varies between warps. If every store took the same time, the store count would spread the finish times by only about {t2[1.0]["sd_pred"]:.0f} µs (standard deviation) at ratio 1. The real spread is {t2[1.0]["sd_fin"]:.0f} µs. So even a perfect work model could explain only a small part of the spread. The test shows that the work differences are not the cause of the spread. It does not show that work never matters.</li>
<li>Skewed routing (ratio 1.5 to 4) does not change the result. Stores to the hot GPU 4 do not predict a later finish either.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> A warp's own work (tokens, stores, stores to the hot GPU, remote stores) does not explain when it finishes. The share explained is {r2_work_max:.1f} % or less, at every routing ratio, which is chance level.</div>
<div class="warnbox"><b>Limits of Test 2.</b> Only four GPUs, so a token has at most four destinations and the work varies little between warps. The models are straight lines. A dispatch with very uneven work per warp could behave differently.</div>

<h2>5. Test 3 · Do warps of the same block finish together?</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>For each dispatch, put the 240 warps into their 16 blocks (15 warps each).</li>
<li><b>Block model:</b> predict each warp's finish by the mean finish of its block. Compute R², pooled over the dispatches of each routing ratio. Chance level for 16 groups of 15: 15 ÷ 239 = {CH16:.1f} %.</li>
<li>Inside each block, compute each warp's <b>deviation</b> = its finish − the median finish of its block. Collect the deviations by dispatch-warp number d = 0 … 14, over all {N_DISP} dispatches × 16 blocks.</li>
<li>Because warps 3, 7 and 11 stand out in step 3, fit a second model: the mean of the block, computed separately for warps 3, 7, 11 and for the other 12 warps.</li>
</ol>
<h3>What one number means</h3>
<p>"Deviation {dev_med[3]:.0f} µs for warp 3" means: dispatch warp 3 finished {-dev_med[3]:.0f} µs before the median warp of the same block (median over all blocks of all dispatches).</p>
<h3>Results</h3>
{report.table(['ratio', 'dispatches', 'R² block (%)', 'R² block, split 3/7/11 vs rest (%)'], t3_rows, num_cols=(1, 2, 3))}
{report.figure(fig_t3, f'Figure 5. (a) Finish of each warp by block, one dispatch (GPU 5, run ratio1_smid, repeat 1). Orange diamonds: dispatch warps 3, 7 and 11. (b) Deviation from the block median by dispatch-warp number, all {N_DISP} dispatches; the bar is the median, the line spans the 10th to 90th percentile.')}
<h3>Reasoning</h3>
<ol>
<li>The block mean explains {r2b_all * 100:.0f} % of the spread over all {N_DISP} dispatches, far above the chance level of {CH16:.1f} %. Figure 5(a) shows why: the 15 warps of a block finish close together, and the blocks sit at a few distinct levels.</li>
<li>Inside a block, 12 of the 15 warps finish within about {within12:.0f} µs of each other (median over all blocks).</li>
<li>Dispatch warps 3, 7 and 11 finish about {-dev_g3:.0f} µs before their block's median, in all runs (Figure 5(b)). With this split the model explains {r2b3_all * 100:.1f} %.</li>
<li>Dispatch warp 0 finishes {dev_w0:.1f} µs after its block's median. It is the only warp with an 18th token. One average loop iteration takes about {iter_mean:.0f} µs at ratio 1, so the extra token costs much less than a full iteration. We do not explain this.</li>
<li><b>A possible reason for warps 3, 7 and 11 (not measured).</b> A block has 19 warps: notify warps 0–3, then dispatch warps 0–14 as warps 4–18. It is widely assumed, but not documented by NVIDIA, that warp w of a block runs on warp scheduler w mod 4. Then dispatch warps 3, 7 and 11 (warps 7, 11, 15) are the only dispatch warps on scheduler 3, which has 3 dispatch warps while the other schedulers have 4. Fewer warps sharing a scheduler could let each one go faster. The trace does not record the scheduler, so this stays a hypothesis.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> Warps of the same block finish together. The block explains {r2b_all * 100:.0f} % of the spread of finish times. Inside a block, dispatch warps 3, 7 and 11 are about {-dev_g3:.0f} µs early, and dispatch warp 0 is about {dev_w0:.0f} µs late.</div>
<div class="warnbox"><b>Limits of Test 3.</b> A block always runs on one SM, so this test cannot say whether the block number or the SM under it sets the level. Test 4 separates the two. The scheduler explanation for warps 3, 7 and 11 is not tested.</div>

<h2>6. Test 4 · Is the level set by the block number or by the physical SM?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>In the two <code>_smid</code> runs ({smid_disp} dispatches), each dispatch warp reads <code>%smid</code> when it enters its token loop and stores it in its warp record. This gives the physical SM of every block.</li>
<li>For each dispatch, compute the median finish of each block, and turn it into a <b>level</b> z = (block median − fastest block median) ÷ (slowest block median − fastest block median). z = 0 is the fastest block of that dispatch, z = 1 the slowest.</li>
<li>For each GPU, give each physical SM the median of its z over the {smid_disp // 4} dispatches of that GPU.</li>
<li><b>Two-run comparison on GPU 4.</b> On GPU 4, the two <code>_smid</code> runs placed blocks 8–15 on SMs 0–7 in a different order. Write down what each explanation predicts (Figure 7), then compare with the measurement (Figure 8).</li>
<li><b>Runs without <code>%smid</code>.</b> For each of the other {len(fit)} dispatches, assume blocks 0–7 sit on SMs {', '.join(map(str, FIRST8))} (as in every <code>_smid</code> dispatch) and blocks 8–15 sit on SMs 0–7 in a rotated order: block 8 + j on SM (j + k) mod 8. Try every k from 0 to 7, predict each block's level from the GPU's per-SM levels, and keep the k with the smallest largest error.</li>
</ol>
<h3>What one number means</h3>
<p>"Level {ZSM[1][126]:.2f} for SM 126 on GPU 5" means: in the median dispatch, the block on SM 126 finished {ZSM[1][126] * 100:.0f} % of the way from the fastest block to the slowest block of that dispatch.</p>
<h3>Results</h3>
<p>Block-to-SM placement in the {smid_disp} dispatches with <code>%smid</code> (blocks 0–7 | blocks 8–15):</p>
{report.table(['run', 'GPU', 'SM of block 0 … 7 | 8 … 15', 'same in all 3 repeats'], t4_map_rows)}
{report.figure(fig_t4_heat, f'Figure 6. Level of each physical SM, median over the {smid_disp // 4} dispatches of each GPU in the two _smid runs. 0 = as fast as the fastest block of that dispatch, 1 = as slow as the slowest.')}
{report.table(['GPU', 'levels', 'fastest SMs', 'slowest SMs', 'slowest ÷ fastest block (ratio 1)'], t4_lvl_rows, num_cols=(1, 4))}
{report.figure(pred4_svg, 'Figure 7. What each explanation predicts for the two runs on GPU 4.')}
{report.figure(fig_t4_nat, 'Figure 8. GPU 4, the two _smid runs: level of each block (median of 3 repeats). (a) Plotted by block number. (b) The same values plotted by the physical SM the block ran on.')}
<h3>Reasoning</h3>
<ol>
<li><b>Placement.</b> In all {smid_disp} dispatches the 16 blocks ran on the same 16 SMs: 124–131 and 0–7. Blocks 0–7 were always on SMs {', '.join(map(str, FIRST8))}. Blocks 8–15 were on SMs 0–7, but not always in the same order. Within a run, all three repeats used the same order.</li>
<li><b>Two-run comparison.</b> In run ratio1_smid the slow blocks among 8–15 on GPU 4 are blocks {', '.join(map(str, nb1))}. In run ratio3_smid they are blocks {', '.join(map(str, nb3))}. So the slow block numbers changed. But in both runs these slow blocks sat on the same SMs: {' and '.join(map(str, sorted(nat1)))} (run ratio1_smid), {' and '.join(map(str, sorted(nat3)))} (run ratio3_smid). Figure 8 shows this: by block number the two curves differ; by SM number they agree. This is Prediction B.</li>
<li><b>Per-SM levels.</b> Each GPU has a fixed set of slow SMs (Figure 6). GPUs 4 and 7 have two levels and the same pattern. GPUs 5 and 6 have three levels, and their patterns differ from each other and from GPUs 4 and 7. For example, SMs 128–131 are the slowest on GPU 5 but the fastest on GPU 6. The two SMs 2k and 2k+1 always have nearly the same level (largest difference {pair_diff:.2f}). On GPUs 5 and 6, groups of four SMs (128–131, and 4–7 or 0–3) share a level.</li>
<li><b>Runs without <code>%smid</code>.</b> {len(fit_ok)} of the {len(fit)} dispatches fit the per-SM levels of their GPU with a largest error of 0.2 or less, using a rotation k in {{{', '.join(map(str, rots))}}}. The {len(fit_bad)} that do not fit are all GPU 4 at ratio 4. There the blocks hardly differ (slowest ÷ fastest = {lvl_gpu4_r4:.2f}), so the level z is mostly noise. So all runs, including the E2 runs of the day before, agree with the same per-SM levels.</li>
<li>Different seeds change which tokens each warp sends. Different ratios change how many go where. The per-SM levels stayed the same. So the level is not a property of the tokens.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> A block's level is set by the physical SM it runs on, not by its block number. Each GPU has a fixed set of slow SMs. The set is not the same on all GPUs. All runs of both days agree with these sets. The slowest block takes {ratio_lvl[1]:.2f} times as long as the fastest on GPU 5, and about {statistics.median([ratio_lvl[0], ratio_lvl[2], ratio_lvl[3]]):.1f} times on the other three GPUs.</div>
<div class="warnbox"><b>Limits of Test 4.</b>
<ul>
<li>Only two runs recorded <code>%smid</code>. The placement of the other runs is inferred from the fit, not read.</li>
<li>Only 16 of the 132 SMs were used. We do not know how the other SMs behave or why the hardware picked these 16.</li>
<li>That SMs 2k and 2k+1 form a TPC, or that 128–131 belong to one GPC, is an assumption from the numbering. The trace does not show it.</li>
<li><b>Anomaly.</b> On GPU 4, the levels shrink as the routing ratio grows: slowest ÷ fastest block is {lvl_gpu4_r1:.2f} at ratio 1, {lvl_gpu4_r3:.2f} at ratio 3 and {lvl_gpu4_r4:.2f} at ratio 4. GPU 4 is the hot GPU, and the share of its stores that stay in its own memory grows from {local_frac_gpu4[1.0] * 100:.0f} % to {local_frac_gpu4[4.0] * 100:.0f} %. The other GPUs keep their levels. We have not tested why.</li>
</ul></div>

<h2>7. Test 5 · Is a slow SM slow on its own, or only while the other SMs are sending?</h2>
{SRC['t5']}
<p>Test 4 showed that some SMs are slow. There are two different kinds of "slow". Figure 9 draws what each one predicts.</p>
{report.figure(pred5_svg, 'Figure 9. Two predictions. A: the slow SM has a lower speed of its own; it stays slow to the end. B: all SMs compete for a limit they share, and the slow SMs get a smaller share; when the fast SMs stop, the slow ones speed up.')}
<h3>Steps</h3>
<ol>
<li>Use run ratio1_smid (uniform routing): 4 GPUs × 3 repeats.</li>
<li>For each dispatch, sort the 16 block medians and split them into <b>speed groups</b> wherever two neighbours differ by more than 40 µs. This gives the same groups as Test 4's levels: 2 groups on GPUs 4 and 7, 3 groups on GPUs 5 and 6, in every repeat.</li>
<li>For every token, compute the <b>iteration duration</b> = (stamp after its stores were started) − (stamp at the top of its loop iteration). It is the time the warp spent on that token. Note the time the iteration started.</li>
<li>For each speed group, put the iterations into 50 µs bins by their start time, and take the median duration per bin (only bins with at least 20 iterations). Pool the 3 repeats.</li>
<li>For the whole GPU, count the remote stores started in each 25 µs bin, using the per-lane start stamps. Multiply by 14,464 bytes and divide by the bin width to get the sending rate in GB/s.</li>
<li>Compute three windows per dispatch: <b>all sending</b> = from 20 µs to 20 µs before the fastest block's median finish; <b>after the fast group</b> = between the fast group's last block and the middle group's first block (GPUs 5 and 6 only); <b>slow group alone</b> = from 10 µs after the second-slowest group's last block to 30 µs before the slowest group's first block.</li>
</ol>
<h3>What one number means</h3>
<p>"Iteration duration {g5_early[G5['ng'] - 1]:.0f} µs" for the slow group of GPU 5 means: while all 16 SMs were sending, a dispatch warp on SMs 128–131 needed {g5_early[G5['ng'] - 1]:.0f} µs (median) from the top of one loop iteration to the moment its stores for that token had been started. "Remote rate {G5['rate_all']:.0f} GB/s" means: in that window, all SMs of GPU 5 together started {G5['rate_all']:.0f} GB of stores per second to the other three GPUs.</p>
<h3>Results</h3>
{report.table(['GPU', 'speed group', 'SMs', 'group finish (µs)', 'iteration while all send (µs)', 'remote GB/s per SM while all send', 'iteration when alone (µs)', 'remote GB/s per SM when alone'], t5_rows, num_cols=(3, 4, 5, 6, 7))}
{report.table(['GPU', 'remote GB/s, all 16 SMs sending', 'after the fast group finished', 'slow group alone'], t5_rate_rows, num_cols=(1, 2, 3))}
{report.figure(fig_t5, 'Figure 10. Median duration of one loop iteration against the time the iteration started, for each speed group; 3 repeats pooled. Dashed vertical lines: when the faster groups finished. Compare with Figure 9.')}
{report.figure(fig_t5_rate, 'Figure 11. Rate at which all SMs of each GPU together started stores to the other three GPUs, against time (median of 3 repeats).')}
<h3>Reasoning</h3>
<ol>
<li>While all SMs send, each group has a steady iteration duration. On GPU 5 it is {g5_early[0]:.0f} µs for the fast group, {g5_early[1]:.0f} µs for the middle group and {g5_early[2]:.0f} µs for the slow group.</li>
<li>When the fast group finishes (dashed line), the iteration duration of the other groups drops. When the middle group finishes, the slow group drops again. Alone, the slow group of GPU 5 needs {G5['late_slow']:.0f} µs per iteration, close to what the fast group needed at the start. The same happens on all four GPUs (Figure 10). This is Prediction B, not Prediction A.</li>
<li>The total rate tells the same story. On GPU 5, all 16 SMs together send about {G5['rate_all']:.0f} GB/s to the other GPUs. When the 4 fast SMs stop, the remaining 12 SMs still send about {G5['rate_mid']:.0f} GB/s (Figure 11, second table). The total did not drop, so the 12 SMs took over the share of the 4. This is what happens when a shared limit, not each SM's own speed, sets the total.</li>
<li>Per SM, the fast group sends about {G5['persm_all'][0]:.0f} GB/s while all send. The slow group sends {G5['persm_all'][G5['ng'] - 1]:.0f} GB/s per SM then, and {G5['persm_alone']:.0f} GB/s per SM when alone. So a "slow" SM is not limited to a low rate. It reaches about the rate of the fast SMs once it no longer competes.</li>
</ol>
<div class="finding"><b>Conclusion of Test 5.</b> The slow SMs are slow only while the other SMs are sending too. While all 16 SMs send, the GPU's total remote rate stays at about {statistics.median([t5[g]["rate_all"] for g in range(4)]):.0f} GB/s, and the slow SMs get a smaller part of it. When the faster SMs finish, the slow SMs speed up to about the per-token time of the fast SMs.</div>
<div class="warnbox"><b>Limits of Test 5.</b>
<ul>
<li>The test shows that the SMs share some limit and that the share is uneven. It does not show <i>what</i> is shared (for example the path from the SMs to the NVLink ports, the ports, or the links) or <i>how</i> the share is decided.</li>
<li>The rate counts stores when they are started, not when they arrive. Over 25 µs bins this is close to the rate at which bytes leave the SM.</li>
<li>One run with uniform routing only. Test 4's anomaly on GPU 4 at high ratios is not explained by this test: there the remote rate of GPU 4 stays as high as at ratio 1 while its levels nearly vanish.</li>
</ul></div>

<h2>8. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>The tail is large.</b> With uniform routing the last warp of a GPU finishes {tail_r1 * 100:.0f} % of the data plane after the median warp (Test 1). On GPU 5 the last warp needs {t1_gpu[1]["last"] / t1_gpu[1]["first"]:.1f} times as long as the first (Test 1).</li>
<li><b>It is not the work.</b> Tokens, stores and stores to the hot GPU explain at most {r2_work_max:.1f} % of the spread, which is chance level (Test 2).</li>
<li><b>It is where the warp runs.</b> The block explains {r2b_all * 100:.0f} % (Test 3). The block's level follows the physical SM, which is fixed per GPU and differs between GPUs (Test 4).</li>
<li><b>But a slow SM is not slow by itself.</b> It is slow only while the other SMs are sending; it speeds up when they finish, and the GPU's total remote rate stays about the same, about {statistics.median([t5[g]["rate_all"] for g in range(4)]):.0f} GB/s (Test 5). So the levels of Test 4 describe how a shared limit is divided between the SMs, not how fast each SM is.</li>
<li><b>What a better division of tokens could gain (an estimate from a model, not a measurement).</b> If the total remote rate of a GPU is fixed while all SMs send (Test 5), the data plane cannot be shorter than (remote bytes of that GPU) ÷ (that rate). For run ratio1_smid this lower limit is {", ".join(f"{t5[g]['bound']:.0f} µs on {GPU(g)}" for g in range(4))}, against measured last finishes of {", ".join(f"{t5[g]['last']:.0f}" for g in range(4))} µs (Test 5's data). So even a perfect division of tokens between SMs could shorten the data plane by at most about {", ".join(f"{gain[g] * 100:.0f} %" for g in range(4))} on GPUs 4–7. The local stores are left out of this estimate.</li>
<li><b>Within a block, the smaller effects</b> (warps 3, 7, 11 early by about {-dev_g3:.0f} µs; warp 0 late by about {dev_w0:.0f} µs; Test 3) are much smaller than the differences between SMs.</li>
<li><b>Open questions.</b> What is the shared limit, and why do some SMs get a smaller share? Why do the levels shrink on the hot GPU 4 at high ratios (Test 4)? Answering them needs new measurements (see the limits of Tests 4 and 5).</li>
</ol>
<p>A remark that combines this experiment with another one: E1 (Test 5) measured that one GPU can send at most about 352 GB/s into a single other GPU, reached with 8 SMs. Here, with all 16 SMs sending to three other GPUs at once, the total remote rate is lower, about {statistics.median([t5[g]["rate_all"] for g in range(4)]):.0f} GB/s (Test 5). Per destination GPU the rate here is only about a third of the total. So the limit here is not the path toward one GPU. Whether the total here and the 352 GB/s of E1 are the same limit is not known.</p>

<h2>9. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li>DeepEP gives each dispatch warp a fixed list of tokens before the kernel starts (warp d of block b starts at token b + 16·d with a stride of 240). Every warp gets nearly the same work. The measurements show that equal work does not give equal finish times: a warp on a disadvantaged SM finishes much later, and the closing barrier waits for it.</li>
<li>Because the disadvantage comes from sharing a limit (Test 5), a different division of tokens between SMs could shorten the tail only down to the bound in section 8, item 5. A dynamic division (warps take the next token from a shared counter) would adapt automatically. This has not been tried.</li>
<li>For observation: a single extra register read per warp (<code>%smid</code>) was enough to turn "block 2 is slow" into "SM 128 on GPU 5 is disadvantaged". The per-token stamps were enough to show that the disadvantage depends on what the other SMs are doing. Neither tells us where in the shared path the bytes wait.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Wrong: the levels were called a fixed "drain rate" of each TPC ("1.0, 1.2 or 1.4 times another's").</b> Test 5 shows that a slow SM speeds up when the other SMs finish. The levels describe how a shared limit is divided while all SMs send, not a fixed speed of each SM.</li>
<li><b>Wrong: "the ratio between the slowest and the fastest pair is about 1.4".</b> It is {ratio_lvl[1]:.2f} on GPU 5 and about {statistics.median([ratio_lvl[0], ratio_lvl[2], ratio_lvl[3]]):.1f} on GPUs 4, 6 and 7. The "1 : 1.2 : 1.4" levels fit GPU 6 only.</li>
<li><b>Bug fixed: "stores to the hot rank" counted the wrong thing.</b> The old script read bit 0 of the per-lane issue mask, which is lane 0, not GPU 4; "remote stores" had the same error. The counts now come from each lane's recorded destination. The conclusion of Test 2 does not change ({r2_work_max:.1f} % at most, chance level).</li>
<li><b>Imprecise: "the cooperative launch places the 16 blocks on the same physical SMs every time".</b> The same 16 SMs were used, and blocks 0–7 always had the same SMs. Blocks 8–15 changed order between runs. This change is what made the two-run comparison of Test 4 possible.</li>
<li><b>Imprecise: "the levels are identical across repeats, seeds and E0/E2 runs".</b> The per-block pattern is not identical between runs; the per-SM levels are (Test 4). E0 runs are not used in this report.</li>
<li><b>Not supported: "in two GPCs", "the TPC's drain rate", "upstream of the ports".</b> The trace records SM numbers only; TPC and GPC grouping is assumed from the numbering, and where the shared limit sits is unknown.</li>
<li><b>Wrong estimate: "the data plane would shrink towards the fast level, up to about 30 %".</b> Under a shared limit the bound is {", ".join(f"{gain[g] * 100:.0f} %" for g in range(4))} on GPUs 4–7 (section 8), and it is a model estimate.</li>
<li><b>Mislabelled: "R² block (SM pair)".</b> A block is one SM. The block R² is now explained with its formula and its chance level ({CH16:.1f} %); the work R² values are compared with their chance level ({CH1:.1f} % and {CH4:.1f} %).</li>
<li><b>Added:</b> the strength check of Test 2, the within-block pattern (warps 3, 7, 11 early; warp 0 late), the time-course test (Test 5), the anomaly on GPU 4 at high ratios, and the shifted second repeat of the E2 runs.</li>
<li><b>Removed:</b> the comparison with numbers from E0 before they were explained, and references to "the frame of the analysis note". The method is now a list of steps, and the table no longer repeats the data plane twice.</li>
</ol></div>
'''
meta = f"experiment E7 · {len(runs)} runs, {N_DISP} dispatches · 4 × H100 on host GPUs 4–7 · scripts: e7_sweep.py, e7_analyze.py (plus E2 base runs)"
html = report.page('E7 · Why do some dispatch warps finish late?',
                   'Five tests on the recorded traces: how far apart the warps finish, whether their work, their block, their physical SM or the other SMs decide it.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'), len(html) // 1024, 'KB')
