"""Build report.html for E6 from results/*.pt.

E6 delays rank 0 (GPU 4) by a known amount right before a traced DeepEP dispatch and looks at what the
other three GPUs see. The sweep (e6_sweep.py) produced eight runs. The report groups them into four tests:

  Test 1  all eight runs        do the aligned stamps name the late rank and explain every barrier wait?
  Test 2  GPU-side delay sweep  how much of a delay on GPU 4's GPU do the other GPUs pay?
  Test 3  same 100 us, two ways host-side vs GPU-side delay: what the others pay, and can host stamps tell them apart?
  Test 4  256 tokens            how large a share of a short dispatch does the wait become?

Each test section uses only its own runs' numbers. Section 8 combines them and restates each number with its test.
"""
import glob, os, sys, statistics as st, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, traceload as TLD
from viz import PALETTE, INK, MUTED

HOST_GPU = [4, 5, 6, 7]                       # rank r runs on host GPU 4 + r (sweep.py default CUDA_VISIBLE_DEVICES)
G = lambda r: f'GPU {HOST_GPU[r]}'
PEERS = [1, 2, 3]                             # the on-time ranks (GPUs 5-7)
PEERS_TXT = 'GPUs 5–7'


def host_to_gpu(host, h_ns, base):
    """Map a host perf_counter_ns stamp onto this rank's GPU clock: linear interpolation between the two
    (host, GPU) samples taken before the barrier (map0) and after the synchronize (map1) of the same repeat.
    Returned relative to the integer `base` (ns): raw clock values are ~1.8e18 ns, where float64 resolves only 256 ns."""
    (h0, g0, _), (h1, g1, _) = host['map0'], host['map1']
    slope = 1.0 if h1 == h0 else (g1 - g0) / (h1 - h0)
    return (g0 - base) + (h_ns - h0) * slope


# =====================================================================================================
# Load: one record per (run, repeat, rank); every GPU stamp is put on GPU 4's clock (rank 0)
# =====================================================================================================
RUNS = {}
for f in sorted(glob.glob(os.path.join(HERE, 'results', '*.pt'))):
    run = TLD.load(f); a = run['args']; name = os.path.basename(f)[:-3]
    reps = []
    for i in range(run['nrep']):
        rec = {}
        off0 = run['ranks'][0]['reps'][i]['off']                # off0[r] = clock of rank r - clock of rank 0 (ns, mean of the two calibrations)
        base = TLD.phase_durations(run['ranks'][0]['reps'][i])['entry']   # integer reference: GPU 4's entry stamp of this repeat
        for r in range(run['NR']):
            rp = run['ranks'][r]['reps'][i]; ph = TLD.phase_durations(rp); h = rp['host']
            # same as traceload.to_rank0_clock (value - off0[r]), but relative to `base` so that float64 keeps ns precision
            g0 = lambda v, r=r: (v - base) - (off0[r] if r else 0.0)
            rec[r] = dict(
                call=host_to_gpu(h, h['call'], base) - (off0[r] if r else 0.0),   # host call stamp -> this GPU's clock -> GPU 4's clock (ns from base)
                callH=h['call'],                               # raw host stamp (CLOCK_MONOTONIC, shared by all processes)
                hb=max(h['map0'][2], h['map1'][2]),            # half-width of the tightest host bracket (ns)
                entry=g0(ph['entry']), arrive=g0(ph['open_arrive']), release=g0(ph['open_release']),
                last_warp=g0(ph['last_warp_done']), close_release=g0(ph['close_release']), end=g0(ph['end']),
                wait=ph['A_wait_us'], open_us=ph['A_us'], data=ph['data_us'], ewait=ph['E_wait_us'], span=ph['span_us'], F=ph['F_us'])
            rec[r]['c2e'] = (rec[r]['entry'] - rec[r]['call']) / 1e3
        last = max(rec, key=lambda r: rec[r]['arrive'])
        for r in rec:
            rec[r]['rel_minus_last'] = (rec[r]['release'] - rec[last]['arrive']) / 1e3
        reps.append(dict(rec=rec, last=last))
    clocks = run['raw']['ranks'][0]['clocks']
    drift, tri = [], []
    for c in clocks:
        drift += [abs(c['after']['offset'][k] - v) for k, v in c['before']['offset'].items()]
        o = {k: (v + c['after']['offset'][k]) / 2 for k, v in c['before']['offset'].items()}
        tri += [abs(o[(x, y)] + o[(y, z)] - o[(x, z)]) for x in range(4) for y in range(4) for z in range(4) if len({x, y, z}) == 3]
    RUNS[name] = dict(name=name, X=float(a['skew_us']), mode=a['skew_mode'], tok=a['num_tokens'], reps=reps,
                      time=run['raw']['time'], drift=drift, tri=tri)

ORDER = ['gpu_0', 'gpu_20', 'gpu_100', 'gpu_500', 'gpu_2000', 'host_100', 'gpu_0_tok256', 'gpu_100_tok256']
assert all(n in RUNS for n in ORDER), sorted(RUNS)
NREP = len(RUNS['gpu_0']['reps'])
SWEEP = ['gpu_0', 'gpu_20', 'gpu_100', 'gpu_500', 'gpu_2000']


def label(n):
    c = RUNS[n]
    d = 'no delay' if c['X'] == 0 else f'{c["X"]:.0f} µs on the {"GPU" if c["mode"] == "gpu" else "host"}'
    return d + ('' if c['tok'] == 4096 else ', 256 tokens')


def vals(n, key, ranks):
    """All values of `key` over repeats x ranks (us for durations)."""
    return [rp['rec'][r][key] for rp in RUNS[n]['reps'] for r in ranks]


def med(n, key, ranks): return st.median(vals(n, key, ranks))
def mean(n, key, ranks): return float(np.mean(vals(n, key, ranks)))
def rng(n, key, ranks):
    v = vals(n, key, ranks); return f'{min(v):.1f}–{max(v):.1f}'


def pair(n, fn, ranks=PEERS):
    """fn(rec, r) over repeats x ranks -> list."""
    return [fn(rp['rec'], r) for rp in RUNS[n]['reps'] for r in ranks]


entry_lag = lambda rec, r: (rec[0]['entry'] - rec[r]['entry']) / 1e3     # GPU 4 entry minus this peer's entry (us)
call_lag = lambda rec, r: (rec[0]['call'] - rec[r]['call']) / 1e3        # same for the mapped host call stamps
call_lagH = lambda rec, r: (rec[0]['callH'] - rec[r]['callH']) / 1e3     # same on the raw host clock
c2e_diff = lambda rec, r: rec[0]['c2e'] - rec[r]['c2e']                  # GPU 4 call->entry minus this peer's call->entry

# =====================================================================================================
# Setup-level clock checks (all eight runs)
# =====================================================================================================
all_hb = [rp['rec'][r]['hb'] / 1e3 for n in ORDER for rp in RUNS[n]['reps'] for r in range(4)]
all_drift = [d for n in ORDER for d in RUNS[n]['drift']]
all_tri = [d for n in ORDER for d in RUNS[n]['tri']]
xcheck = [abs(call_lag(rp['rec'], r) - call_lagH(rp['rec'], r)) for n in ORDER for rp in RUNS[n]['reps'] for r in PEERS]
t_first, t_last = min(RUNS[n]['time'] for n in ORDER), max(RUNS[n]['time'] for n in ORDER)

# =====================================================================================================
# Test 1: who arrived last, and does each wait equal (last arrival - own arrival) + a small constant?
# =====================================================================================================
t1_rows = []
for n in ORDER:
    lasts = [rp['last'] for rp in RUNS[n]['reps']]
    who = ', '.join(f'{G(r)} ×{lasts.count(r)}' for r in sorted(set(lasts), key=lambda r: -lasts.count(r)))
    rml = vals(n, 'rel_minus_last', range(4))
    t1_rows.append([label(n), who, f'{min(rml):.1f}', f'{st.median(rml):.1f}', f'{max(rml):.1f}',
                    f'{med(n, "wait", [0]):.1f}', f'{med(n, "wait", PEERS):.1f}'])
rml_all = [v for n in ORDER for v in vals(n, 'rel_minus_last', range(4))]
spread_in_rep = [max(rp['rec'][r]['rel_minus_last'] for r in range(4)) - min(rp['rec'][r]['rel_minus_last'] for r in range(4)) for n in ORDER for rp in RUNS[n]['reps']]
g4_last_big = {n: sum(rp['last'] == 0 for rp in RUNS[n]['reps']) for n in ORDER}
ex_rml = st.median(rp['rec'][2]['rel_minus_last'] for rp in RUNS['gpu_500']['reps'])

# Figure 3: timeline of one repeat of the 500 us GPU-side run (the repeat with the median peer wait)
show = 'gpu_500'
ws = [st.median(rp['rec'][r]['wait'] for r in PEERS) for rp in RUNS[show]['reps']]
show_i = int(np.argsort(ws)[len(ws) // 2]); rec = RUNS[show]['reps'][show_i]['rec']
ex_w = rec[1]['wait']; ex_a = (rec[0]['arrive'] - rec[1]['arrive']) / 1e3
t0 = min(min(rec[r]['call'] for r in range(4)), min(rec[r]['entry'] for r in range(4)))
f, ax = viz.fig(9.0, 3.4)
segs = [('opening barrier (entry → release)', 'entry', 'release', PALETTE[3]), ('data plane', 'release', 'last_warp', PALETTE[0]),
        ('closing wait', 'last_warp', 'close_release', PALETTE[1])]
for r in range(4):
    for lbl, ka, kb, col in segs:
        xa, xb = (rec[r][ka] - t0) / 1e3, (rec[r][kb] - t0) / 1e3
        ax.barh(r, xb - xa, left=xa, color=col, height=0.5, label=lbl if r == 0 else None)
    ax.plot([(rec[r]['call'] - t0) / 1e3], [r], marker='|', color=INK, markersize=16, mew=2, ls='none', label='host call stamp' if r == 0 else None)
ax.set_yticks(range(4)); ax.set_yticklabels([G(0) + ' (delayed)'] + [G(r) for r in PEERS]); ax.invert_yaxis()
ax.set_ylim(3.6, -1.3)
ax.set_xlabel('µs from the earliest host call stamp (GPU 4 clock)')
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
fig_t1_tl = viz.to_svg(f)

# Figure 4: release - last arrival, every rank and repeat of every run
f, ax = viz.fig(9.0, 3.2)
for k, n in enumerate(ORDER):
    for r in range(4):
        y = [rp['rec'][r]['rel_minus_last'] for rp in RUNS[n]['reps']]
        ax.scatter(k + (r - 1.5) * 0.12 + np.zeros(len(y)), y, s=14, color=PALETTE[r], label=G(r) if k == 0 else None, zorder=3)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([label(n).replace(' on the ', '\n').replace(', 256', '\n256') for n in ORDER], fontsize=8)
ax.set_ylim(0, 6); ax.set_ylabel('release − last arrival (µs)')
ax.legend(fontsize=8, loc='lower right', ncol=4, frameon=False)
fig_t1_strip = viz.to_svg(f)

# =====================================================================================================
# Test 2: GPU-side delay sweep
# =====================================================================================================
W0 = med('gpu_0', 'wait', PEERS)
t2 = {}
for n in SWEEP:
    X = RUNS[n]['X']; W = med(n, 'wait', PEERS)
    per_rep = [st.median(rp['rec'][r]['wait'] for r in PEERS) - W0 for rp in RUNS[n]['reps']]     # C per repeat
    t2[n] = dict(X=X, W=W, C=W - W0, H=X - (W - W0), Crep=per_rep, Hrep=[X - c for c in per_rep],
                 c2e0=med(n, 'c2e', [0]), c2ep=med(n, 'c2e', PEERS), w0=med(n, 'wait', [0]))
H_big = st.median([h for n in ('gpu_500', 'gpu_2000') for h in t2[n]['Hrep']])
H_lo = min(h for n in ('gpu_500', 'gpu_2000') for h in t2[n]['Hrep']); H_hi = max(h for n in ('gpu_500', 'gpu_2000') for h in t2[n]['Hrep'])
t2_rows = [[f'{t2[n]["X"]:.0f}', f'{t2[n]["W"]:.1f}', rng(n, 'wait', PEERS), f'{t2[n]["w0"]:.1f}', f'{t2[n]["C"]:+.1f}',
            ('—' if t2[n]['X'] == 0 else f'{t2[n]["H"]:.0f}'), f'{t2[n]["c2e0"]:.1f}', f'{t2[n]["c2ep"]:.1f}'] for n in SWEEP]

# decomposition of X - W for the two large delays (means over 3 peers x 5 repeats; the identity is exact for means)
def decomp(n):
    X = RUNS[n]['X']; rows = []
    for rp in RUNS[n]['reps']:
        rc = rp['rec']
        for r in PEERS:
            d = X - rc[0]['c2e']
            rows.append(dict(c2e_p=rc[r]['c2e'], d=d, dcall=call_lag(rc, r), base=(rc[r]['release'] - rc[0]['arrive']) / 1e3,
                             eps=((rc[r]['arrive'] - rc[r]['entry']) - (rc[0]['arrive'] - rc[0]['entry'])) / 1e3, notpaid=X - rc[r]['wait']))
    m = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    m['check'] = m['d'] + m['c2e_p'] - m['dcall'] - m['base'] + m['eps']
    m['W0mean'] = mean('gpu_0', 'wait', PEERS); m['H'] = m['notpaid'] + m['W0mean']
    return m
DEC = {n: decomp(n) for n in ('gpu_500', 'gpu_2000')}
for n, m in DEC.items():
    assert abs(m['check'] - m['notpaid']) < 1e-6, (n, m)

dec_rows = []
for key, txt, sign in [('c2e_p', f'call → entry on {PEERS_TXT} (their normal launch time)', '+'),
                       ('d', 'head start of the spin kernel: X − (call → entry on GPU 4)', '+'),
                       ('dcall', 'GPU 4 calls later than the peer: call(GPU 4) − call(peer)', '−'),
                       ('base', 'barrier base cost: release(peer) − arrive(GPU 4)', '−'),
                       ('eps', 'difference of (arrive − entry) between the peer and GPU 4', '+')]:
    dec_rows.append([f'{sign} {txt}'] + [f'{DEC[n][key]:.1f}' for n in DEC])
dec_rows.append(['<b>= X − W: the part of X the peers did not wait</b>'] + [f'<b>{DEC[n]["notpaid"]:.1f}</b>' for n in DEC])
dec_rows.append([f'+ mean peer wait with no delay, W(0)'] + [f'{DEC[n]["W0mean"]:.1f}' for n in DEC])
dec_rows.append(['<b>= hidden part H = X − (W − W(0))</b>'] + [f'<b>{DEC[n]["H"]:.1f}</b>' for n in DEC])

# Figure 5: extra wait vs delay, with the two predictions
f, axs = viz.fig(9.4, 3.6, ncols=2)
for ax, xmax in zip(axs, (2150, 130)):
    xx = np.linspace(0, xmax, 300)
    ax.plot(xx, xx, color=MUTED, lw=1.2, ls='--')
    ax.plot(xx, np.maximum(0, xx - H_big), color=PALETTE[1], lw=1.4)
    for n in SWEEP:
        X = t2[n]['X']
        if X > xmax: continue
        ax.scatter([X] * len(t2[n]['Crep']), t2[n]['Crep'], s=14, color=PALETTE[0], alpha=0.55, zorder=3)
        ax.scatter([X], [t2[n]['C']], s=46, marker='D', color=PALETTE[0], zorder=4)
    ax.set_xlabel('injected delay X on GPU 4 (µs)'); ax.set_ylabel('extra wait C on GPUs 5–7 (µs)')
axs[0].set_title('(a) All delays'); axs[1].set_title('(b) Small delays only')
axs[0].annotate('prediction "paid in full": C = X', (1300, 1300), xytext=(-8, 6), textcoords='offset points', ha='right', fontsize=8, color=MUTED)
axs[0].text(880, 380, f'prediction "launch time hidden":\nC = max(0, X − {H_big:.0f})', ha='left', va='center', fontsize=8, color=PALETTE[1])
axs[1].annotate('C = X', (95, 95), xytext=(-6, 4), textcoords='offset points', ha='right', fontsize=8, color=MUTED)
axs[1].annotate(f'C = max(0, X − {H_big:.0f})', (125, 125 - H_big), xytext=(-4, 10), textcoords='offset points', ha='right', fontsize=8, color=PALETTE[1])
axs[1].set_ylim(-20, 130)
fig_t2 = viz.to_svg(f)

# Figure 6: decomposition (horizontal waterfall) for X = 500 and 2000
f, axs = viz.fig(9.4, 3.4, ncols=2, sharey=True)
names = ['peers: call → entry', 'spin head start', 'GPU 4 calls later', 'barrier base cost', 'arrive − entry diff.', '= X − W (not waited)', 'W(0)', '= H (hidden)']
for ax, n in zip(axs, DEC):
    m = DEC[n]; steps = [m['c2e_p'], m['d'], -m['dcall'], -m['base'], m['eps']]
    x = 0
    for k, s in enumerate(steps):
        ax.barh(k, s, left=x, color=PALETTE[2] if s >= 0 else PALETTE[7], height=0.6); x += s
    ax.barh(5, m['notpaid'], color=PALETTE[0], height=0.6)
    ax.barh(6, m['W0mean'], left=m['notpaid'], color=PALETTE[2], height=0.6)
    ax.barh(7, m['H'], color=PALETTE[0], height=0.6)
    for k, v in enumerate(steps + [m['notpaid'], m['W0mean'], m['H']]):
        right = (sum(steps[:k + 1]) if k < 5 else (m['notpaid'] if k == 5 else (m['notpaid'] + m['W0mean'] if k == 6 else m['H'])))
        ax.annotate(f'{v:+.1f}' if k < 5 or k == 6 else f'{v:.1f}', (max(right, right - v if v < 0 else right), k), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
    ax.set_xlim(0, 118); ax.set_title(f'X = {RUNS[n]["X"]:.0f} µs'); ax.set_xlabel('µs (mean of 15 values)')
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names, fontsize=8.5); axs[0].invert_yaxis()
fig_t2_dec = viz.to_svg(f)

# Figure 7: data plane per GPU and kernel span vs delay (categorical x)
f, axs = viz.fig(9.4, 3.3, ncols=2)
xs = np.arange(len(SWEEP)); xl = [f'{t2[n]["X"]:.0f}' for n in SWEEP]
for r in range(4):
    axs[0].plot(xs, [med(n, 'data', [r]) for n in SWEEP], marker='o', color=PALETTE[r])
    viz.end_label(axs[0], xs[-1], med(SWEEP[-1], 'data', [r]), G(r), PALETTE[r])
axs[0].set_ylim(0, 700); axs[0].set_title('(a) Data plane, each GPU'); axs[0].set_ylabel('µs (median of 5 repeats)')
axs[1].plot(xs, [med(n, 'span', [0]) for n in SWEEP], marker='o', color=PALETTE[0])
axs[1].plot(xs, [med(n, 'span', PEERS) for n in SWEEP], marker='o', color=PALETTE[1])
viz.end_label(axs[1], xs[-1], med(SWEEP[-1], 'span', [0]), 'GPU 4', PALETTE[0])
viz.end_label(axs[1], xs[-1], med(SWEEP[-1], 'span', PEERS), 'GPUs 5–7', PALETTE[1])
axs[1].set_title('(b) Kernel span'); axs[1].set_ylabel('µs (median)')
for ax in axs:
    ax.set_xticks(xs); ax.set_xticklabels(xl); ax.set_xlabel('injected delay X on GPU 4 (µs)')
fig_t2_data = viz.to_svg(f)
data_rows = [[G(r)] + [f'{med(n, "data", [r]):.1f}' for n in SWEEP] + [f'{max(med(n, "data", [r]) for n in SWEEP) - min(med(n, "data", [r]) for n in SWEEP):.1f}'] for r in range(4)]
data_rows.append([f'closing wait, {PEERS_TXT}'] + [f'{med(n, "ewait", PEERS):.1f}' for n in SWEEP] + ['—'])
data_rows.append([f'kernel span, {G(0)}'] + [f'{med(n, "span", [0]):.0f}' for n in SWEEP] + ['—'])
data_rows.append([f'kernel span, {PEERS_TXT}'] + [f'{med(n, "span", PEERS):.0f}' for n in SWEEP] + ['—'])
c2e_first = {n: st.median(RUNS[n]['reps'][0]['rec'][r]['c2e'] for r in PEERS) for n in ORDER}
c2e_rest = {n: st.median(rp['rec'][r]['c2e'] for rp in RUNS[n]['reps'][1:] for r in PEERS) for n in ORDER}

# =====================================================================================================
# Test 3: host-side vs GPU-side delay of 100 us
# =====================================================================================================
T3 = ['gpu_0', 'gpu_100', 'host_100']
t3 = {n: dict(L=float(np.mean(pair(n, entry_lag))), CL=float(np.mean(pair(n, call_lag))), CLH=float(np.mean(pair(n, call_lagH))),
              D=float(np.mean(pair(n, c2e_diff))), Lm=st.median(pair(n, entry_lag)), CLm=st.median(pair(n, call_lagH)), Dm=st.median(pair(n, c2e_diff)),
              W=med(n, 'wait', PEERS), w0=med(n, 'wait', [0]), c2e0=med(n, 'c2e', [0]), c2ep=med(n, 'c2e', PEERS)) for n in T3 + ['gpu_500', 'gpu_2000']}
t3_rows = [[label(n), f'{t3[n]["CLm"]:+.1f}', f'{t3[n]["Dm"]:+.1f}', f'{t3[n]["Lm"]:+.1f}', f'{t3[n]["c2e0"]:.1f}', f'{t3[n]["c2ep"]:.1f}', f'{t3[n]["W"]:.1f}', f'{t3[n]["w0"]:.1f}']
           for n in T3 + ['gpu_500', 'gpu_2000']]
f, axs = viz.fig(9.4, 3.5, ncols=2, gridspec_kw=dict(width_ratios=[1.6, 1]))
ax = axs[0]; w = 0.26; xs = np.arange(len(T3))
for k, (key, fn, col, lab) in enumerate([('CL', call_lag, PALETTE[3], 'call lag (host side)'), ('D', c2e_diff, PALETTE[6], 'call → entry difference'), ('L', entry_lag, PALETTE[0], 'entry lag = sum')]):
    ax.bar(xs + (k - 1) * w, [t3[n][key] for n in T3], width=w, color=col, label=lab)
    for j, n in enumerate(T3):
        y = pair(n, fn); ax.scatter(np.full(len(y), j + (k - 1) * w), y, s=6, color=INK, alpha=0.45, zorder=3)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([label(n) for n in T3], fontsize=8.5); ax.set_ylabel('GPU 4 minus peer (µs)')
ax.set_ylim(-45, 135); ax.legend(fontsize=8, loc='upper left', frameon=False)
ax.set_title('(a) GPU 4 minus each peer')
ax = axs[1]
for j, n in enumerate(T3):
    y = vals(n, 'wait', PEERS); ax.scatter(np.full(len(y), j), y, s=12, color=PALETTE[0], alpha=0.6, zorder=3)
    ax.scatter([j], [st.median(y)], s=46, marker='D', color=PALETTE[0], zorder=4)
ax.set_xticks(range(len(T3))); ax.set_xticklabels([label(n).replace(' on the ', '\n') for n in T3], fontsize=8.5)
ax.set_ylim(0, 120); ax.set_ylabel('wait on GPUs 5–7 (µs)'); ax.set_title('(b) Peers\' wait')
fig_t3 = viz.to_svg(f)

# =====================================================================================================
# Test 4: 256 tokens
# =====================================================================================================
T4 = ['gpu_0_tok256', 'gpu_100_tok256']
t4 = {n: dict(W=med(n, 'wait', PEERS), w0=med(n, 'wait', [0]), open_=med(n, 'open_us', PEERS), data=med(n, 'data', PEERS), ew=med(n, 'ewait', PEERS),
              F=med(n, 'F', PEERS), span=med(n, 'span', PEERS), span0=med(n, 'span', [0]), c2ep=med(n, 'c2e', PEERS), c2e0=med(n, 'c2e', [0]),
              share=st.median([rp['rec'][r]['open_us'] / rp['rec'][r]['span'] for rp in RUNS[n]['reps'] for r in PEERS]),
              shareW=st.median([rp['rec'][r]['wait'] / rp['rec'][r]['span'] for rp in RUNS[n]['reps'] for r in PEERS])) for n in T4}
C4 = t4['gpu_100_tok256']['W'] - t4['gpu_0_tok256']['W']; H4 = RUNS['gpu_100_tok256']['X'] - C4
t4_rows = [[label(n), f'{t4[n]["W"]:.1f}', rng(n, 'wait', PEERS), f'{t4[n]["open_"]:.1f}', f'{t4[n]["data"]:.1f}', f'{t4[n]["ew"]:.1f}', f'{t4[n]["span"]:.1f}',
            f'{100 * t4[n]["shareW"]:.0f} %', f'{t4[n]["span0"]:.1f}', f'{t4[n]["c2ep"]:.1f}'] for n in T4]
f, ax = viz.fig(9.0, 2.6)
rows4 = [('no delay: GPUs 5–7', 'gpu_0_tok256', PEERS), ('100 µs on the GPU: GPUs 5–7', 'gpu_100_tok256', PEERS), ('100 µs on the GPU: GPU 4', 'gpu_100_tok256', [0])]
for k, (lab, n, rk) in enumerate(rows4):
    parts = [med(n, 'open_us', rk), med(n, 'data', rk), med(n, 'ewait', rk)]
    x = 0
    for j, (p, col, nm) in enumerate(zip(parts, [PALETTE[3], PALETTE[0], PALETTE[1]], ['opening barrier (entry → release)', 'data plane', 'closing wait'])):
        ax.barh(k, p, left=x, color=col, height=0.55, label=nm if k == 0 else None)
        if p > 6: ax.annotate(f'{p:.0f}', (x + p / 2, k), ha='center', va='center', fontsize=8, color='white')
        x += p
ax.set_yticks(range(len(rows4))); ax.set_yticklabels([r[0] for r in rows4], fontsize=8.5); ax.invert_yaxis()
ax.set_ylim(2.5, -1.4); ax.set_xlabel('µs (median of each part)')
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
fig_t4 = viz.to_svg(f)

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
bg_svg = '''<svg viewBox="0 0 880 500" role="img" aria-label="How the injected delay reaches the kernel. A: in GPU mode the host launches a spin kernel and then calls dispatch at once, so the spin runs while the host prepares the dispatch launch. B: in host mode the host busy-waits first and only then calls dispatch. C: an on-time GPU enters the kernel and waits in the opening barrier until GPU 4 arrives.">
<text x="20" y="20" class="head">A · GPU mode: GPU 4's GPU is busy (a spin kernel of X µs)</text>
<text x="20" y="64" class="small">GPU 4 host</text><text x="20" y="100" class="small">GPU 4 GPU</text>
<line x1="110" y1="60" x2="860" y2="60" class="ln-mut"/><line x1="110" y1="96" x2="860" y2="96" class="ln-mut"/>
<rect x="115" y="48" width="70" height="24" rx="4" class="box-type"/><text x="150" y="64" text-anchor="middle" class="small">launch spin</text>
<rect x="190" y="48" width="80" height="24" rx="4" class="box"/><text x="230" y="64" text-anchor="middle" class="small">zero_, Python</text>
<path d="M275 42 L275 76" class="ln"/><text x="275" y="38" text-anchor="middle" class="small">call</text>
<rect x="280" y="48" width="210" height="24" rx="4" class="box-acc"/><text x="385" y="64" text-anchor="middle" class="small">buffer.dispatch: prepare and launch</text>
<rect x="125" y="84" width="470" height="24" rx="4" class="box-warn"/><text x="360" y="100" text-anchor="middle" class="small">spin kernel: X µs (runs while the host prepares the launch)</text>
<path d="M600 80 L600 114" class="ln-acc"/><text x="600" y="128" text-anchor="middle" class="small">entry: late only by the part of X that is left over</text>
<text x="20" y="152" class="small">The dispatch kernel waits for the spin kernel (stream order). The normal launch time after "call" overlaps with the spin.</text>
<text x="20" y="190" class="head">B · Host mode: GPU 4's host is busy (a busy-wait loop of X µs)</text>
<text x="20" y="234" class="small">GPU 4 host</text><text x="20" y="270" class="small">GPU 4 GPU</text>
<line x1="110" y1="230" x2="860" y2="230" class="ln-mut"/><line x1="110" y1="266" x2="860" y2="266" class="ln-mut"/>
<rect x="115" y="218" width="380" height="24" rx="4" class="box-warn"/><text x="305" y="234" text-anchor="middle" class="small">busy-wait: X µs</text>
<rect x="500" y="218" width="40" height="24" rx="4" class="box"/><text x="520" y="234" text-anchor="middle" class="small">zero_</text>
<path d="M545 212 L545 246" class="ln"/><text x="545" y="208" text-anchor="middle" class="small">call</text>
<rect x="550" y="218" width="210" height="24" rx="4" class="box-acc"/><text x="655" y="234" text-anchor="middle" class="small">buffer.dispatch: prepare and launch</text>
<path d="M790 250 L790 284" class="ln-acc"/><text x="790" y="298" text-anchor="middle" class="small">entry: late by all of X</text>
<text x="20" y="322" class="small">Nothing overlaps with the busy-wait: the call itself is X µs late, and the launch time is added after it.</text>
<text x="20" y="360" class="head">C · Each on-time GPU (GPU 5, 6, 7), in both modes</text>
<text x="20" y="404" class="small">host</text><text x="20" y="440" class="small">GPU</text>
<line x1="110" y1="400" x2="860" y2="400" class="ln-mut"/><line x1="110" y1="436" x2="860" y2="436" class="ln-mut"/>
<path d="M190 382 L190 416" class="ln"/><text x="190" y="378" text-anchor="middle" class="small">call</text>
<rect x="195" y="388" width="210" height="24" rx="4" class="box-acc"/><text x="300" y="404" text-anchor="middle" class="small">buffer.dispatch: prepare and launch</text>
<path d="M410 420 L410 454" class="ln-acc"/><text x="410" y="468" text-anchor="middle" class="small">entry, arrive</text>
<rect x="415" y="424" width="190" height="24" rx="4" class="box-bad"/><text x="510" y="440" text-anchor="middle" class="small">wait in the opening barrier</text>
<path d="M610 420 L610 454" class="ln-acc"/><text x="610" y="468" text-anchor="middle" class="small">release</text>
<rect x="615" y="424" width="240" height="24" rx="4" class="box-ok"/><text x="735" y="440" text-anchor="middle" class="small">data plane (send and receive tokens)</text>
<text x="20" y="492" class="small">The barrier releases a GPU only after all four GPUs have arrived. Drawing not to scale.</text>
</svg>'''

steps_svg = '''<svg viewBox="0 0 880 210" role="img" aria-label="One traced repeat: calibrate GPU clocks, clear the trace, host-GPU clock sample, barrier of the four processes, delay on GPU 4 only, call stamp and dispatch, synchronize, second host-GPU clock sample, copy the trace, calibrate GPU clocks again">
<defs><marker id="stp" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One traced repeat (every process does this; step 5 only on GPU 4)</text>
<rect x="20" y="38" width="150" height="58" rx="6" class="box-type"/><text x="95" y="60" text-anchor="middle">1. GPU clock</text><text x="95" y="76" text-anchor="middle" class="small">offsets, all 12 pairs</text><text x="95" y="89" text-anchor="middle" class="small">(ping-pong)</text>
<rect x="190" y="38" width="130" height="58" rx="6" class="box"/><text x="255" y="60" text-anchor="middle">2. clear trace</text><text x="255" y="76" text-anchor="middle" class="small">then synchronize</text>
<rect x="340" y="38" width="160" height="58" rx="6" class="box-type"/><text x="420" y="60" text-anchor="middle">3. host ↔ GPU sample</text><text x="420" y="76" text-anchor="middle" class="small">50 timer kernels,</text><text x="420" y="89" text-anchor="middle" class="small">keep the tightest</text>
<rect x="520" y="38" width="140" height="58" rx="6" class="box"/><text x="590" y="60" text-anchor="middle">4. barrier</text><text x="590" y="76" text-anchor="middle" class="small">all 4 processes</text><text x="590" y="89" text-anchor="middle" class="small">(dist.barrier)</text>
<rect x="680" y="38" width="180" height="58" rx="6" class="box-warn"/><text x="770" y="60" text-anchor="middle">5. delay, GPU 4 only</text><text x="770" y="76" text-anchor="middle" class="small">spin kernel X µs, or</text><text x="770" y="89" text-anchor="middle" class="small">host busy-wait X µs</text>
<path d="M170 67 L188 67 M320 67 L338 67 M500 67 L518 67 M660 67 L678 67" class="ln-mut" marker-end="url(#stp)"/>
<path d="M770 96 L770 112 L95 112 L95 124" class="ln-mut" marker-end="url(#stp)"/>
<rect x="20" y="126" width="250" height="58" rx="6" class="box-acc"/><text x="145" y="148" text-anchor="middle">6. zero stats, call stamp,</text><text x="145" y="164" text-anchor="middle">buffer.dispatch(), return stamp</text><text x="145" y="178" text-anchor="middle" class="small">kernel writes its stamps</text>
<rect x="290" y="126" width="150" height="58" rx="6" class="box"/><text x="365" y="148" text-anchor="middle">7. synchronize</text>
<rect x="460" y="126" width="160" height="58" rx="6" class="box-type"/><text x="540" y="148" text-anchor="middle">8. host ↔ GPU sample</text><text x="540" y="164" text-anchor="middle" class="small">(second one)</text>
<rect x="640" y="126" width="220" height="58" rx="6" class="box-type"/><text x="750" y="148" text-anchor="middle">9. copy trace, GPU clock</text><text x="750" y="164" text-anchor="middle">offsets again</text>
<path d="M270 155 L288 155 M440 155 L458 155 M620 155 L638 155" class="ln-mut" marker-end="url(#stp)"/>
<text x="20" y="204" class="small">5 repeats per run. No warm-up repeat is dropped: the three untraced warm-up dispatches before the loop serve that purpose.</text>
</svg>'''

# =====================================================================================================
# Source-code pointers
# =====================================================================================================
C = 'experiments/observability-exploration/h100x4/common/'
E6D = 'experiments/observability-exploration/h100x4/E6-skew-injection/'
S = lambda f, p, l='': report.src(E6D + f, p, l)
Cm = lambda f, p, l='': report.src(C + f, p, l)
DE = 'deep_ep/include/deep_ep/'
SRC = {
 'setup': report.source_box([
    ('the eight runs (names, delays, token counts)', S('e6_sweep.py', "cases = [('gpu_0'") + ', ' + S('e6_sweep.py', 'for us in (20, 100, 500, 2000):') + ', ' + S('e6_sweep.py', "cases.append(('host_100'")),
    ('each run: baseline trace patch, pinned to cores 52–103, one process per GPU', Cm('sweep.py', 'def run_cases(') + ', ' + Cm('sweep.py', "cmd = ['taskset', '-c', '52-103'")),
    ('the traced-repeat loop (steps 1–9)', Cm('run_dispatch.py', 'for r in range(args.repeats):')),
    ('GPU clock offsets (step 1 and 9), averaged per repeat', Cm('clocksync.py', 'def measure(self, iters=400):') + ', ' + Cm('traceload.py', 'if x == r: off[y] = (int(v) + int(ca[(x, y)])) // 2') + ', ' + Cm('traceload.py', 'def to_rank0_clock(')),
    ('host ↔ GPU samples (steps 3 and 8)', Cm('run_dispatch.py', "hts['map0'] = hc.sample()") + ', ' + Cm('hostclock.py', 'def sample(self, n=50):') + ', ' + Cm('gtimer.cu', '__global__ void gt_kernel(')),
    ('host stamp mapped onto the GPU clock', S('e6_analyze.py', 'def host_to_gpu(')),
    ('kernel stamps: entry, barrier arrive, barrier release, closing barrier, end', Cm('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 0] = trace::now();') + ', ' + Cm('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 1] = trace::now();') + ', ' + Cm('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + Cm('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 10] = trace::now();')),
    ('durations from the stamps (wait, data plane, closing wait, span)', Cm('traceload.py', 'def phase_durations(rep):')),
    ('clock-quality numbers below', S('e6_analyze.py', '# Setup-level clock checks')),
 ]),
 't1': report.source_box([
    ('arrive and release stamps around the opening barrier', Cm('apply_trace_patch.py', '# --- opening barrier timestamps')),
    ('wait = release (latest SM) − arrive (SM 0)', Cm('traceload.py', 'A_wait_us=(max(sm[2]) - s0[1]) / 1e3')),
    ('last arrival and release − last arrival, per repeat', S('e6_analyze.py', 'last = max(rec, key=lambda r: rec[r][\'arrive\'])') + ', ' + S('e6_analyze.py', "rec[r]['rel_minus_last'] =")),
    ('table and Figures 3–4', S('e6_analyze.py', '# Test 1: who arrived last')),
 ]),
 't2': report.source_box([
    ('the GPU-side delay: a one-thread spin kernel on the current stream', Cm('run_dispatch.py', 'hc.spin_us(args.skew_us)') + ', ' + Cm('hostclock.py', 'def spin_us(self, us)') + ', ' + Cm('gtimer.cu', '__global__ void spin_kernel(')),
    ('what the host does between the spin launch and the call stamp', Cm('run_dispatch.py', 'stats_on[:num_local_experts].zero_()') + ', ' + Cm('run_dispatch.py', "hts['call'] = time.perf_counter_ns()")),
    ('why the dispatch kernel waits for the spin: the communication stream waits for the current stream', report.src('csrc/buffers/ep.hpp', 'const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream);') + ', ' + report.src('csrc/buffers/ep.hpp', 'comm::stream_wait(comm_stream, compute_stream);')),
    ('loop over the delays', S('e6_sweep.py', 'for us in (20, 100, 500, 2000):')),
    ('table, Figures 5–7 and the decomposition', S('e6_analyze.py', '# Test 2: GPU-side delay sweep') + ', ' + S('e6_analyze.py', 'def decomp(n):')),
 ]),
 't3': report.source_box([
    ('the host-side delay: a busy-wait loop on the host clock', Cm('run_dispatch.py', "if args.skew_mode == 'host':") + ', ' + Cm('run_dispatch.py', 'while time.perf_counter_ns() < t_end: pass')),
    ('the call stamp (same in both modes)', Cm('run_dispatch.py', "hts['call'] = time.perf_counter_ns()")),
    ('the host-side run in the sweep', S('e6_sweep.py', "cases.append(('host_100'")),
    ('call lag, call → entry difference, entry lag', S('e6_analyze.py', 'entry_lag = lambda rec, r:') + ', ' + S('e6_analyze.py', 'c2e_diff = lambda rec, r:')),
    ('table and Figure 8', S('e6_analyze.py', '# Test 3: host-side vs GPU-side')),
 ]),
 't4': report.source_box([
    ('the two 256-token runs', S('e6_sweep.py', "cases.append(('gpu_100_tok256'") + ', ' + S('e6_sweep.py', "cases.append(('gpu_0_tok256'")),
    ('opening-barrier part = release − entry; span = end − entry', Cm('traceload.py', 'A_us=(max(sm[2]) - s0[0]) / 1e3')),
    ('table and Figure 9', S('e6_analyze.py', '# Test 4: 256 tokens')),
 ]),
 'deepep': report.source_box([
    ('Python entry point: checks, then the C++ runtime', report.src('deep_ep/buffers/ep.py', 'def dispatch(self,') + ', ' + report.src('deep_ep/buffers/ep.py', 'result, event, deferred_epilogue = self.runtime.dispatch(')),
    ('C++ dispatch: stream wait, allocations, then the launch', report.src('csrc/buffers/ep.hpp', 'const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream);')),
    ('kernel lookup in the JIT cache on every call, then a cooperative launch', report.src('csrc/kernels/ep/dispatch.hpp', 'const auto kernel = jit->compile("dispatch"') + ', ' + report.src('csrc/kernels/ep/dispatch.hpp', '.cooperative = true,')),
    ('host waits for the receive counts (do_cpu_sync)', report.src('csrc/buffers/ep.hpp', 'pybind11::gil_scoped_release release;')),
    ('the opening barrier in the kernel', report.src(DE + 'impls/ep/dispatch.cuh', '// Barrier without TMA store flush, without prologue grid sync')),
    ('the barrier: each GPU adds 1 to every GPU\'s word, then polls its own word until all have arrived', report.src(DE + 'comm/barrier.cuh', 'void nvlink_barrier_wo_local_sync(') + ', ' + report.src(DE + 'comm/barrier.cuh', 'ptx::red_add_rel_sys(dst_ptr, sign ? -1 : 1);') + ', ' + report.src(DE + 'comm/barrier.cuh', 'const auto signal = ptx::ld_acquire_sys<int>(signal_ptr);')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
fmt = lambda x, p=1: f'{x:.{p}f}'
n500, n2000 = DEC['gpu_500'], DEC['gpu_2000']
X100g, X100h = t3['gpu_100'], t3['host_100']
Wg100, Wh100, W0_3 = X100g['W'], X100h['W'], t3['gpu_0']['W']

body = f'''
<div class="callout"><b>How to read this report.</b> E6 ran eight short runs. In each run, {G(0)} is made late by a known amount right before a DeepEP dispatch, and all four GPUs record timestamps. The report groups the runs into <b>four separate tests</b>. Each test has its own section: the question, the code, the steps, what one number means, the results, the reasoning, a conclusion and the limits. A test's section uses only the numbers of its own runs. Section 8 is the only place where results of different tests are put together.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · who made the others wait</td><td>After putting all stamps on one clock, can we name the GPU that arrived last at the opening barrier, and does that explain every other GPU's wait?</td><td>Yes. In every repeat of every run, each GPU is released {min(rml_all):.1f}–{max(rml_all):.1f} µs after the last GPU arrived. With a delay of 100 µs or more, {G(0)} is the last one in {sum(g4_last_big[n] for n in ('gpu_100', 'gpu_500', 'gpu_2000', 'host_100'))} of 20 repeats.</td></tr>
<tr><td>2 · delay on the GPU</td><td>{G(0)}'s GPU is kept busy for X µs before the dispatch. How much longer do the other GPUs wait?</td><td>About X − {H_big:.0f} µs longer (X = 500 and 2,000 µs). Most of the {H_big:.0f} µs is the normal time from the host call to the kernel start on the other GPUs (about {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs). That part is measured. What happens inside it is not measured.</td></tr>
<tr><td>3 · delay on the host</td><td>The same 100 µs, but on {G(0)}'s host instead of its GPU. Do the others pay more? Can the host stamps tell the two cases apart?</td><td>The others wait {fmt(Wh100)} µs instead of {fmt(Wg100)} µs. Yes: with a host delay the host call itself is about X late; with a GPU delay the call is only a few µs late and the time from call to kernel start grows.</td></tr>
<tr><td>4 · short dispatch</td><td>With 256 tokens per GPU, how large a share of the other GPUs' kernel time is the barrier wait?</td><td>{100 * t4['gpu_0_tok256']['shareW']:.0f} % with no delay, {100 * t4['gpu_100_tok256']['shareW']:.0f} % with 100 µs on the GPU.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>Rank and GPU.</b> DeepEP runs one process per GPU. Each process is called a <b>rank</b>. Here rank 0 runs on {G(0)}, rank 1 on {G(1)}, rank 2 on {G(2)} and rank 3 on {G(3)}. This report uses the GPU names. {G(0)} is always the GPU that is made late. {PEERS_TXT} are called the <b>on-time GPUs</b> or the <b>peers</b>.</p>
<p><b>Dispatch kernel.</b> One call of <code>buffer.dispatch()</code> sends each token to the GPUs that hold its experts. On each GPU it runs one GPU program (a <b>kernel</b>) on 16 SMs.</p>
<p><b>Opening barrier.</b> At its start, the dispatch kernel waits until the kernel has started on all four GPUs. This is the <b>opening barrier</b>. Each GPU writes "I have arrived" into every GPU's memory and then waits until it has seen all four arrivals. Only then does it start sending tokens. So one late GPU makes the other three wait.</p>
<p><b>Timestamps (stamps).</b> The kernel was changed to read the GPU's nanosecond clock at fixed points and save the value. In this report: <b>entry</b> = the first instruction of the kernel on SM 0. <b>Arrive</b> = SM 0, just before the opening barrier. <b>Release</b> = just after the opening barrier (the latest of the 16 SMs). <b>Wait</b> = release − arrive on the same GPU. The process also reads the host's clock just before <code>buffer.dispatch()</code>; this is the <b>call</b> stamp.</p>
<p><b>Call → entry.</b> The time from the call stamp to the entry stamp of the same GPU. It includes the host's work inside <code>buffer.dispatch()</code> before the launch, the launch itself, and anything the GPU must finish first.</p>
<p><b>Two ways to make {G(0)} late.</b> <b>GPU mode</b>: {G(0)}'s process starts a tiny kernel that only loops for X µs (a <b>spin kernel</b>), then calls <code>buffer.dispatch()</code> at once. The dispatch kernel cannot start before the spin kernel ends. This imitates a GPU that is still busy with earlier work. <b>Host mode</b>: {G(0)}'s process loops on the CPU for X µs (a <b>busy-wait</b>) and only then calls <code>buffer.dispatch()</code>. This imitates a slow host.</p>
{report.figure(bg_svg, 'Figure 1. How the delay reaches the kernel (schematic, not to scale). A: in GPU mode, the spin kernel runs while the host prepares the launch, so part of X overlaps with work that has to happen anyway. B: in host mode, the call itself is X µs late. C: an on-time GPU enters the kernel and waits in the opening barrier until GPU 4 arrives.')}
<p><b>The questions of E6.</b> If one GPU is late, the others' dispatch kernels last longer, although nothing is wrong with their communication. A tool that only measures kernel durations would call this "slow communication". E6 checks three things in Figure 1. (1) Can the stamps of all four GPUs, put on one clock, show which GPU was late (Test 1)? (2) How much of a delay X do the others really pay, in GPU mode and in host mode (Tests 2 and 3)? Figure 1 suggests that in GPU mode part of X is hidden, and in host mode none is. (3) Do the host stamps show <i>where</i> the delay was, on the GPU or on the host (Test 3)? Test 4 asks how large the wait is compared with a short dispatch.</p>

<h2>2. Setup shared by all four tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> 4 × H100 on host GPUs 4–7 (the default <code>CUDA_VISIBLE_DEVICES</code> of the sweep script; the result files do not store it), connected by NVLink through NVSwitch. Processes are pinned to CPU cores 52–103 (CPU socket 1).</li>
<li><b>Dispatch settings.</b> 16 SMs, 7,168-wide BF16 tokens, top-8 routing over 256 experts (64 per GPU), DeepEP's own random routing with imbalance ratio 1. 4,096 tokens per GPU, or 256 in Test 4. The kernel is DeepEP's dispatch with timestamp probes inserted (the baseline probe set). <code>do_cpu_sync=True</code>: the host waits inside <code>buffer.dispatch()</code> until the receive counts arrive.</li>
<li><b>Runs.</b> <code>e6_sweep.py</code> starts <code>common/run_dispatch.py</code> once per run. Each run starts four processes, makes three untraced warm-up dispatches, and then records 5 traced repeats. Kernel timing with the Kineto profiler is switched off (<code>--no-kineto 1</code>); every number in this report comes from the stamps. Runs were made on {t_first[:10]} between {t_first[11:16]} and {t_last[11:16]}.</li>
</ul>
<table><thead><tr><th>run</th><th>delay on {G(0)}</th><th>where</th><th>tokens per GPU</th><th>used in</th></tr></thead><tbody>
''' + ''.join(f'<tr><td><code>{n}</code></td><td>{RUNS[n]["X"]:.0f} µs</td><td>{"GPU (spin kernel)" if RUNS[n]["mode"] == "gpu" else "host (busy-wait)"}{" — none injected" if RUNS[n]["X"] == 0 else ""}</td><td>{RUNS[n]["tok"]:,}</td><td>{", ".join(t for t, s in [("Test 1", ORDER), ("Test 2", SWEEP), ("Test 3", T3 + ["gpu_500", "gpu_2000"]), ("Test 4", T4)] if n in s)}</td></tr>' for n in ORDER) + f'''
</tbody></table>
<h3>2.1 Steps of one traced repeat</h3>
{report.figure(steps_svg, 'Figure 2. One traced repeat. All four processes run steps 1–9. Step 5 runs only on GPU 4, and only when X > 0.')}
<ol>
<li><b>GPU clock offsets.</b> Each GPU's nanosecond clock has its own starting point. For every ordered pair of GPUs, a one-thread ping-pong (400 rounds, the first 50 dropped) gives the offset between the two clocks (median).</li>
<li>Clear the trace buffer and wait for the GPU.</li>
<li><b>First host ↔ GPU sample.</b> The host reads its clock, launches a one-thread kernel that reads the GPU clock, waits for it, and reads its clock again. This is done 50 times; the sample with the shortest host interval is kept. Its host time is the middle of that interval.</li>
<li>All four processes meet in <code>dist.barrier()</code>, so they leave it at about the same time.</li>
<li><b>Delay ({G(0)} only, X &gt; 0).</b> GPU mode: launch the spin kernel (X µs) and return at once. Host mode: loop on the host clock for X µs.</li>
<li>Zero the statistics tensor (a small kernel), read the host clock (<b>call</b> stamp), call <code>buffer.dispatch()</code>, read the host clock again when it returns. The kernel writes its stamps.</li>
<li>Wait for the GPU.</li>
<li><b>Second host ↔ GPU sample</b>, as in step 3.</li>
<li>Copy the trace to the host and measure the GPU clock offsets again, as in step 1.</li>
</ol>
<h3>2.2 How stamps from different clocks are compared</h3>
<ul>
<li><b>GPU to GPU.</b> All kernel stamps are moved onto {G(0)}'s clock by subtracting the offset. The offset used is the mean of step 1 and step 9 of the same repeat.</li>
<li><b>Host to GPU.</b> A host stamp h is placed on the GPU clock by a straight line through the two samples of steps 3 and 8: g = g₃ + (h − h₃) · (g₈ − g₃) / (h₈ − h₃). Then it is moved onto {G(0)}'s clock like a GPU stamp.</li>
<li><b>Host to host.</b> All four processes read the same host clock (Python's <code>perf_counter_ns</code>, which is the system-wide monotonic clock on Linux). So host stamps of different processes can be compared directly, with no mapping. This gives a check of the mapping.</li>
</ul>
<h3>2.3 How good the clocks are (all eight runs)</h3>
<ul>
<li><b>Host ↔ GPU sample.</b> The kept host interval is {min(all_hb):.1f}–{max(all_hb):.1f} µs wide on each side of its middle. So one mapped host stamp can be off by up to about ±{max(all_hb):.0f} µs in absolute terms.</li>
<li><b>Differences between GPUs.</b> The difference of two GPUs' call stamps, computed through the mapping, agrees with the same difference on the shared host clock within {max(xcheck):.1f} µs (largest of {len(xcheck)} cases; median {st.median(xcheck):.2f} µs). So the mapping error is almost the same on every GPU and cancels in differences between GPUs.</li>
<li><b>GPU offsets.</b> For three GPUs a, b, c, offset(a→b) + offset(b→c) should equal offset(a→c). The error is at most {max(all_tri):.0f} ns (median {st.median(all_tri):.0f} ns). The offsets measured before and after one repeat differ by up to {max(all_drift) / 1e3:.2f} µs (median {st.median(all_drift) / 1e3:.2f} µs). Using their mean, a GPU-to-GPU difference is good to about half a microsecond.</li>
</ul>

<h2>3. Test 1 · Do the aligned stamps name the late GPU and explain every wait?</h2>
{SRC['t1']}
<h3>Steps</h3>
<ol>
<li>Use all eight runs, all 5 repeats, all four GPUs.</li>
<li>Put every arrive and release stamp on {G(0)}'s clock (section 2.2).</li>
<li>In each repeat, find the GPU with the latest arrive stamp. Call it the <b>last arrival</b>.</li>
<li>For each GPU, compute <b>release − last arrival</b>.</li>
</ol>
<h3>What one number means</h3>
<p>"{ex_rml:.1f} µs" for {G(2)} means: {G(2)}'s opening barrier released it {ex_rml:.1f} µs after the last GPU arrived at the barrier, with both stamps on {G(0)}'s clock.</p>
<p>A GPU's wait can be split exactly: <b>wait = (last arrival − own arrive) + (release − last arrival)</b>. The first part is the time spent waiting for the last GPU. The second part is what the barrier itself costs.</p>
<h3>Results</h3>
{report.table(['run', 'last arrival (count of 5 repeats)', 'release − last arrival: min (µs)', 'median (µs)', 'max (µs)', f'wait on {G(0)}, median (µs)', f'wait on {PEERS_TXT}, median (µs)'], t1_rows, num_cols=(2, 3, 4, 5, 6))}
{report.figure(fig_t1_tl, f'Figure 3. One repeat of the run with 500 µs on GPU 4\'s GPU (repeat {show_i + 1}, the one with the median peer wait). One row per GPU, all on GPU 4\'s clock. Black tick: host call stamp. Orange: from kernel entry to barrier release. GPUs 5–7 enter early and wait; GPU 4 enters late and is released almost at once.')}
{report.figure(fig_t1_strip, 'Figure 4. Release − last arrival for every GPU (colour) and every repeat (one dot each) of every run. Look at the range: all dots lie between 3.5 and 5 µs.')}
<h3>Reasoning</h3>
<ol>
<li>If the clock alignment were wrong by some amount for one GPU, that GPU's release − last arrival would move by that amount, and would differ from the other GPUs. The {len(rml_all)} values all lie between {min(rml_all):.1f} and {max(rml_all):.1f} µs. Within one repeat the four GPUs differ by at most {max(spread_in_rep):.1f} µs. So the alignment is good to about 1 µs or better.</li>
<li>So every wait is the time until the last GPU arrived plus about 4 µs. The last GPU itself waits only those 4 µs: in the runs with 100 µs or more on {G(0)}, {G(0)}'s median wait is about 4 µs.</li>
<li>With 100, 500 or 2,000 µs on the GPU, or 100 µs on the host, {G(0)} is the last arrival in every repeat. With 100 µs on the GPU and 256 tokens it is last in {g4_last_big['gpu_100_tok256']} of 5. With 20 µs it is last in only {g4_last_big['gpu_20']} of 5. With no delay it is last in {g4_last_big['gpu_0']} of 5; the usual last arrival is then {G(1)}, which reaches the barrier later for reasons not injected by the test (Test 3 looks at where the lateness comes from).</li>
<li>The about 4 µs is not a clock error. It is the time for the last GPU's "arrived" write to reach the others, for them to see it, and for all 16 SMs of a GPU to leave the barrier.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> With all stamps on one clock, the last GPU to arrive can be named in every repeat, and every GPU's wait equals the time until that GPU arrived plus {st.median(rml_all):.1f} µs (range {min(rml_all):.1f}–{max(rml_all):.1f} µs). A GPU's own stamps only show that it waited; the stamps of all four GPUs, aligned, show for whom.</div>
<div class="warnbox"><b>Limits of Test 1.</b> Only one GPU is ever delayed, and always {G(0)}. The test names the last GPU, not why it was late. Without injection the last GPU changes between repeats, and small differences (a few µs) between GPUs cannot be called "the cause" with confidence. The SM-0 entry and arrive stamps are used; the other 15 SMs could enter slightly later, but the release (latest SM) already includes that.</div>

<h2>4. Test 2 · A delay on {G(0)}'s GPU: how much do the others pay?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>Five runs with 4,096 tokens: X = 0, 20, 100, 500 and 2,000 µs of spin kernel on {G(0)} (GPU mode). X = 0 launches no spin kernel.</li>
<li>Each repeat follows section 2.1. In step 5, {G(0)}'s process launches the spin kernel on its current stream and returns at once. In step 6 it zeroes the statistics tensor (another small kernel on the same stream), reads the call stamp and calls <code>buffer.dispatch()</code>.</li>
<li>Inside <code>buffer.dispatch()</code> the communication stream is told to wait for the current stream (source box above). So the dispatch kernel starts only after the spin kernel and the zeroing kernel have ended.</li>
<li>From each repeat, take the wait of {PEERS_TXT} and the call → entry time of every GPU.</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>W(X)</b>: the median wait of {PEERS_TXT} over 15 values (3 GPUs × 5 repeats) in the run with delay X. "W = {fmt(t2['gpu_500']['W'])} µs" means: with 500 µs of spin on {G(0)}, a typical on-time GPU waited {fmt(t2['gpu_500']['W'])} µs in the opening barrier.</li>
<li><b>Extra wait C(X) = W(X) − W(0)</b>: how much longer the peers waited than with no delay. W(0) = {fmt(W0)} µs is not zero, because without injection some GPU is always a little late (Test 1's table).</li>
<li><b>Hidden part H(X) = X − C(X)</b>: the part of the delay that the peers did not pay. When the whole delay is hidden, H ≈ X. "H = {H_big:.0f} µs" means the peers waited {H_big:.0f} µs less than the full delay.</li>
<li><b>call → entry</b> = entry stamp − call stamp of the same GPU (µs, median of 5 repeats for {G(0)}, of 15 values for the peers).</li>
</ul>
<h3>Results</h3>
{report.table(['X (µs)', f'W: wait {PEERS_TXT}, median (µs)', 'min–max of 15', f'wait {G(0)} (µs)', 'C = W − W(0) (µs)', 'H = X − C (µs)', f'call → entry {G(0)} (µs)', f'call → entry {PEERS_TXT} (µs)'], t2_rows, num_cols=(0, 1, 3, 4, 5, 6, 7))}
<p>Per repeat, H lies between {H_lo:.0f} and {H_hi:.0f} µs for X = 500 and 2,000 µs (median {H_big:.0f} µs). Most of this spread comes from W(0): the peers' wait with no delay ranges over {rng('gpu_0', 'wait', PEERS)} µs.</p>
<h3>Reasoning, part 1: is part of the delay hidden?</h3>
<p>Figure 1 gives two predictions for the extra wait C against X:</p>
<ol>
<li><b>"Paid in full"</b>: if nothing overlaps with the spin kernel, C = X.</li>
<li><b>"Launch time hidden"</b>: if the spin runs while the host prepares and launches the dispatch (Figure 1A), the first H µs of X cost nothing and the rest costs one for one: C = max(0, X − H). Small delays then cost nothing.</li>
</ol>
{report.figure(fig_t2, f'Figure 5. Extra wait C on GPUs 5–7 against the injected delay X. Small dots: one repeat each (median of the 3 peers, minus W(0)). Diamonds: median of the run. Grey dashed: prediction "paid in full". Orange: prediction "launch time hidden", with H = {H_big:.0f} µs taken from X = 500 and 2,000 µs. (b) is a zoom on X ≤ 130 µs.')}
<ol start="3">
<li>The two large delays fix H = {H_big:.0f} µs. The prediction "paid in full" is far off: at X = 500 µs it says 500 µs, the measurement is {fmt(t2['gpu_500']['C'])} µs.</li>
<li>The small delays were not used to fix H, so they test the shape. "Launch time hidden" predicts C(20) = 0 and C(100) = {max(0, 100 - H_big):.0f} µs. The measurements are {fmt(t2['gpu_20']['C'])} µs and {fmt(t2['gpu_100']['C'])} µs. "Paid in full" predicts 20 and 100 µs. The small dots in Figure 5(b) scatter by about ±10 µs, because W(0) does; the measurements fit the hinge shape, not the straight line.</li>
<li>Another sign: {G(0)}'s call → entry stays at its normal value for X = 20 µs ({fmt(t2['gpu_20']['c2e0'])} µs, vs {fmt(t2['gpu_0']['c2e0'])} µs with no delay), and only grows for larger X. For X = 2,000 µs it is {fmt(t2['gpu_2000']['c2e0'])} µs, i.e. X minus about {2000 - t2['gpu_2000']['c2e0']:.0f} µs.</li>
</ol>
<h3>Reasoning, part 2: where do the {H_big:.0f} µs come from?</h3>
<p>For one peer GPU p in one repeat, with all stamps on {G(0)}'s clock, the following identity is exact (it only rearranges seven stamps: call, entry and arrive of {G(0)} and of p, and release of p):</p>
<p><b>X − wait(p) = [call → entry of p] + [X − call → entry of {G(0)}] − [call({G(0)}) − call(p)] − [release(p) − arrive({G(0)})] + [(arrive − entry of p) − (arrive − entry of {G(0)})]</b></p>
<p>Adding W(0) to both sides gives H. The table and Figure 6 show the mean of each term over the 15 values (3 peers × 5 repeats). Means are used because means of a sum add up exactly; the medians in the results table differ by a few µs.</p>
{report.table(['term (mean of 15 values, µs)', 'X = 500 µs', 'X = 2,000 µs'], dec_rows, num_cols=(1, 2))}
{report.figure(fig_t2_dec, 'Figure 6. The same terms as a waterfall: green adds, red subtracts. The first five bars add up to X − W (blue). Adding W(0) gives H.')}
<ol start="6">
<li><b>Peers' call → entry, about {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs (measured).</b> This is how long an on-time GPU needs from the call stamp to the first kernel instruction. During this time {G(0)}'s spin kernel is already running, so this time is hidden. What fills this time is <b>not measured</b>: host work inside <code>buffer.dispatch()</code> (Python checks, C++ checks, tensor allocations, the stream wait, the JIT cache lookup, the cooperative launch call) and the GPU's launch latency are not separated by any stamp. The statement "this is the host-side cost of <code>buffer.dispatch()</code> before the kernel is enqueued" is an <b>inference</b>, not a measurement. Its absolute value also carries the ±{max(all_hb):.0f} µs uncertainty of the host ↔ GPU mapping (section 2.3).</li>
<li><b>Head start of the spin, about {min(DEC[n]['d'] for n in DEC):.0f}–{max(DEC[n]['d'] for n in DEC):.0f} µs (measured as X − {G(0)}'s call → entry).</b> The spin kernel starts before {G(0)}'s call stamp, because the process launches it and then zeroes the statistics tensor before reading the call stamp. That cause is inferred from the order of the code; no stamp marks the start of the spin. This part is a property of the test harness, not of DeepEP.</li>
<li><b>{G(0)} calls later, about {min(DEC[n]['dcall'] for n in DEC):.0f}–{max(DEC[n]['dcall'] for n in DEC):.0f} µs (measured).</b> In GPU mode {G(0)}'s call stamp comes later than the peers' ones. With no delay the median difference is {st.median(pair('gpu_0', call_lagH)):+.1f} µs. The likely reason is the host time needed to launch the spin kernel (inferred).</li>
<li><b>Barrier base cost, about {min(DEC[n]['base'] for n in DEC):.1f}–{max(DEC[n]['base'] for n in DEC):.1f} µs (measured; the same quantity as release − last arrival in Test 1).</b> This part of the wait is not caused by the delay.</li>
<li><b>W(0) = {fmt(n2000['W0mean'], 1)} µs (mean of 15 values; the median is {fmt(W0)} µs).</b> It is added because C is measured against the no-delay run, in which the peers already wait for whichever GPU is naturally last.</li>
</ol>
<h3>Reasoning, part 3: does the delay change the communication itself?</h3>
{report.table(['', 'X = 0', '20', '100', '500', '2,000', 'largest − smallest'], data_rows, num_cols=(1, 2, 3, 4, 5, 6))}
{report.figure(fig_t2_data, 'Figure 7. (a) Data plane (opening-barrier release → last sending warp done) of each GPU, median of 5 repeats, against the delay X. (b) Kernel span (entry → end) of GPU 4 and of GPUs 5–7.')}
<ol start="11">
<li>Each GPU's data plane changes by at most {max(max(med(n, 'data', [r]) for n in SWEEP) - min(med(n, 'data', [r]) for n in SWEEP) for r in range(4)):.1f} µs across all five delays. The closing wait of the peers also stays the same. So the delay does not make the data transfer slower.</li>
<li>The peers' kernel span grows by about the extra wait; {G(0)}'s span does not change. A tool that reads only kernel durations would see the peers' dispatch get {med('gpu_2000', 'span', PEERS) - med('gpu_0', 'span', PEERS):.0f} µs slower at X = 2,000 µs, although their communication did not change at all.</li>
<li>Separate observation: {G(1)}'s data plane is about {med('gpu_0', 'data', [1]) - st.median([med('gpu_0', 'data', [r]) for r in (0, 2, 3)]):.0f} µs longer than the other GPUs' in every run, with or without delay. It is not caused by the delay and is not investigated here.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> When {G(0)}'s GPU is busy for X µs right before the dispatch, and the host calls <code>buffer.dispatch()</code> right away, the other GPUs wait about X − {H_big:.0f} µs longer than without delay (H = {H_big:.0f} µs, measured at X = 500 and 2,000 µs; single repeats give {H_lo:.0f}–{H_hi:.0f} µs). A delay of 20 µs costs them nothing measurable. The hidden {H_big:.0f} µs consist of the peers' normal call → entry time (about {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs, measured), a head start of the spin kernel that comes from the test harness (about {min(DEC[n]['d'] for n in DEC):.0f}–{max(DEC[n]['d'] for n in DEC):.0f} µs), minus smaller terms. The data transfer itself does not change; the whole cost is waiting in the opening barrier.</div>
<div class="warnbox"><b>Limits of Test 2.</b>
<ul style="margin:6px 0 0">
<li><b>The hidden part depends on the test setup.</b> It exists because the GPU was idle and the host started the call only after <code>dist.barrier()</code>. In a real pipeline the host usually runs ahead of the GPU and launches the dispatch while earlier kernels still run. Then the launch time is already hidden on every GPU, and a GPU that runs longer than the others should cost them its full overrun. This was not tested. It needs a new GPU measurement: the same long kernel on all four GPUs before the dispatch, with X µs more on {G(0)} only.</li>
<li><b>What the {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs of call → entry contain is not measured.</b> A host stamp right after the launch call returns (inside DeepEP's C++ code) would split host work from GPU launch latency. That also needs a new run.</li>
<li>Only 5 repeats per run. The first repeat of most runs has a longer call → entry on the peers (median {st.median([c2e_first[n] for n in SWEEP]):.0f} µs in repeat 1 vs {st.median([c2e_rest[n] for n in SWEEP]):.0f} µs in repeats 2–5 over the five runs). The cause is not known. Medians limit its effect.</li>
<li>Between X = 20 and X = 500 µs only one point (100 µs) was measured, so the position of the bend in Figure 5 is known only roughly.</li>
</ul></div>

<h2>5. Test 3 · The same 100 µs on the host instead of the GPU</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>Three runs with 4,096 tokens: no delay; 100 µs spin kernel on {G(0)}'s GPU; 100 µs busy-wait on {G(0)}'s host. (The no-delay and the 100 µs GPU run are the same runs as in Test 2.) The table below also lists the 500 and 2,000 µs GPU runs for comparison.</li>
<li>In host mode, step 5 of section 2.1 is a loop that reads the host clock until X µs have passed. Then the process zeroes the statistics tensor, reads the call stamp and calls <code>buffer.dispatch()</code>, as in GPU mode.</li>
<li>For each repeat and each peer p, compute three numbers on {G(0)}'s clock (µs):
<ul><li><b>call lag</b> = call({G(0)}) − call(p). This is read on the shared host clock, so it needs no mapping.</li>
<li><b>call → entry difference</b> = (call → entry of {G(0)}) − (call → entry of p).</li>
<li><b>entry lag</b> = entry({G(0)}) − entry(p).</li></ul></li>
</ol>
<h3>What one number means</h3>
<p>By definition, <b>entry lag = call lag + call → entry difference</b> (exactly, when all four stamps are on one clock). The call lag is the part of {G(0)}'s lateness that already exists on the host, before <code>buffer.dispatch()</code> is called. The call → entry difference is the part added after the call: by the GPU being busy, or by a slower launch. "Call lag = {X100h['CLm']:+.0f} µs" means: {G(0)}'s host called <code>buffer.dispatch()</code> {X100h['CLm']:.0f} µs after the peer's host did.</p>
<p><b>Predictions.</b> A delay on the GPU should leave the call lag at its usual value and increase the call → entry difference. A delay on the host should increase the call lag by X and leave the call → entry difference near zero.</p>
<h3>Results</h3>
{report.table(['run', 'call lag, median (µs)', 'call → entry difference, median (µs)', 'entry lag, median (µs)', f'call → entry {G(0)} (µs)', f'call → entry {PEERS_TXT} (µs)', f'wait {PEERS_TXT} (µs)', f'wait {G(0)} (µs)'], t3_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
{report.figure(fig_t3, 'Figure 8. (a) GPU 4 minus each peer, for the three runs of this test. Bars: mean of 15 values (3 peers × 5 repeats); dots: the single values. Yellow: call lag (host side). Purple: call → entry difference. Blue: their sum, the entry lag. (b) The peers\' opening-barrier wait (dots: single values; diamond: median).')}
<h3>Reasoning</h3>
<ol>
<li><b>No delay.</b> Call lag {fmt(t3['gpu_0']['CLm'])} µs, call → entry difference {fmt(t3['gpu_0']['Dm'])} µs. {G(0)}'s own call → entry is {fmt(t3['gpu_0']['c2e0'])} µs. This is the normal state.</li>
<li><b>Host mode, 100 µs.</b> The call lag is {fmt(X100h['CLm'])} µs: about the injected 100 µs. The call → entry difference is {fmt(X100h['Dm'])} µs, and {G(0)}'s call → entry is {fmt(X100h['c2e0'])} µs, close to its normal value. The lateness exists before the call. This is the host-side prediction.</li>
<li><b>GPU mode, 100 µs.</b> The call lag is {fmt(X100g['CLm'])} µs, and the call → entry difference is {fmt(X100g['Dm'])} µs. {G(0)}'s call → entry rises to {fmt(X100g['c2e0'])} µs, {X100g['c2e0'] - t3['gpu_0']['c2e0']:.0f} µs above its normal value. Both parts grow a little, and neither is close to 100 µs, because most of this delay is hidden behind the launch time (Figure 1A). The call lag grows by about {X100g['CLm'] - t3['gpu_0']['CLm']:.0f} µs even though the delay was on the GPU. The likely reason is the host time needed to launch the spin kernel before the call (inferred from the order of the code, not measured).</li>
<li><b>GPU mode, 500 and 2,000 µs.</b> The pattern becomes clear. The call lag stays at {fmt(t3['gpu_500']['CLm'])} and {fmt(t3['gpu_2000']['CLm'])} µs. The call → entry difference grows to {fmt(t3['gpu_500']['Dm'], 0)} and {fmt(t3['gpu_2000']['Dm'], 0)} µs. This is the GPU-side prediction.</li>
<li>So the call stamp separates the two cases: a call lag of about X with a normal call → entry points to the host; a call → entry above its normal value, with a call lag of only a few µs, points to the GPU. For a GPU-side delay that is mostly hidden (100 µs here), the GPU-side signal is small (about {X100g['c2e0'] - t3['gpu_0']['c2e0']:.0f} µs), but then the peers also lose little.</li>
<li>Inside the kernel the two 100 µs cases look the same: {G(0)} arrives last and waits about 4 µs ({fmt(X100g['w0'])} and {fmt(X100h['w0'])} µs), and the peers wait for it. No kernel stamp records why {G(0)} started late.</li>
<li><b>What the peers pay.</b> With the host delay they wait {fmt(Wh100)} µs, with the GPU delay {fmt(Wg100)} µs, with no delay {fmt(W0_3)} µs. The host delay is paid almost in full, because nothing overlaps with the busy-wait (Figure 1B). The GPU delay is mostly hidden behind the launch time (Figure 1A).</li>
<li>The call lag was computed on the shared host clock. Computed instead through the host ↔ GPU mapping, it agrees within {max(xcheck):.1f} µs (section 2.3). So the call lag does not depend on the mapping. The call → entry values do: their absolute size carries the ±{max(all_hb):.0f} µs mapping uncertainty, but differences between GPUs and between runs largely cancel it.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> The same 100 µs delay costs the peers {fmt(Wh100 - W0_3)} µs of extra wait when it is on {G(0)}'s host, and {fmt(Wg100 - W0_3)} µs when it is on {G(0)}'s GPU. The host call stamp, together with the kernel entry stamp, tells the two apart. A host-side delay shows as a late call (call lag {fmt(X100h['CLm'])} µs) with a normal call → entry ({fmt(X100h['c2e0'])} µs). A GPU-side delay shows as a longer call → entry on {G(0)} ({fmt(X100g['c2e0'])}, {fmt(t3['gpu_500']['c2e0'])} and {fmt(t3['gpu_2000']['c2e0'])} µs for 100, 500 and 2,000 µs, against {fmt(t3['gpu_0']['c2e0'])} µs with no delay) with a call lag of only {fmt(t3['gpu_2000']['CLm'])}–{fmt(X100g['CLm'])} µs. The kernel's own stamps cannot tell the two apart.</div>
<div class="warnbox"><b>Limits of Test 3.</b> Only one host-side delay (100 µs) and only one kind (a busy-wait in the same thread). Other host-side causes, such as the thread being descheduled, were not tried. The call → entry difference cannot tell <i>which</i> GPU-side cause it was (busy GPU or slow launch path); a stamp at the end of the preceding GPU work would be needed for that. Of the stamps recorded here, the call stamp is the only one that separates the two cases; this does not mean no other signal could.</div>

<h2>6. Test 4 · A short dispatch: how large is the wait compared with the kernel?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>Two runs with 256 tokens per GPU (instead of 4,096): no delay, and 100 µs of spin kernel on {G(0)}'s GPU. Everything else as in section 2.</li>
<li>For each peer and repeat, split the kernel span (entry → end) into: opening barrier (entry → release), data plane (release → last sending warp done) and closing wait (→ closing barrier release). A remainder of about 0.2 µs follows.</li>
</ol>
<h3>What one number means</h3>
<p>"Share of the wait" = wait ÷ kernel span on the same peer in the same repeat, median of 15 values. "{100 * t4['gpu_100_tok256']['shareW']:.0f} %" means: of the time the peer's dispatch kernel ran, that share was spent waiting in the opening barrier.</p>
<h3>Results</h3>
{report.table(['run', f'wait {PEERS_TXT}, median (µs)', 'min–max', 'opening barrier: entry → release (µs)', 'data plane (µs)', 'closing wait (µs)', 'kernel span (µs)', 'share of the wait', f'span {G(0)} (µs)', f'call → entry {PEERS_TXT} (µs)'], t4_rows, num_cols=(1, 3, 4, 5, 6, 7, 8, 9))}
{report.figure(fig_t4, 'Figure 9. Median of each part of the kernel span for 256 tokens per GPU. The opening barrier (yellow) grows when GPU 4 is delayed; the data plane (blue) does not change.')}
<h3>Reasoning</h3>
<ol>
<li>With 100 µs on {G(0)}'s GPU, the peers' wait rises from {fmt(t4['gpu_0_tok256']['W'])} to {fmt(t4['gpu_100_tok256']['W'])} µs, an extra {fmt(C4)} µs. So {fmt(H4, 0)} µs of the 100 µs are hidden in this run.</li>
<li>The data plane stays at about {fmt(t4['gpu_100_tok256']['data'], 0)} µs. The peers' span grows from {fmt(t4['gpu_0_tok256']['span'])} to {fmt(t4['gpu_100_tok256']['span'])} µs, and the share of the wait from {100 * t4['gpu_0_tok256']['shareW']:.0f} % to {100 * t4['gpu_100_tok256']['shareW']:.0f} %.</li>
<li>With 256 tokens the data plane is only about {fmt(t4['gpu_0_tok256']['data'], 0)} µs. So even a wait of a few tens of µs is a large share of the measured kernel time.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> For a 256-token dispatch, the opening-barrier wait is {100 * t4['gpu_0_tok256']['shareW']:.0f} % of the peers' kernel time with no injected delay and {100 * t4['gpu_100_tok256']['shareW']:.0f} % with 100 µs on {G(0)}'s GPU. The data plane ({fmt(t4['gpu_100_tok256']['data'], 0)} µs) does not change.</div>
<div class="warnbox"><b>Limits of Test 4.</b> Only one delay (100 µs), which is close to the size of the hidden part, so the extra wait is small and noisy (per-repeat wait {rng('gpu_100_tok256', 'wait', PEERS)} µs). Larger delays were not measured with 256 tokens.</div>

<h2>7. Not tested</h2>
<p>All runs delay exactly one GPU, before a single dispatch, with an idle GPU and the host waiting in <code>dist.barrier()</code> just before. Delays that come from a long preceding kernel in a real pipeline, several late GPUs, and the combine kernel were not tested.</p>

<h2>8. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>The late GPU can be named, and the others' wait is fully explained by it.</b> Every GPU is released {min(rml_all):.1f}–{max(rml_all):.1f} µs after the last arrival (Test 1). So once the stamps are on one clock, "GPU 5 waited {ex_w:.0f} µs" can be turned into "GPU 5 waited for GPU 4, which arrived {ex_a:.0f} µs after it" (Test 1, Figure 3).</li>
<li><b>What the others pay depends on where the delay is.</b> A busy GPU: about X − {H_big:.0f} µs of extra wait (Test 2). A busy host: {fmt(Wh100 - W0_3)} µs of extra wait for 100 µs (Test 3), against {fmt(Wg100 - W0_3)} µs for the same 100 µs on the GPU (Test 3).</li>
<li><b>The hidden {H_big:.0f} µs are mostly the normal launch time</b>: about {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs from call to kernel entry on the on-time GPUs (Test 2), plus about {min(DEC[n]['d'] for n in DEC):.0f}–{max(DEC[n]['d'] for n in DEC):.0f} µs of head start that the test harness gives the spin kernel (Test 2). The first part is measured, but how it splits into host work and GPU launch latency is inferred, not measured. Neither part is expected in a pipeline where the host runs ahead of the GPU (Test 2, limits; not tested). With 256 tokens, {fmt(H4, 0)} of the 100 µs were hidden (Test 4), and the peers' call → entry with no delay was {fmt(t4['gpu_0_tok256']['c2ep'])} µs (Test 4) against {fmt(t2['gpu_0']['c2ep'])} µs with 4,096 tokens (Test 2). With 5 repeats per run it is not clear whether this difference is real.</li>
<li><b>The host call stamp tells a slow host from a busy GPU</b>: for 100 µs on the host, the call lag is {fmt(X100h['CLm'])} µs and {G(0)}'s call → entry is normal; for a delay on the GPU, the call lag is only {fmt(t3['gpu_2000']['CLm'])}–{fmt(X100g['CLm'])} µs and {G(0)}'s call → entry grows (Test 3).</li>
<li><b>Skew is waiting, not slower communication.</b> The data plane is the same for all delays (Test 2: each GPU within {max(max(med(n, 'data', [r]) for n in SWEEP) - min(med(n, 'data', [r]) for n in SWEEP) for r in range(4)):.0f} µs; Test 4: {fmt(t4['gpu_100_tok256']['data'], 0)} µs). For a short dispatch the wait is a large share of the kernel time ({100 * t4['gpu_100_tok256']['shareW']:.0f} % with 100 µs on the GPU, Test 4).</li>
</ol>

<h2>9. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li>DeepEP's dispatch starts with a barrier across all GPUs (on NVLink: each GPU adds 1 to a word on every GPU, then polls its own word until all have arrived). So a dispatch kernel's duration on one GPU includes the time it waited for the slowest GPU to start. Any measurement of "communication time" that uses kernel durations includes this waiting.</li>
<li>To attribute that waiting, three stamps per GPU are enough: kernel entry, barrier arrive and barrier release, put on one clock with an in-run clock calibration. To say whether the late GPU was late on the host or on the GPU, a host stamp just before <code>buffer.dispatch()</code> is needed as well.</li>
<li><code>buffer.dispatch()</code> goes through Python checks, the C++ runtime (stream wait, allocations), a JIT-cache lookup and a cooperative launch before the kernel starts. With an idle GPU, the time from the call to the kernel's first instruction was about {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs here (Test 2, 4,096 tokens). How that time divides among these steps was not measured.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Headline "the on-time ranks pay the delay minus about 85 µs; the 85 µs is the host-side cost of <code>buffer.dispatch()</code> before the kernel is enqueued".</b> Imprecise, and the explanation was presented as measured. The hidden part is {H_big:.0f} µs (median per repeat at X = 500 and 2,000 µs; range {H_lo:.0f}–{H_hi:.0f}). It is now derived step by step (Test 2): about {min(DEC[n]['c2e_p'] for n in DEC):.0f}–{max(DEC[n]['c2e_p'] for n in DEC):.0f} µs is the peers' normal call → entry time, about {min(DEC[n]['d'] for n in DEC):.0f}–{max(DEC[n]['d'] for n in DEC):.0f} µs is a head start of the spin kernel created by the test harness, minus {G(0)}'s later call and the barrier base cost, plus the no-delay wait W(0). That the call → entry time is host work inside <code>buffer.dispatch()</code> is an inference; no stamp separates host work from launch latency.</li>
<li><b>"About 85 µs of GPU-side slack before a dispatch is free; a preceding kernel that overruns by less than that costs the others nothing."</b> Wrong as a general statement. The slack exists only because in this test the GPU was idle and the host started the call after a barrier. In a pipeline where the host runs ahead, it is expected not to exist (not tested). This is now a limit of Test 2 with a proposed GPU measurement. The reference to the decode critical path of another experiment was removed.</li>
<li><b>"In every case the entry lag recovered from the aligned clocks matches the wait."</b> Wrong for X = 0 and 20 µs: there {G(0)} is usually not the last GPU (entry lag −11.8 and +5.4 µs vs waits of 11.5 and 14.2 µs). The old Figure 3 hid the negative value by clipping it to 0.5 µs on a log axis, and compared only with rank 1. Replaced by Test 1: wait = (last arrival − own arrive) + {min(rml_all):.1f}–{max(rml_all):.1f} µs, for every GPU in every repeat.</li>
<li><b>"In host mode the call itself is late."</b> True, but the old report did not show it; it plotted only call → entry. The call lag is now measured directly on the shared host clock (Test 3).</li>
<li><b>"In the 256-token case the wait is most of the kernel (30 µs of a 75 µs span)."</b> Wrong: 30 of 75 µs is {100 * 30.5 / 75:.0f} %. The median share is {100 * t4['gpu_100_tok256']['shareW']:.0f} % (Test 4).</li>
<li><b>"The data plane is 541 µs without and 543 µs with the largest delay."</b> Correct as a median over ranks 1–3, but it hid that {G(1)}'s data plane is about 50 µs longer than the others' in every run. Per-GPU values are now shown.</li>
<li><b>"Rank 0's own wait stays at 4 µs."</b> Only when {G(0)} is the last GPU (X ≥ 100 µs). With no delay it waits a median {fmt(med('gpu_0', 'wait', [0]))} µs.</li>
<li><b>"Host-to-GPU mapping good to ±5 µs; GPU-to-GPU alignment about 0.1 µs."</b> Imprecise. ±{max(all_hb):.0f} µs bounds the absolute mapping, but differences between GPUs agree with the shared host clock within {max(xcheck):.1f} µs. The GPU offsets close triangles within {max(all_tri) / 1e3:.2f} µs but move by up to {max(all_drift) / 1e3:.2f} µs during one repeat (section 2.3).</li>
<li><b>"A host stamp per launch is the only signal that distinguishes a GPU-side from a host-side cause."</b> Overstated. Among the stamps recorded here it is the only one; a stamp at the end of the preceding GPU work could also do it (not tested). "Costs 50 tiny launches per repeat" is 2 × 50 (steps 3 and 8).</li>
<li><b>Method.</b> The earlier method section reused the shared procedure text, which describes a Kineto timing step that E6 skips, and called the release stamp an SM-0 stamp (it is the latest of the 16 SMs). The steps are now E6's own (section 2.1).</li>
</ol></div>
'''
meta = f"experiment E6 · runs {t_first} – {t_last[11:]} · 4 × H100 on host GPUs 4–7 · scripts: e6_sweep.py, common/run_dispatch.py, e6_analyze.py"
html = report.page('E6 · One late GPU: who waits, how long, and why',
                   'GPU 4 is made late by a known amount before a DeepEP dispatch, on its GPU or on its host. Four tests check whether the stamps name the late GPU, how much of the delay the other GPUs pay, and whether host stamps tell the two kinds of delay apart.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
print(f'H_big={H_big:.1f} range {H_lo:.1f}-{H_hi:.1f}; W0={W0:.1f}; host W={Wh100:.1f} gpu W={Wg100:.1f}; share256={t4["gpu_0_tok256"]["shareW"]:.2f}/{t4["gpu_100_tok256"]["shareW"]:.2f}')
print({n: {k: round(v, 1) for k, v in DEC[n].items()} for n in DEC})
