"""Build report.html for E9 from results/*.pt.

E9 ran five configurations of one procedure (e9_sweep.py). The report presents six tests: the clock mapping that the
host-side numbers depend on (Test 1), the breakdown of the reference run (Test 2), the gap between the traced kernel
duration and the Kineto kernel duration (Test 3), and three comparisons against the reference run: CPU sync off
(Test 4), SM count (Test 5) and padded slot counters (Test 6). A test's section only uses the runs that belong to
that test. Section 9 is the only place where results from different tests meet, and it names the test of every number.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, traceload as TLD
from viz import PALETTE, MUTED, INK

HOST_GPU = [4, 5, 6, 7]                      # rank r runs on host GPU 4 + r (CUDA_VISIBLE_DEVICES=4,5,6,7 in common/sweep.py)
G = lambda r: f'GPU {HOST_GPU[r]}'
CASES = ['base_sms16', 'nocpusync_sms16', 'base_sms4', 'base_sms32', 'padded_sms16']
NAME = {'base_sms16': 'reference (16 SMs, CPU sync on)', 'nocpusync_sms16': '16 SMs, CPU sync off', 'base_sms4': '4 SMs',
        'base_sms32': '32 SMs', 'padded_sms16': '16 SMs, padded counters'}
SHORT = {'base_sms16': 'reference', 'nocpusync_sms16': 'CPU sync off', 'base_sms4': '4 SMs', 'base_sms32': '32 SMs', 'padded_sms16': 'padded counters'}
DROP = 1                                     # the first traced repeat of every run is dropped (see Test 4 for why)
rng = np.random.default_rng(0)


def med(x): return float(np.median(x))
def pc(x, p): return float(np.percentile(x, p))


# =====================================================================================================
# Load every run and turn the stamps into per-(rank, repeat) samples
# =====================================================================================================
def load_case(name):
    run = TLD.load(os.path.join(HERE, 'results', f'{name}.pt')); a = run['args']; NR = run['NR']; K = a['topk']
    S = {k: [] for k in ['rank', 'rep', 'call_h', 'ret_h', 'sync_h', 'call', 'ret', 'entry', 'open', 'D', 'E', 'F', 'H', 'lastw',
                         'close', 'end', 'maperr', 'slope_ppm', 'map_span']}
    P = {k: [] for k in ['entry_skew', 'call_skew', 'last_rank', 'last_span', 'cal_diff', 'rep', 'rtt']}
    first = {}
    atomic = []
    for i in range(run['nrep']):
        ent0, calls = [], []
        for r in range(NR):
            rep = run['ranks'][r]['reps'][i]; h = rep['host']; sm = rep['sm']; w = rep['warp']
            (h0, g0, e0), (h1, g1, e1) = h['map0'], h['map1']
            slope = (g1 - g0) / (h1 - h0)
            m = lambda x: g0 + (x - h0) * slope                      # host ns -> this GPU's %globaltimer ns
            done = w[:, 1][w[:, 1] > 0]
            vals = dict(rank=r, rep=i, call_h=h['call'], ret_h=h['ret'], sync_h=h['sync'], call=m(h['call']), ret=m(h['ret']),
                        entry=sm[0][0], open=max(sm[2]), D=sm[4][0], E=sm[5][0], F=sm[6][0], H=sm[7][0] if sm[7][0] else np.nan,
                        lastw=int(done.max()), close=max(sm[10]), end=max(sm[11]), maperr=max(e0, e1), slope_ppm=(slope - 1) * 1e6,
                        map_span=h1 - h0)
            if i < DROP:
                first.setdefault('call_to_ret_us', []).append((h['ret'] - h['call']) / 1e3)
                first.setdefault('call_to_entry_us', []).append((vals['entry'] - vals['call']) / 1e3)
                first.setdefault('end_to_ret_us', []).append((vals['ret'] - vals['end']) / 1e3)
                continue
            for k, v in vals.items(): S[k].append(v)
            ent0.append(TLD.to_rank0_clock(run, i, r, sm[0][0])); calls.append(h['call'])
            atomic += TLD.atomic_latencies(rep, K).tolist()
        if i < DROP:
            c = run['raw']['ranks'][0]['clocks'][i]
            first['cal_diff_max'] = max(abs(c['after']['offset'][k] - v) for k, v in c['before']['offset'].items())
            continue
        last = int(np.argmax(ent0)); sm = run['ranks'][last]['reps'][i]['sm']
        c = run['raw']['ranks'][0]['clocks'][i]
        P['entry_skew'].append((max(ent0) - min(ent0)) / 1e3); P['call_skew'].append((max(calls) - min(calls)) / 1e3)
        P['last_rank'].append(last); P['last_span'].append((max(sm[11]) - sm[0][0]) / 1e3); P['rep'].append(i)
        P['cal_diff'] += [abs(c['after']['offset'][k] - v) for k, v in c['before']['offset'].items()]
        P['rtt'] += list(c['before']['rtt'].values()) + list(c['after']['rtt'].values())
    S = {k: np.array(v, dtype=float) for k, v in S.items()}; P = {k: np.array(v, dtype=float) for k, v in P.items()}
    us = lambda a_, b_: (S[b_] - S[a_]) / 1e3                         # duration between two stamps of the same sample, µs
    # derived per-sample durations (µs)
    D = dict(total=(S['ret_h'] - S['call_h']) / 1e3, to_sync=(S['sync_h'] - S['call_h']) / 1e3, ret_to_sync=(S['sync_h'] - S['ret_h']) / 1e3,
             launch=us('call', 'entry'), open=us('entry', 'open'), count=us('open', 'F'), c_D=us('open', 'D'), c_E=us('D', 'E'),
             c_F=us('E', 'F'), mailbox=us('F', 'H'), after_H=us('H', 'ret'), after_F=us('F', 'ret'), data=us('open', 'lastw'),
             closeb=us('lastw', 'close'), exit=us('close', 'end'), end_to_ret=us('end', 'ret'), span=us('entry', 'end'),
             call_to_H=us('call', 'H'), call_to_F=us('call', 'F'), call_to_end=us('call', 'end'), open_to_end=us('open', 'end'))
    # how much earlier this rank entered than the latest rank of the same repeat (rank-0 clock)
    gap = []
    for i, r in zip(S['rep'].astype(int), S['rank'].astype(int)):
        ents = [TLD.to_rank0_clock(run, i, q, run['ranks'][q]['reps'][i]['sm'][0][0]) for q in range(NR)]
        gap.append((max(ents) - ents[r]) / 1e3)
    D['gap'] = np.array(gap)
    D['call_late'] = np.array([(S['call_h'][j] - S['call_h'][(S['rep'] == S['rep'][j])].min()) / 1e3 for j in range(len(S['rep']))])
    kin = [run['ranks'][r]['t_untraced_s'] * 1e6 for r in range(NR)]; kin_on = [run['ranks'][r]['t_traced_s'] * 1e6 for r in range(NR)]
    warps = run['ranks'][0]['reps'][1]['warp']; act = warps[warps[:, 0] > 0]
    tpw = np.bincount(act[:, 2].numpy().astype(int))
    return dict(S=S, P=P, D=D, first=first, atomic=np.array(atomic), kin=kin, kin_on=kin_on, args=a, time=run['raw']['time'],
                nrep=run['nrep'], nwarps=len(act), tok_per_warp=tpw, NR=NR, auto_sms=run['raw']['ranks'][0]['auto_sms'])


C = {n: load_case(n) for n in CASES}
ref = C['base_sms16']; NREP = ref['nrep']; NKEPT = NREP - DROP; NS = 4 * NKEPT


def boot_diff(a, b, key='total', n=2000):
    """95 % interval of median(b) - median(a), resampling whole repeats (the 4 ranks of a repeat stay together)."""
    ra, rb = a['S']['rep'], b['S']['rep']; ua, ub = np.unique(ra), np.unique(rb)
    ga = {u: a['D'][key][ra == u] for u in ua}; gb = {u: b['D'][key][rb == u] for u in ub}
    out = []
    for _ in range(n):
        xa = np.concatenate([ga[u] for u in rng.choice(ua, len(ua))]); xb = np.concatenate([gb[u] for u in rng.choice(ub, len(ub))])
        out.append(np.median(xb) - np.median(xa))
    return pc(out, 2.5), pc(out, 97.5)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def fmt(x, d=1): return f'{x:.{d}f}'


# =====================================================================================================
# Test 1: clock mapping
# =====================================================================================================
t1_rows = []
for n in CASES:
    c = C[n]; S = c['S']
    t1_rows.append([NAME[n], fmt(med(S['maperr']) / 1e3), fmt(pc(S['maperr'], 99) / 1e3), fmt(med(S['map_span']) / 1e6, 2),
                    f'{med(np.abs(S["slope_ppm"])):.0f} / {pc(np.abs(S["slope_ppm"]), 99):.0f}',
                    f'{med(c["P"]["rtt"]) / 1e3:.2f}', f'{med(c["P"]["cal_diff"]):.0f} / {pc(c["P"]["cal_diff"], 99):.0f} / {max(c["P"]["cal_diff"]):.0f}'])
all_maperr = np.concatenate([C[n]['S']['maperr'] for n in CASES]) / 1e3
all_cal = np.concatenate([C[n]['P']['cal_diff'] for n in CASES]); all_rtt = np.concatenate([C[n]['P']['rtt'] for n in CASES]) / 1e3

map_svg = '''<svg viewBox="0 0 880 300" role="img" aria-label="Host-to-GPU clock mapping: the host reads its clock, launches a one-thread kernel that reads the GPU timer, waits for the result and reads its clock again; the GPU reading happened somewhere between the two host readings">
<defs><marker id="m1" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">One mapping sample (common/hostclock.py, repeated 50 times; the tightest sample is kept)</text>
<text x="20" y="72" class="head">host</text><text x="20" y="182" class="head">GPU</text>
<line x1="90" y1="68" x2="860" y2="68" class="ln-mut"/><line x1="90" y1="178" x2="860" y2="178" class="ln-mut"/>
<circle cx="200" cy="68" r="6" class="fill-ok"/><text x="200" y="52" text-anchor="middle">h0 = read host clock</text>
<circle cx="720" cy="68" r="6" class="fill-ok"/><text x="720" y="52" text-anchor="middle">h1 = read host clock</text>
<path d="M206 74 L420 170" class="ln-acc" marker-end="url(#m1)"/><text x="230" y="156" class="small">launch kernel</text>
<circle cx="430" cy="178" r="6" class="fill-warn"/><text x="430" y="204" text-anchor="middle">g = one thread reads %globaltimer</text>
<path d="M440 172 L712 76" class="ln-acc" marker-end="url(#m1)"/><text x="600" y="128" class="small">write g to pinned memory, sync, read it</text>
<path d="M200 90 L720 90" class="ln"/><path d="M200 84 L200 96 M720 84 L720 96" class="ln"/>
<text x="460" y="106" text-anchor="middle" class="small">g was read at some host time between h0 and h1</text>
<text x="20" y="240" class="small">The mapping assumes g was read at the midpoint (h0 + h1) / 2. So the offset (GPU clock − host clock) = g − (h0 + h1) / 2,</text>
<text x="20" y="258" class="small">and it is wrong by at most (h1 − h0) / 2, the "half bracket". One sample is taken before the dispatch (map0) and one after (map1).</text>
<text x="20" y="276" class="small">A host stamp h is mapped by the straight line through the two samples: GPU time = g0 + (h − h0) · (g1 − g0) / (h1 − h0).</text>
</svg>'''

# =====================================================================================================
# Test 2: reference run, breakdown and what dispatch() waits for
# =====================================================================================================
R = ref['D']
seg_def = [
    ('launch path', 'h_call (mapped)', 'g_entry', 'host → GPU', 'launch', '±5'),
    ('opening barrier', 'g_entry', 'g_open', 'GPU', 'open', '0'),
    ('count exchange', 'g_open', 'g_F', 'GPU', 'count', '0'),
    ('<span style="padding-left:1.2em">· all SMs\' counts summed on SM 0</span>', 'g_open', 'g_D', 'GPU', 'c_D', '0'),
    ('<span style="padding-left:1.2em">· counts sent to the other GPUs</span>', 'g_D', 'g_E', 'GPU', 'c_E', '0'),
    ('<span style="padding-left:1.2em">· wait for the other GPUs\' counts</span>', 'g_E', 'g_F', 'GPU', 'c_F', '0'),
    ('mailbox write', 'g_F', 'g_H', 'GPU', 'mailbox', '0'),
    ('after mailbox', 'g_H', 'h_ret (mapped)', 'GPU → host', 'after_H', '±5'),
    ('<span><i>in parallel:</i> sending tokens</span>', 'g_open', 'g_lastwarp', 'GPU', 'data', '0'),
    ('<span><i>in parallel:</i> closing barrier</span>', 'g_lastwarp', 'g_close', 'GPU', 'closeb', '0'),
    ('<span><i>in parallel:</i> kernel exit</span>', 'g_close', 'g_end', 'GPU', 'exit', '0'),
    ('<span><i>in parallel:</i> kernel end → return</span>', 'g_end', 'h_ret (mapped)', 'GPU → host', 'end_to_ret', '±5'),
    ('call → return (whole call)', 'h_call', 'h_ret', 'host only', 'total', '0'),
]
t2_rows = [[s, a_, b_, clk, fmt(med(R[k])), fmt(pc(R[k], 90)), fmt(pc(R[k], 99)), err]
           for s, a_, b_, clk, k, err in seg_def]
chain = ['launch', 'open', 'count', 'mailbox', 'after_H']
chain_sum = sum(med(R[k]) for k in chain)

# which event is dispatch() waiting for? spread of (return - event) for each candidate event
S = ref['S']
anchors = [('h_call (host clock)', (S['ret_h'] - S['call_h']) / 1e3), ('g_entry: kernel start', (S['ret'] - S['entry']) / 1e3),
           ('g_open: opening barrier left', (S['ret'] - S['open']) / 1e3), ('g_F: all counts received', (S['ret'] - S['F']) / 1e3),
           ('g_H: mailbox written', (S['ret'] - S['H']) / 1e3), ('g_lastwarp: last token sent', (S['ret'] - S['lastw']) / 1e3),
           ('g_end: kernel end', (S['ret'] - S['end']) / 1e3)]
t2b_rows = [[nm, fmt(med(x)), fmt(pc(x, 5)), fmt(pc(x, 95)), fmt(pc(x, 95) - pc(x, 5)), fmt(np.std(x))] for nm, x in anchors]
spread = {nm: pc(x, 95) - pc(x, 5) for nm, x in anchors}
rho_ref = spearman(R['call_to_H'], R['total']); end_before_ret = float(np.mean(S['end'] < S['ret']))
slope_ref = float(np.polyfit(R['call_to_H'], R['total'], 1)[0])


def stamp_medians(c):
    """Median time of each stamp after the host call (µs), and the median return."""
    D = c['D']; S_ = c['S']
    rel = lambda k: med((S_[k] - S_['call']) / 1e3)
    out = dict(entry=rel('entry'), open=rel('open'), F=rel('F'), lastw=rel('lastw'), close=rel('close'), end=rel('end'), ret=med(D['total']))
    out['H'] = rel('H') if not np.isnan(S_['H']).all() else None
    return out


def draw_timeline(ax, M, title, xmax):
    """Lanes: host (top), SM 0 notify warps (middle), dispatch warps on all SMs (bottom). Bars between median stamp times."""
    y_host, y_ntf, y_dat = 2.0, 1.0, 0.0; hgt = 0.5
    ax.broken_barh([(0, M['entry'])], (y_host - hgt / 2, hgt), color='#C9D1DA')
    ax.broken_barh([(M['entry'], M['ret'] - M['entry'])], (y_host - hgt / 2, hgt), color='#E4E8ED')
    ax.text(M['entry'] / 2, y_host, f'call → kernel start\n{M["entry"]:.0f} µs', ha='center', va='center', fontsize=8)
    mid_end = M['H'] if M['H'] is not None else M['F']
    lab = 'host waits for the mailbox,\nthen finishes the call' if M['H'] is not None else 'host finishes the call\n(no waiting for the GPU)'
    ax.text((M['entry'] + M['ret']) / 2, y_host, lab, ha='center', va='center', fontsize=8)
    ax.plot([M['ret']], [y_host], marker='|', ms=18, color=INK)
    ax.annotate(f'return {M["ret"]:.0f} µs', (M['ret'], y_host + hgt / 2), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
    # notify lane (SM 0)
    ax.broken_barh([(M['entry'], M['open'] - M['entry'])], (y_ntf - hgt / 2, hgt), color=PALETTE[3])
    ax.text((M['entry'] + M['open']) / 2, y_ntf, f'opening\nbarrier {M["open"] - M["entry"]:.0f}', ha='center', va='center', fontsize=7.5)
    ax.broken_barh([(M['open'], M['F'] - M['open'])], (y_ntf - hgt / 2, hgt), color=PALETTE[0])
    ax.annotate(f'count exchange {M["F"] - M["open"]:.0f} µs' + (' + mailbox write' if M['H'] is not None else ''),
                ((M['open'] + M['F']) / 2, y_ntf - hgt / 2), xytext=(M['end'] + 3, y_ntf - 0.5), textcoords='data', ha='left', va='center', fontsize=7.5,
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    ax.broken_barh([(mid_end, M['end'] - mid_end)], (y_ntf - hgt / 4, hgt / 2), color='#D5DBE2')
    # data lane
    ax.broken_barh([(M['open'], M['lastw'] - M['open'])], (y_dat - hgt / 2, hgt), color=PALETTE[2])
    ax.text((M['open'] + M['lastw']) / 2, y_dat, f'sending\ntokens {M["lastw"] - M["open"]:.0f}', ha='center', va='center', fontsize=7.5)
    ax.broken_barh([(M['lastw'], M['close'] - M['lastw'])], (y_dat - hgt / 2, hgt), color=PALETTE[1])
    ax.annotate(f'closing barrier {M["close"] - M["lastw"]:.0f} µs, kernel end at {M["end"]:.0f} µs', (M['close'], y_dat - hgt / 2),
                xytext=(6, -12), textcoords='offset points', ha='left', va='top', fontsize=7.5, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    if M['H'] is not None:
        ax.annotate('', xy=(M['ret'], y_host - hgt / 2), xytext=(M['H'], y_ntf + hgt / 2), arrowprops=dict(arrowstyle='->', color=PALETTE[6], lw=1.2, ls='--'))
    ax.set_yticks([y_dat, y_ntf, y_host]); ax.set_yticklabels(['GPU: dispatch\nwarps, all SMs', 'GPU: SM 0\nnotify warps', 'host thread'], fontsize=8)
    ax.set_ylim(-0.9, 2.75); ax.set_xlim(0, xmax); ax.grid(axis='y', visible=False)
    ax.set_title(title)


M_ref = stamp_medians(ref)
f, ax = viz.fig(9.2, 3.5)
draw_timeline(ax, M_ref, 'Reference run: median stamp times after h_call', 160)
ax.set_xlabel('µs after h_call')
fig_t2_timeline = viz.to_svg(f)

f, ax = viz.fig(9.2, 3.4, ncols=2, sharey=True)
for a_, key, lab, col, tit in [(ax[0], 'launch', 'h_call → g_entry, kernel start (µs)', PALETTE[7], '(a) Return vs kernel start'),
                               (ax[1], 'call_to_H', 'h_call → g_H, mailbox written (µs)', PALETTE[0], '(b) Return vs mailbox write')]:
    a_.scatter(R[key], R['total'], s=8, color=col, alpha=0.6, lw=0)
    off = med(R['total'] - R[key]); xx = np.array([R[key].min(), R[key].max()]); a_.plot(xx, xx + off, color=INK, lw=1)
    a_.set_xlabel(lab); a_.set_title(tit); a_.text(0.04, 0.93, f'line: y = x + {off:.1f}', transform=a_.transAxes, fontsize=8, va='top')
ax[0].set_ylabel('h_call → h_ret (µs)')
fig_t2_scatter = viz.to_svg(f)

predict_svg = '''<svg viewBox="0 0 880 270" role="img" aria-label="Two predictions for a run where the kernel part after the mailbox write gets longer: if dispatch returns a fixed time after the kernel ends, the return moves later; if it returns a fixed time after the mailbox write, the return stays where it is">
<text x="20" y="22" class="head">Prediction 1: return = kernel end + fixed time</text>
<text x="460" y="22" class="head">Prediction 2: return = mailbox write + fixed time</text>
<g transform="translate(20,40)">
<text x="0" y="14" class="small">16 SMs</text>
<rect x="60" y="2" width="200" height="18" rx="4" class="box"/><rect x="140" y="2" width="5" height="18" class="fill-warn"/><rect x="255" y="2" width="5" height="18" class="fill-bad"/>
<path d="M260 11 L330 11" class="ln-bad"/><circle cx="330" cy="11" r="4" class="fill-bad"/>
<text x="0" y="52" class="small">4 SMs</text>
<rect x="60" y="40" width="250" height="18" rx="4" class="box"/><rect x="140" y="40" width="5" height="18" class="fill-warn"/><rect x="305" y="40" width="5" height="18" class="fill-bad"/>
<path d="M310 49 L380 49" class="ln-bad"/><circle cx="380" cy="49" r="4" class="fill-bad"/>
<text x="142" y="80" class="small" text-anchor="middle">g_H</text><text x="308" y="80" class="small" text-anchor="middle">g_end</text>
<text x="0" y="110" class="small">The kernel after the mailbox gets longer, so the</text>
<text x="0" y="126" class="small">return moves later by the same amount.</text>
<text x="0" y="148" class="small">h_ret − g_end: the same in both runs.</text>
<text x="0" y="166" class="small">h_ret − g_H: larger with 4 SMs.</text>
</g>
<g transform="translate(460,40)">
<text x="0" y="14" class="small">16 SMs</text>
<rect x="60" y="2" width="200" height="18" rx="4" class="box"/><rect x="140" y="2" width="5" height="18" class="fill-warn"/><rect x="255" y="2" width="5" height="18" class="fill-bad"/>
<path d="M145 -2 L330 -2 L330 11" class="ln-acc"/><circle cx="330" cy="11" r="4" class="fill-acc"/>
<text x="0" y="52" class="small">4 SMs</text>
<rect x="60" y="40" width="250" height="18" rx="4" class="box"/><rect x="140" y="40" width="5" height="18" class="fill-warn"/><rect x="305" y="40" width="5" height="18" class="fill-bad"/>
<path d="M145 36 L330 36 L330 49" class="ln-acc"/><circle cx="330" cy="49" r="4" class="fill-acc"/>
<text x="142" y="80" class="small" text-anchor="middle">g_H</text><text x="308" y="80" class="small" text-anchor="middle">g_end</text>
<text x="0" y="110" class="small">The return stays where it is, as long as the</text>
<text x="0" y="126" class="small">kernel still ends before it.</text>
<text x="0" y="148" class="small">h_ret − g_H: the same in both runs.</text>
<text x="0" y="166" class="small">h_ret − g_end: smaller with 4 SMs.</text>
</g>
<text x="20" y="250" class="small">Dot = return. Orange mark = mailbox write (g_H). Red mark = kernel end (g_end). Table 5 gives both differences for 4, 16 and 32 SMs.</text>
</svg>'''

# =====================================================================================================
# Test 3: kernel duration in the traced run vs Kineto
# =====================================================================================================
P = ref['P']
last_counts = np.bincount(P['last_rank'].astype(int), minlength=4)
t3_rows = []
for r in range(4):
    sel = ref['S']['rank'] == r
    t3_rows.append([G(r), fmt(ref['kin'][r]), fmt(ref['kin_on'][r]), fmt(med(R['span'][sel])), fmt(med(R['open'][sel])),
                    fmt(med(R['call_late'][sel])), f'{last_counts[r]} / {NKEPT}'])
is_last = R['gap'] == 0
A_last, A_other = med(R['open'][is_last]), med(R['open'][~is_last])
A_minus_gap = med(R['open'] - R['gap'])
pear_skew = float(np.corrcoef(P['call_skew'], P['entry_skew'])[0, 1])
kin_mean = float(np.mean(ref['kin'])); kin_on_mean = float(np.mean(ref['kin_on']))
late_gpu = int(np.argmax([med(R['call_late'][ref['S']['rank'] == r]) for r in range(4)]))

f, ax = viz.fig(9.2, 3.5, ncols=2)
a0 = ax[0]
a0.scatter(R['gap'], R['open'], s=8, color=PALETTE[3], alpha=0.7, lw=0)
xx = np.array([0, R['gap'].max()]); a0.plot(xx, xx + A_minus_gap, color=INK, lw=1)
a0.set_xlabel('latest entry − own entry (µs)'); a0.set_ylabel('opening barrier (µs)')
a0.set_title('(a) Barrier time vs how early the GPU started'); a0.text(0.04, 0.93, f'line: y = x + {A_minus_gap:.1f}', transform=a0.transAxes, fontsize=8, va='top')
a1 = ax[1]
a1.scatter(P['call_skew'], P['entry_skew'], s=10, color=PALETTE[0], alpha=0.7, lw=0)
mx = max(P['call_skew'].max(), P['entry_skew'].max()); a1.plot([0, mx], [0, mx], color=INK, lw=1)
a1.set_xlabel('host call skew (µs)'); a1.set_ylabel('kernel entry skew (µs)')
a1.set_title('(b) Entry skew vs host call skew'); a1.text(0.04, 0.93, 'line: y = x', transform=a1.transAxes, fontsize=8, va='top')
fig_t3 = viz.to_svg(f)

# =====================================================================================================
# Test 4: CPU sync off
# =====================================================================================================
nc = C['nocpusync_sms16']; N = nc['D']
rho_nc = spearman(N['call_to_F'], N['total']); end_after_ret_nc = float(np.mean(nc['S']['end'] > nc['S']['ret']))
ci_nc = boot_diff(ref, nc)
t4_metrics = [
    ('h_call → h_ret, p50 (µs)', lambda c: med(c['D']['total'])), ('h_call → h_ret, p99 (µs)', lambda c: pc(c['D']['total'], 99)),
    ('launch path h_call → g_entry (µs)', lambda c: med(c['D']['launch'])), ('opening barrier (µs)', lambda c: med(c['D']['open'])),
    ('count exchange g_open → g_F (µs)', lambda c: med(c['D']['count'])), ('sending tokens g_open → g_lastwarp (µs)', lambda c: med(c['D']['data'])),
    ('h_ret − g_F, p50 (µs)', lambda c: med(c['D']['after_F'])), ('h_ret − g_F, 5–95 % spread (µs)', lambda c: pc(c['D']['after_F'], 95) - pc(c['D']['after_F'], 5)),
    ('rank correlation of (h_ret − h_call) with (g_F − h_call)', lambda c: spearman(c['D']['call_to_F'], c['D']['total'])),
    ('samples where the kernel ends after h_ret (%)', lambda c: 100 * float(np.mean(c['S']['end'] > c['S']['ret']))),
    ('h_ret → h_sync (µs)', lambda c: med(c['D']['ret_to_sync'])), ('h_call → h_sync (µs)', lambda c: med(c['D']['to_sync'])),
    ('Kineto kernel time, mean of 4 GPUs (µs)', lambda c: float(np.mean(c['kin']))),
]
t4_rows = [[nm, (f'{fn(ref):.2f}' if 'correlation' in nm else fmt(fn(ref))), (f'{fn(nc):.2f}' if 'correlation' in nm else fmt(fn(nc)))] for nm, fn in t4_metrics]
f, axs = viz.fig(9.2, 6.2, nrows=2, sharex=True)
draw_timeline(axs[0], M_ref, '(a) CPU sync on (reference run)', 160)
draw_timeline(axs[1], stamp_medians(nc), '(b) CPU sync off', 160)
axs[1].set_xlabel('µs after h_call')
fig_t4 = viz.to_svg(f)
ex = nc['first']
nc_rep1 = nc['D']['total'][nc['S']['rep'] == 1]; nc_rep1_er = nc['D']['end_to_ret'][nc['S']['rep'] == 1]
nc_wo1 = nc['D']['total'][nc['S']['rep'] != 1]
worst_rows = (4 * 4096 * 8 + 127 * 64 + 127) // 128 * 128     # num_ranks * num_max_tokens * min(topk, local experts) + alignment, aligned

# =====================================================================================================
# Test 5: SM count
# =====================================================================================================
SMC = ['base_sms4', 'base_sms16', 'base_sms32']
t5_metrics = [
    ('dispatch warps that ran / tokens per warp', None),
    ('Kineto kernel time, mean of 4 GPUs (µs)', lambda c: float(np.mean(c['kin']))),
    ('kernel span g_entry → g_end of the last-starting GPU (µs)', lambda c: med(c['P']['last_span'])),
    ('sending tokens g_open → g_lastwarp (µs)', lambda c: med(c['D']['data'])),
    ('opening barrier (µs)', lambda c: med(c['D']['open'])),
    ('count exchange g_open → g_F (µs)', lambda c: med(c['D']['count'])),
    ('<span style="padding-left:1.2em">· counts summed on SM 0, g_open → g_D (µs)</span>', lambda c: med(c['D']['c_D'])),
    ('<span style="padding-left:1.2em">· wait for other GPUs\' counts, g_E → g_F (µs)</span>', lambda c: med(c['D']['c_F'])),
    ('host after mailbox g_H → h_ret (µs)', lambda c: med(c['D']['after_H'])),
    ('g_end → h_ret (µs)', lambda c: med(c['D']['end_to_ret'])),
    ('h_call → g_H (µs)', lambda c: med(c['D']['call_to_H'])),
    ('h_call → h_ret, p50 (µs)', lambda c: med(c['D']['total'])),
    ('h_call → h_ret, p99 (µs)', lambda c: pc(c['D']['total'], 99)),
    ('h_call → h_sync (µs)', lambda c: med(c['D']['to_sync'])),
]


def tpw_str(c):
    t = c['tok_per_warp']; return f'{c["nwarps"]} / ' + ', '.join(f'{k}: {v}' for k, v in enumerate(t) if v)


t5_rows = [[nm] + [(tpw_str(C[n]) if fn is None else fmt(fn(C[n]))) for n in SMC] for nm, fn in t5_metrics]
ci_4 = boot_diff(ref, C['base_sms4']); ci_32 = boot_diff(ref, C['base_sms32'])
f, axs = viz.fig(9.2, 3.5, ncols=2)
xs = [4, 16, 32]
a0 = axs[0]
for key, lab, col in [('kin', 'Kineto', PALETTE[7]), ('last', 'last-starting GPU', PALETTE[6]), ('data', 'sending tokens', PALETTE[2])]:
    ys = [float(np.mean(C[n]['kin'])) if key == 'kin' else (med(C[n]['P']['last_span']) if key == 'last' else med(C[n]['D']['data'])) for n in SMC]
    a0.plot(xs, ys, marker='o', color=col); viz.end_label(a0, xs[-1], ys[-1], lab, col)
a0.set_xscale('log', base=2); a0.set_xticks(xs); a0.set_xticklabels([str(x) for x in xs]); a0.set_ylim(0, None)
a0.set_xlabel('SMs used by the kernel'); a0.set_ylabel('µs (median)'); a0.set_title('(a) GPU side')
a1 = axs[1]
for key, lab, col in [('to_sync', 'h_sync', PALETTE[4]), ('total', 'h_ret', PALETTE[0]), ('call_to_end', 'g_end', PALETTE[1]), ('call_to_H', 'g_H', PALETTE[3])]:
    ys = [med(C[n]['D'][key]) for n in SMC]
    a1.plot(xs, ys, marker='o', color=col); viz.end_label(a1, xs[-1], ys[-1], lab, col)
a1.set_xscale('log', base=2); a1.set_xticks(xs); a1.set_xticklabels([str(x) for x in xs]); a1.set_ylim(0, None)
a1.set_xlabel('SMs used by the kernel'); a1.set_ylabel('µs after h_call (median)'); a1.set_title('(b) After h_call')
f.subplots_adjust(wspace=0.4)
fig_t5 = viz.to_svg(f)

# =====================================================================================================
# Test 6: padded slot counters
# =====================================================================================================
pdd = C['padded_sms16']
ci_pd = boot_diff(ref, pdd)
t6_metrics = [
    ('slot-counter atomic, p50 (ns)', lambda c: pc(c['atomic'], 50), 0), ('slot-counter atomic, p99 (ns)', lambda c: pc(c['atomic'], 99), 0),
    ('atomics measured (lanes)', lambda c: len(c['atomic']), 0),
    ('sending tokens g_open → g_lastwarp (µs)', lambda c: med(c['D']['data']), 1),
    ('kernel span of the last-starting GPU (µs)', lambda c: med(c['P']['last_span']), 1),
    ('Kineto kernel time, mean of 4 GPUs (µs)', lambda c: float(np.mean(c['kin'])), 1),
    ('Kineto kernel time, range over the 4 GPUs (µs)', None, 1),
    ('h_call → h_ret, p50 (µs)', lambda c: med(c['D']['total']), 1), ('h_call → h_ret, p99 (µs)', lambda c: pc(c['D']['total'], 99), 1),
]
t6_rows = []
for nm, fn, d in t6_metrics:
    if fn is None: t6_rows.append([nm] + [f'{min(c["kin"]):.1f}–{max(c["kin"]):.1f}' for c in (ref, pdd)])
    else: t6_rows.append([nm] + [f'{fn(c):,.{d}f}' for c in (ref, pdd)])

# =====================================================================================================
# Hand-drawn figures: mechanism and procedure
# =====================================================================================================
mech_svg = '''<svg viewBox="0 0 880 440" role="img" aria-label="One dispatch call with CPU sync: on the host, the call prepares and launches the kernel, polls a mailbox in host memory, then allocates outputs, launches the copy epilogue and returns. On the GPU, the kernel passes an opening barrier, then notify warps on SM 0 exchange counts and write the mailbox while dispatch warps on all SMs send tokens; a closing barrier ends the kernel.">
<defs><marker id="ma" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One call of buffer.dispatch(...) with CPU sync on (not to scale). Stamps E9 records are in bold mono.</text>
<text x="20" y="62" class="head">host thread</text>
<rect x="120" y="44" width="200" height="34" rx="5" class="box"/><text x="220" y="60" text-anchor="middle" class="small">checks, allocations,</text><text x="220" y="72" text-anchor="middle" class="small">launch the dispatch kernel</text>
<rect x="324" y="44" width="200" height="34" rx="5" class="box-warn"/><text x="424" y="65" text-anchor="middle" class="small">poll the mailbox in a loop</text>
<rect x="528" y="44" width="250" height="34" rx="5" class="box"/><text x="653" y="60" text-anchor="middle" class="small">allocate outputs, launch copy epilogue,</text><text x="653" y="72" text-anchor="middle" class="small">build the handle (Python)</text>
<text x="120" y="98" class="mono" text-anchor="middle" font-weight="bold">h_call</text><text x="778" y="98" class="mono" text-anchor="middle" font-weight="bold">h_ret</text>
<path d="M120 40 L120 84 M778 40 L778 84" class="ln"/>
<rect x="800" y="44" width="60" height="34" rx="5" class="box"/><text x="830" y="60" text-anchor="middle" class="small">sync</text><text x="830" y="72" text-anchor="middle" class="mono">h_sync</text>
<text x="20" y="150" class="head">GPU, SM 0</text><text x="20" y="166" class="small">notify warps</text>
<text x="20" y="250" class="head">GPU, all SMs</text><text x="20" y="266" class="small">dispatch warps</text>
<rect x="190" y="128" width="110" height="160" rx="5" class="box-warn"/><text x="245" y="200" text-anchor="middle" class="small">opening</text><text x="245" y="214" text-anchor="middle" class="small">barrier</text><text x="245" y="228" text-anchor="middle" class="small">(all 4 GPUs)</text>
<text x="190" y="306" class="mono" text-anchor="middle" font-weight="bold">g_entry</text><text x="300" y="306" class="mono" text-anchor="middle" font-weight="bold">g_open</text>
<rect x="304" y="132" width="120" height="40" rx="5" class="box-acc"/><text x="364" y="149" text-anchor="middle" class="small">count tokens per</text><text x="364" y="162" text-anchor="middle" class="small">GPU and expert</text>
<rect x="428" y="132" width="44" height="40" rx="5" class="box-type"/><text x="450" y="156" text-anchor="middle" class="small">mail</text>
<rect x="476" y="138" width="126" height="28" rx="5" class="box"/><text x="539" y="156" text-anchor="middle" class="small">prefix sums, wait</text>
<text x="424" y="122" class="mono" text-anchor="middle" font-weight="bold">g_F</text><text x="472" y="122" class="mono" text-anchor="middle" font-weight="bold">g_H</text>
<rect x="304" y="236" width="300" height="40" rx="5" class="box-ok"/><text x="454" y="260" text-anchor="middle" class="small">send tokens to the 4 GPUs (cp.async.bulk over NVLink)</text>
<text x="590" y="324" class="mono" text-anchor="middle" font-weight="bold">g_lastwarp</text><path d="M604 278 L604 310" class="ln-mut"/>
<rect x="608" y="128" width="100" height="160" rx="5" class="box-warn"/><text x="658" y="214" text-anchor="middle" class="small">closing</text><text x="658" y="228" text-anchor="middle" class="small">barrier</text>
<text x="708" y="306" class="mono" text-anchor="middle" font-weight="bold">g_close</text>
<rect x="712" y="200" width="30" height="20" rx="3" class="box"/><text x="760" y="306" class="mono" text-anchor="middle" font-weight="bold">g_end</text>
<path d="M450 132 C450 110 470 100 480 82" class="ln-acc" marker-end="url(#ma)"/><text x="486" y="112" class="small">counts written into pinned host memory</text>
<path d="M190 84 L190 126" class="ln-mut" marker-end="url(#ma)"/><text x="196" y="110" class="small">launch</text>
<text x="20" y="352" class="small">The host can allocate the output tensors only when it knows how many tokens will arrive. With CPU sync on, the kernel</text>
<text x="20" y="368" class="small">writes these counts into the "mailbox", a small array in pinned host memory, and the host thread polls it.</text>
<text x="20" y="384" class="small">The dispatch warps do not wait for the counts: they start sending tokens as soon as the opening barrier is passed.</text>
<text x="20" y="400" class="small">With CPU sync off, the mailbox is not written (no g_H) and the host does not poll; it allocates outputs for the largest possible count.</text>
<text x="20" y="416" class="small">h_* = host clock (time.perf_counter_ns). g_* = the GPU's own %globaltimer. Exact definitions in section 2.2.</text>
</svg>'''

proc_svg = '''<svg viewBox="0 0 880 230" role="img" aria-label="One traced repeat in common/run_dispatch.py: GPU clock calibration, reset trace, first host-to-GPU mapping sample, barrier, zero stats, h_call, dispatch, h_ret, synchronize, h_sync, second mapping sample, copy trace, second calibration">
<defs><marker id="pa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One traced repeat, run by each of the 4 processes (100 repeats per run)</text>
<rect x="20" y="40" width="150" height="50" rx="6" class="box-type"/><text x="95" y="60" text-anchor="middle" class="small">1. GPU–GPU clock</text><text x="95" y="74" text-anchor="middle" class="small">calibration (ping-pong)</text>
<rect x="190" y="40" width="120" height="50" rx="6" class="box"/><text x="250" y="60" text-anchor="middle" class="small">2. zero the trace,</text><text x="250" y="74" text-anchor="middle" class="small">synchronize</text>
<rect x="330" y="40" width="130" height="50" rx="6" class="box-type"/><text x="395" y="60" text-anchor="middle" class="small">3. host↔GPU</text><text x="395" y="74" text-anchor="middle" class="small">sample map0</text>
<rect x="480" y="40" width="130" height="50" rx="6" class="box"/><text x="545" y="60" text-anchor="middle" class="small">4. dist.barrier()</text><text x="545" y="74" text-anchor="middle" class="small">(all 4 processes)</text>
<rect x="630" y="40" width="230" height="50" rx="6" class="box"/><text x="745" y="60" text-anchor="middle" class="small">5. zero the 64 statistics ints</text><text x="745" y="74" text-anchor="middle" class="small">(a small GPU memset)</text>
<rect x="20" y="120" width="300" height="50" rx="6" class="box-acc"/><text x="170" y="140" text-anchor="middle" class="small">6. h_call → buffer.dispatch(128 tokens) → h_ret</text><text x="170" y="154" text-anchor="middle" class="small">kernel writes the g_* stamps into the trace</text>
<rect x="340" y="120" width="170" height="50" rx="6" class="box"/><text x="425" y="140" text-anchor="middle" class="small">7. torch.cuda.synchronize()</text><text x="425" y="154" text-anchor="middle" class="small">→ h_sync</text>
<rect x="530" y="120" width="120" height="50" rx="6" class="box-type"/><text x="590" y="140" text-anchor="middle" class="small">8. host↔GPU</text><text x="590" y="154" text-anchor="middle" class="small">sample map1</text>
<rect x="670" y="120" width="190" height="50" rx="6" class="box-type"/><text x="765" y="140" text-anchor="middle" class="small">9. copy trace to host;</text><text x="765" y="154" text-anchor="middle" class="small">GPU–GPU calibration again</text>
<path d="M170 65 L188 65 M310 65 L328 65 M460 65 L478 65 M610 65 L628 65" class="ln-mut" marker-end="url(#pa)"/>
<path d="M745 90 L745 104 L170 104 L170 118" class="ln-mut" marker-end="url(#pa)"/>
<path d="M320 145 L338 145 M510 145 L528 145 M650 145 L668 145" class="ln-mut" marker-end="url(#pa)"/>
<text x="20" y="200" class="small">Nothing else runs on the GPUs. Repeat 1 of 100 is dropped from all statistics (Test 4 explains why). The kept data: 99 repeats × 4 GPUs = 396 samples per run.</text>
<text x="20" y="218" class="small">Before the 100 repeats: 3 warm-up dispatches, then the Kineto measurement (section 2, step 3).</text>
</svg>'''

# =====================================================================================================
# Source-code pointers (line numbers resolved when the report is built)
# =====================================================================================================
E9D = 'experiments/observability-exploration/h100x4/E9-decode-critical-path/'
CM = 'experiments/observability-exploration/h100x4/common/'
S9 = lambda pat, lab='': report.src(E9D + 'e9_analyze.py', pat, lab)
SW = lambda pat, lab='': report.src(E9D + 'e9_sweep.py', pat, lab)
RD = lambda pat, lab='': report.src(CM + 'run_dispatch.py', pat, lab)
TP = lambda pat, lab='': report.src(CM + 'apply_trace_patch.py', pat, lab)
DE = 'deep_ep/include/deep_ep/impls/ep/dispatch.cuh'
EH = 'csrc/buffers/ep.hpp'
SRC = {
 'setup': report.source_box([
    ('the five runs and their options', SW("('base_sms16'") + ', ' + SW("('nocpusync_sms16'") + ', ' + SW("('padded_sms16'")),
    ('sweep runner: builds the kernel variant, pins the processes to cores 52–103', report.src(CM + 'sweep.py', "cmd = ['taskset', '-c', '52-103'")),
    ('one process per GPU; DeepEP buffer, random tokens and routing', RD('def worker(') + ', ' + RD('scores = get_unbalanced_scores(')),
    ('warm-up (3 dispatches) and Kineto measurement (probes off, then on)', RD('# warm-up (JIT compile + first-touch)') + ', ' + RD('t_off = bench_kineto(')),
    ('the traced-repeat loop', RD('for r in range(args.repeats):')),
    ('host stamps h_call, h_ret, h_sync', RD("hts['call'] = time.perf_counter_ns()") + ', ' + RD("hts['ret'] = time.perf_counter_ns()") + ', ' + RD("hts['sync'] = time.perf_counter_ns()")),
    ('GPU stamps g_entry, g_open, g_D, g_E, g_F, g_H (inserted into the kernel)', TP('TR[trace::kSM + sm_idx * 32 + 0] = trace::now();') + ', ' + TP('TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + TP('TR[trace::kSM + 4] = trace::now();') + ', ' + TP('TR[trace::kSM + 5] = trace::now();') + ', ' + TP('TR[trace::kSM + 6] = trace::now();') + ', ' + TP('TR[trace::kSM + 7] = trace::now();')),
    ('GPU stamps g_lastwarp, g_close, g_end', TP('TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;') + ', ' + TP('TR[trace::kSM + sm_idx * 32 + 10] = trace::now();') + ', ' + TP('TR[trace::kSM + sm_idx * 32 + 11] = trace::now();')),
    ('trace decoding (stamps per SM, warp records)', report.src(CM + 'traceload.py', 'def load(path):')),
    ('this page', S9('# Load every run')),
 ]),
 't1': report.source_box([
    ('one mapping sample: tightest of 50 brackets', report.src(CM + 'hostclock.py', 'def sample(self, n=50):') + ', ' + report.src(CM + 'hostclock.py', 'if best is None or (h1 - h0) < best[2] * 2')),
    ('the one-thread timer kernel', report.src(CM + 'gtimer.cu', '__global__ void gt_kernel')),
    ('samples taken before the barrier and after the synchronize', RD("hts['map0'] = hc.sample()") + ', ' + RD("hts['map1'] = hc.sample()")),
    ('GPU–GPU calibration before and after each repeat', RD('c0 = cs.measure()') + ', ' + RD('c1 = cs.measure()') + ', offset at ' + report.src(CM + 'clocksync.py', 'off = ((rb[:, 0] - ra[:, 0])')),
    ('mean of the two calibrations; conversion to GPU 4\'s clock', report.src(CM + 'traceload.py', "cb, ca = clocks[i]['before']['offset']") + ', ' + report.src(CM + 'traceload.py', 'def to_rank0_clock(')),
    ('mapping of a host stamp (straight line through map0 and map1)', S9('m = lambda x: g0 + (x - h0) * slope')),
    ('Table 1', S9('# Test 1: clock mapping')),
 ]),
 't2': report.source_box([
    ('the call being timed', RD("do_cpu_sync=bool(args.cpu_sync)")),
    ('host side of the call: launch, mailbox poll, allocation, copy epilogue', report.src(EH, 'launch_dispatch(') + ', ' + report.src(EH, 'const auto start_cpu_time') + ', ' + report.src(EH, 'launch_dispatch_copy_epilogue(context->buffer')),
    ('kernel: notify warps and dispatch warps split after the opening barrier', report.src(DE, 'if (warp_idx < kNumNotifyWarps) {') + ', ' + report.src(DE, '// Iterate all tokens')),
    ('kernel: mailbox write (only when CPU sync is on)', report.src(DE, '// Write host workspace')),
    ('segments, Table 2 and Figure 4', S9('# Test 2: reference run')),
    ('Table 2b (spread of return − stamp) and Figure 5', S9('anchors = [')),
 ]),
 't3': report.source_box([
    ('Kineto measurement: 10 ms sleep kernel + all-reduce before each dispatch, L2 flush', report.src('deep_ep/utils/testing.py', 'torch.cuda._sleep(int(2e7))') + ', ' + report.src('deep_ep/utils/testing.py', 'flush_l2_cache(flush_l2)')),
    ('how run_dispatch.py calls it (50 iterations, kernel name dispatch_impl&lt;)', RD('t_off = bench_kineto(')),
    ('opening barrier in the kernel', report.src(DE, '// Barrier without TMA store flush')),
    ('latest-entering GPU, entry skew, host call skew; Table 3, Figure 6', S9('# Test 3: kernel duration')),
 ]),
 't4': report.source_box([
    ('option passed to the traced call (warm-up and Kineto always use CPU sync on)', RD("do_cpu_sync=bool(args.cpu_sync)") + ', ' + RD('async_with_compute_stream=False, do_cpu_sync=True')),
    ('CPU sync is a template parameter of the kernel (a new kernel variant)', report.src(DE, 'bool kDoCPUSync,')),
    ('without CPU sync: worst-case allocation, no polling', report.src(EH, 'allocate with the worst case')),
    ('stamp g_H sits inside the CPU-sync-only block', TP('TR[trace::kSM + 7] = trace::now();')),
    ('Table 4 and Figure 7', S9('# Test 4: CPU sync off')),
 ]),
 't5': report.source_box([
    ('the three runs', SW("('base_sms4'") + ', ' + SW("('base_sms16'") + ', ' + SW("('base_sms32'")),
    ('token-to-warp assignment (stride = warps per SM × SMs)', report.src(DE, 'const auto token_stride = kNumDispatchWarps * kNumSMs;')),
    ('count step on every SM, sum on SM 0', report.src(DE, '// Do full-grid reduction')),
    ('Table 5 and Figures 8–9', S9('# Test 5: SM count')),
 ]),
 't6': report.source_box([
    ('the padded build', SW("('padded_sms16'") + ', ' + TP('constexpr int kCounterStride = EP_TRACE_PAD_COUNTERS ? 32 : 1;')),
    ('the slot-counter atomic and its stamps', TP('const int64_t t_atomic_start = tr_on ? trace::now() : 0;') + ', ' + report.src(CM + 'traceload.py', 'def atomic_latencies(')),
    ('Table 6', S9('# Test 6: padded slot counters')),
 ]),
 'deepep': report.source_box([
    ('Python entry point; do_cpu_sync defaults to True', report.src('deep_ep/buffers/ep.py', 'do_cpu_sync = value_or(do_cpu_sync, True)') + ', ' + report.src('deep_ep/buffers/ep.py', 'result, event, deferred_epilogue = self.runtime.dispatch(') + ', ' + report.src('deep_ep/buffers/ep.py', 'def finalize_dispatch(')),
    ('C++: mailbox cleared, kernel launched', report.src(EH, 'std::fill_n(host_workspace_layout.get_scaleup_rank_count_ptr<false>()') + ', ' + report.src(EH, 'launch_dispatch(')),
    ('C++: host busy-waits on the mailbox (GIL released)', report.src(EH, 'pybind11::gil_scoped_release release;') + ', ' + report.src(EH, 'const auto start_cpu_time')),
    ('C++: outputs allocated, copy epilogue launched', report.src(EH, 'launch_dispatch_copy_epilogue(context->buffer')),
    ('automatic SM count (bandwidth model)', report.src('deep_ep/buffers/ep.py', 'def get_theoretical_num_sms(') + ', used at ' + report.src('deep_ep/buffers/ep.py', 'num_sms = self.get_theoretical_num_sms(num_experts, num_topk) if num_sms == 0')),
    ('kernel: opening barrier, count wait, mailbox write, token loop, closing barrier', report.src(DE, '// Barrier without TMA store flush') + ', ' + report.src(DE, '// Wait for rank and expert count') + ', ' + report.src(DE, '// Write host workspace') + ', ' + report.src(DE, '// Iterate all tokens') + ', ' + report.src(DE, '// Barrier to ensure data arrival')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
gm = lambda c, k: med(c['D'][k])
a = ref['args']
body = f'''
<div class="callout"><b>How to read this report.</b> E9 measured one thing in five configurations ("runs"): the time of a small <code>buffer.dispatch(...)</code> call, from the moment the host calls it until it returns, cut into parts with timestamps taken on the host and inside the GPU kernel. The report has <b>six tests</b>. Test 1 checks the clock conversion that the host-side numbers depend on. Tests 2 and 3 study the reference run. Tests 4, 5 and 6 each compare the reference run with one changed run. Each test has its own section: question, source code, steps, what one number means, results, reasoning, conclusion and limits. Section 9 is the only place where results from different tests are combined.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · clock mapping</td><td>How precisely can a host timestamp be placed on a GPU's clock?</td><td>To within ±{med(all_maperr):.1f} µs (median bound). Stamps of different GPUs: to within ±{med(all_rtt) / 2:.1f} µs.</td></tr>
<tr><td>2 · reference breakdown</td><td>Where do the {gm(ref, "total"):.0f} µs of a 128-token call go, and what does the call wait for?</td><td>{gm(ref, "launch"):.0f} µs until the kernel starts, {gm(ref, "open"):.0f} µs in the opening barrier, {gm(ref, "count"):.0f} µs exchanging counts, then {gm(ref, "after_H"):.0f} µs until the return. Token sending runs in parallel and ends before the return.</td></tr>
<tr><td>3 · kernel time vs Kineto</td><td>Why is the kernel {gm(ref, "span"):.0f} µs in this run but {kin_mean:.0f} µs in the Kineto profiler?</td><td>Three of four GPUs wait at the opening barrier for one GPU whose host call came late. The latest GPU's kernel takes {med(P["last_span"]):.1f} µs.</td></tr>
<tr><td>4 · CPU sync off</td><td>What changes when the host does not wait for the counts?</td><td>The call returns {abs(gm(nc, "total") - gm(ref, "total")):.0f} µs earlier ({gm(nc, "total"):.0f} µs); the GPU parts do not change.</td></tr>
<tr><td>5 · SM count</td><td>Does using 4, 16 or 32 SMs change the call time?</td><td>It changes the kernel (4 SMs: {np.mean(C["base_sms4"]["kin"]):.0f} µs in Kineto) but hardly the return (±3 µs), which comes a fixed {gm(ref, "after_H"):.0f} µs after the mailbox write, not after the kernel end.</td></tr>
<tr><td>6 · padded counters</td><td>Does giving each slot counter its own cache line help at 128 tokens?</td><td>No measurable change.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>Dispatch.</b> In a mixture-of-experts model, each token is processed by a few "experts" (here 8 of 256). The experts are spread over the GPUs (here 64 per GPU). <i>Dispatch</i> sends every token to the GPUs that hold its experts. DeepEP's <code>buffer.dispatch(...)</code> does this with one GPU kernel per GPU. All four GPUs call it at the same time.</p>
<p><b>Decode.</b> When a model generates text one token at a time, each GPU has only a few tokens per step. This experiment uses 128 tokens per GPU. With so few tokens, the bytes to move are small (128 tokens × 14 KB), so fixed costs such as launching, waiting and synchronizing can be larger than the data movement.</p>
<p><b>Host and GPU.</b> The <i>host</i> is the CPU process that calls <code>dispatch</code>. It starts ("launches") GPU kernels. A launch only puts the kernel in a queue; the kernel starts a little later on the GPU.</p>
<p><b>Barrier.</b> A point in the kernel where each GPU waits until all four GPUs have arrived. The dispatch kernel has two: an <i>opening barrier</i> at the start and a <i>closing barrier</i> at the end (after all tokens are sent).</p>
<p><b>Notify warps and dispatch warps.</b> A <i>warp</i> is a group of 32 GPU threads. Inside the kernel the warps have two jobs. <i>Notify warps</i> count how many tokens this GPU sends to each GPU and each expert, and exchange these counts with the other GPUs (the "count exchange"). <i>Dispatch warps</i> send the tokens. Both start right after the opening barrier and run at the same time (Figure 1).</p>
<p><b>CPU sync and the mailbox.</b> The host must allocate the output tensor before the next step can use it, and its size depends on how many tokens arrive. With the option <code>do_cpu_sync=True</code> (the default), the kernel writes the received counts into a small array in pinned host memory (memory on the CPU side that the GPU can write directly). This report calls this array the <b>mailbox</b>. The host thread reads the mailbox in a loop until the counts appear. Then it allocates the outputs, launches a second small kernel (the "copy epilogue", which copies the received tokens into the outputs), and returns. With <code>do_cpu_sync=False</code>, the host does not wait. It allocates outputs for the largest possible number of tokens.</p>
<p><b>Timestamp ("stamp").</b> A clock reading taken at one point in the code. Host stamps (<code>h_…</code>) read the host clock (<code>time.perf_counter_ns</code>). GPU stamps (<code>g_…</code>) read the GPU's own nanosecond timer (<code>%globaltimer</code>). The two clocks count from different starting points, so a host stamp must be converted ("mapped") before it can be compared with a GPU stamp. Test 1 measures how precise this is.</p>
<p><b>Kineto.</b> The PyTorch profiler. It reports how long each GPU kernel ran. DeepEP's own tests measure kernel time this way.</p>
<p><b>The question of E9.</b> A profiler reports one number: the kernel's duration. The caller of <code>dispatch</code> waits from <code>h_call</code> to <code>h_ret</code> in Figure 1. E9 asks what fills that time at decode size, which parts are on the host and which on the GPU, and which part the return actually waits for. A tool that observes DeepEP in decode must measure the parts that matter, so it must know which ones they are.</p>
{report.figure(mech_svg, 'Figure 1. What happens during one dispatch call with CPU sync on. Top: the host thread. Middle: SM 0, whose notify warps do the count exchange and write the mailbox. Bottom: the dispatch warps on all SMs, which send the tokens. The arrow is the only link from the GPU to the host before the call returns.')}

<h2>2. Setup shared by all tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> 4 × H100, host GPUs 4–7, connected by NVLink through NVSwitch. Rank 0–3 of the job run on GPU 4–7; this report uses the host names (GPU 4 … GPU 7). Each process is pinned to CPU cores 52–103.</li>
<li><b>Workload.</b> {a["num_tokens"]} tokens per GPU, hidden size {a["hidden"]} (BF16, 14,336 bytes per token), top-{a["topk"]} of {a["num_experts"]} experts, balanced random routing from DeepEP's own generator. Each token goes to {min(ref["args"]["topk"], 4)} or fewer GPUs; on average to 3.5–3.7 of the 4 GPUs (counted from the routing). Buffer size {a["num_max_tokens"]} tokens per GPU, expert alignment 128.</li>
<li><b>Kernel.</b> DeepEP's dispatch kernel with timestamp probes added by <code>common/apply_trace_patch.py</code>. Each probe reads <code>%globaltimer</code> and writes it to a trace buffer in GPU memory. The probes are switched on by a magic word in the trace header, so the same compiled kernel runs with probes on (traced repeats) and off (Kineto step).</li>
<li><b>Runs.</b> Five runs, one per configuration, all on {ref["time"][:10]} between {ref["time"][11:16]} and {max(C[n]["time"] for n in CASES)[11:16]}. Results: <code>results/&lt;run&gt;.pt</code>. This page is generated from them by <code>e9_analyze.py</code>.</li>
</ul>
<h3>2.1 Procedure of one run</h3>
<ol>
<li><b>Build.</b> Apply the trace patch (the padded-counter run uses a different build, Test 6). DeepEP compiles the kernel when it is first used.</li>
<li><b>Start four processes</b>, one per GPU. Each creates a DeepEP buffer, draws its 128 random tokens and their expert choices, and allocates the trace buffer.</li>
<li><b>Warm up and measure the kernel with Kineto.</b> 3 warm-up dispatches. Then the Kineto step, as in DeepEP's tests: 50 profiler warm-up iterations and 50 recorded ones. Before each iteration the L2 cache is flushed, a 10 ms sleep kernel runs, and the four GPUs do an all-reduce. All these calls use CPU sync on. The result per GPU is the mean duration of the dispatch kernel over the 50 recorded iterations. This is done once with probes off ("Kineto kernel time" in the tables) and once with probes on.</li>
<li><b>Record 100 traced repeats</b> (Figure 2). Each repeat calls <code>dispatch</code> once on every GPU and records 3 host stamps, 2 mapping samples, 2 GPU-to-GPU calibrations and the kernel's GPU stamps.</li>
<li><b>Save and analyse.</b> All ranks' data go to one <code>.pt</code> file. The analysis drops repeat 1 and keeps 99 × 4 = {NS} samples per run.</li>
</ol>
{report.figure(proc_svg, 'Figure 2. One traced repeat. Steps 3, 6, 7 and 8 produce the host stamps and mapping samples; step 6 also produces the GPU stamps; steps 1 and 9 produce the GPU-to-GPU clock offsets.')}
<h3>2.2 The stamps</h3>
<table><thead><tr><th>stamp</th><th>clock</th><th>the moment it records</th></tr></thead><tbody>
<tr><td><code>h_call</code></td><td>host</td><td>just before <code>buffer.dispatch(...)</code> is called</td></tr>
<tr><td><code>h_ret</code></td><td>host</td><td>just after <code>buffer.dispatch(...)</code> returns</td></tr>
<tr><td><code>h_sync</code></td><td>host</td><td>just after the following <code>torch.cuda.synchronize()</code> returns (all GPU work of the call, including the copy epilogue, is finished)</td></tr>
<tr><td><code>g_entry</code></td><td>GPU</td><td>thread 0 of SM 0 starts the dispatch kernel</td></tr>
<tr><td><code>g_open</code></td><td>GPU</td><td>the last SM of this GPU leaves the opening barrier (maximum over SMs)</td></tr>
<tr><td><code>g_D</code></td><td>GPU</td><td>SM 0 has added up the token counts of all SMs of this GPU</td></tr>
<tr><td><code>g_E</code></td><td>GPU</td><td>SM 0 has issued the writes of its counts to all 4 GPUs</td></tr>
<tr><td><code>g_F</code></td><td>GPU</td><td>SM 0 has received the counts from all 4 GPUs</td></tr>
<tr><td><code>g_H</code></td><td>GPU</td><td>thread 0 of SM 0, right after its warp issued the mailbox writes. Exists only with CPU sync on.</td></tr>
<tr><td><code>g_lastwarp</code></td><td>GPU</td><td>the last dispatch warp has finished sending its tokens (its final <code>wait_group</code> returned; maximum over warps)</td></tr>
<tr><td><code>g_close</code></td><td>GPU</td><td>the last SM leaves the closing barrier</td></tr>
<tr><td><code>g_end</code></td><td>GPU</td><td>the last SM reaches the end of the kernel</td></tr>
</tbody></table>
<p>All durations below are differences of two stamps of the same GPU in the same repeat. A GPU stamp minus a GPU stamp needs no conversion. A host stamp minus a host stamp needs none either. Only a host stamp minus a GPU stamp needs the mapping of Test 1. The four processes share one host clock (<code>perf_counter_ns</code> is the system-wide monotonic clock), so host stamps of different GPUs can be compared directly.</p>

<h2>3. Test 1 · How precisely can a host timestamp be placed on the GPU clock?</h2>
{SRC['t1']}
<h3>Steps</h3>
{report.figure(map_svg, 'Figure 3. One mapping sample. The GPU timer is read by a one-thread kernel between two host clock readings.')}
<ol>
<li>Read the host clock (h0). Launch a one-thread kernel that reads <code>%globaltimer</code> (g) and writes it to pinned host memory. Wait for it and read the result. Read the host clock again (h1).</li>
<li>Do this 50 times and keep the sample with the smallest h1 − h0.</li>
<li>Take one such sample before the barrier (map0) and one after the synchronize (map1) in every repeat (Figure 2, steps 3 and 8).</li>
<li>Map a host stamp h onto the GPU clock with the straight line through the two samples: <b>g0 + (h − h0) × (g1 − g0) / (h1 − h0)</b>.</li>
<li>Separately, for comparing stamps of different GPUs: measure the offset between every pair of GPU clocks with a 400-round ping-pong through GPU memory, before and after each repeat, and use the mean of the two.</li>
</ol>
<h3>What one number means</h3>
<p>"±5.1 µs" means: the GPU timer was read somewhere inside a host interval of 10.2 µs, so the offset, and with it a mapped host stamp, can be off by at most 5.1 µs. Each repeat has two samples (map0, map1); the table uses the larger of the two half brackets. "48 ns" in the last column means: the offset between two GPU clocks measured after a repeat differed from the one measured before it by 48 ns.</p>
<h3>Results</h3>
{report.table(['run', 'half bracket p50 (µs)', 'half bracket p99 (µs)', 'map0 → map1 (ms)', '|slope − 1| p50 / p99 (ppm)', 'GPU–GPU round trip p50 (µs)', 'GPU–GPU offset change p50 / p99 / max (ns)'], t1_rows, num_cols=(1, 2, 3, 4, 5, 6))}
<h3>Reasoning</h3>
<ol>
<li>The half bracket is {med(all_maperr):.1f} µs in the median and at most {max(all_maperr):.1f} µs in all {len(all_maperr):,} samples. This is the error bound for two kinds of segment: "launch path" (<code>h_call</code> → <code>g_entry</code>) and every segment that ends at <code>h_ret</code> but starts at a GPU stamp.</li>
<li>The slope of the line differs from 1 by tens to hundreds of ppm. Over a 1–3 ms interval this moves a mapped value by less than 1 µs, well inside the ±5 µs bound. It is not a real clock-rate difference: two samples, each uncertain by ±5 µs and about 1 ms apart, can give a slope error up to about 10,000 ppm.</li>
<li>The same bracket argument applies to the GPU-to-GPU offsets: the ping-pong round trip is {med(all_rtt):.2f} µs (median), so an offset is wrong by at most about {med(all_rtt) / 2:.1f} µs if the two directions take different times. The offsets are stable: they change by tens of ns during a repeat (p99 ≤ {max(pc(C[n]['P']['cal_diff'], 99) for n in CASES):.0f} ns, largest {max(all_cal):.0f} ns over all kept repeats). The cross-GPU numbers in this report (entry skews of 10–50 µs, Test 3) are much larger than {med(all_rtt) / 2:.1f} µs. (In the dropped repeat 1 of the CPU-sync-off run, the offset changed by {C['nocpusync_sms16']['first']['cal_diff_max'] / 1e3:.1f} µs, because the two calibrations were 2.5 s apart; see Test 4.)</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> A segment between a host stamp and a GPU stamp is known to within about ±5 µs. A segment between two GPU stamps of the same GPU, or between two host stamps, has no mapping error. GPU stamps of different GPUs can be compared to within about ±{med(all_rtt) / 2:.1f} µs.</div>
<div class="warnbox"><b>Limits.</b> The ±5 µs is a worst-case bound, not a measured error. The true error is probably smaller, but the experiment has no independent reference to check it. The bound assumes that the host and GPU clocks run at the same rate between map0 and map1 (1–3 ms). A faster mapping (for example a GPU write to host memory that the host polls, without a kernel launch in the bracket) would tighten the bound; this was not tried.</div>

<h2>4. Test 2 · Where do the {gm(ref, "total"):.0f} µs of the reference call go, and what does the call wait for?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>Run the reference configuration: {ref["args"]["num_sms"]} SMs, CPU sync on, the normal build. Follow the procedure of section 2.1 (100 repeats, repeat 1 dropped).</li>
<li>For each of the {NS} samples (one GPU in one repeat), compute the segments of Table 2 from the stamps.</li>
<li>For each segment, report the median (p50), p90 and p99 over the samples.</li>
<li>To see which stamps the return follows: for each stamp X, compute <code>h_ret − X</code> in every sample and its spread over the samples (Table 2b).</li>
</ol>
<h3>What one number means</h3>
<p>Each segment is the later stamp minus the earlier stamp, on the clock in the "clock" column. For example, "{gm(ref, "after_H"):.1f} µs" for "after mailbox" means: on one GPU in one repeat, from the moment SM 0 had written the counts into the mailbox (<code>g_H</code>) until <code>dispatch</code> returned on the host (<code>h_ret</code>, mapped onto that GPU's clock), {gm(ref, "after_H"):.1f} µs passed. It is the median of {NS} samples and can be off by ±5 µs because of the mapping. "Spread" in Table 2b is p95 − p5 of <code>h_ret − X</code>: a small spread means the return comes at a nearly fixed time after X.</p>
<h3>Results</h3>
<p><b>Table 2. Segments of the reference call.</b> Two chains of stamps lead from <code>h_call</code> to <code>h_ret</code>. The first five rows go through the notify warps of SM 0 (<code>g_F</code>, <code>g_H</code>). The rows marked "in parallel" go from <code>g_open</code> through the dispatch warps and the closing barrier (<code>g_lastwarp</code>, <code>g_close</code>, <code>g_end</code>). In every sample, each chain adds up exactly to <code>h_ret − h_call</code>. The medians do not add up exactly, because a sum of medians is not the median of the sums.</p>
{report.table(['segment', 'from', 'to', 'clock', 'p50 (µs)', 'p90 (µs)', 'p99 (µs)', 'mapping error (µs)'], t2_rows, num_cols=(4, 5, 6, 7))}
{report.figure(fig_t2_timeline, 'Figure 4. The reference call on a time axis. Each bar starts and ends at the median time of a stamp after h_call (all 396 samples pooled). Top: the host thread inside dispatch(). Middle: SM 0 (the thin grey bar is the rest of its work, then its wait in the closing barrier). Bottom: the dispatch warps on all SMs (green: sending tokens; orange: closing barrier). The dashed arrow goes from the mailbox write to the return.')}
<p><b>Table 2b. Time from each stamp to the return.</b></p>
{report.table(['stamp X', 'h_ret − X, p50 (µs)', 'p5 (µs)', 'p95 (µs)', 'spread p95 − p5 (µs)', 'std (µs)'], t2b_rows, num_cols=(1, 2, 3, 4, 5))}
{report.figure(fig_t2_scatter, 'Figure 5. Each point is one sample (one GPU, one repeat). y: time from the call to the return. (a) x: time from the call to the kernel start. (b) x: time from the call to the mailbox write. The lines have slope 1 and pass through the median difference.')}
<h3>Reasoning</h3>
<ol>
<li><b>The return follows the GPU after the opening barrier, not the kernel start.</b> Measured from <code>h_call</code>, the return varies with a spread of {spread["h_call (host clock)"]:.0f} µs; measured from <code>g_entry</code>, {spread["g_entry: kernel start"]:.0f} µs; measured from any stamp from <code>g_open</code> on, only {spread["g_H: mailbox written"]:.0f}–{max(spread[k] for k in spread if k.startswith("g_") and not k.startswith("g_entry")):.0f} µs. So most of the variation of the call comes from the time a GPU spends before it leaves the opening barrier. A sample that leaves the barrier late also returns late (Figure 5(b), rank correlation {rho_ref:.2f}).</li>
<li><b>This run cannot tell which chain the return waits for.</b> From <code>g_open</code> to <code>g_end</code> the stamps move together: the stretch <code>g_open → g_end</code> is {gm(ref, "open_to_end"):.1f} µs with a standard deviation of only {np.std(R["open_to_end"]):.1f} µs. So <code>h_ret − g_H</code> and <code>h_ret − g_end</code> have the same spread ({spread["g_H: mailbox written"]:.1f} and {spread["g_end: kernel end"]:.1f} µs). Both "the return waits for the mailbox" and "the return waits for the kernel end" fit this run. Test 5 changes the length of the kernel after the mailbox and decides between them.</li>
<li><b>The code says the host waits for the mailbox.</b> With CPU sync on, the C++ part of <code>dispatch</code> reads the mailbox in a loop and continues as soon as all counts are there (source box). Nothing in this code path waits for the kernel to end. The kernel did end before the return in {100 * end_before_ret:.0f} % of samples, by at least {pc(R["end_to_ret"], 5):.0f} µs in 95 % of them.</li>
<li><b>The slope is not exactly 1.</b> In Figure 5(b) the points rise faster than the line (fitted slope {slope_ref:.2f}): samples whose mailbox write came late also had a longer time after it. This is not explained.</li>
<li><b>Following the code, the call is a chain of five parts:</b> launch path {gm(ref, "launch"):.1f} µs + opening barrier {gm(ref, "open"):.1f} µs + count exchange {gm(ref, "count"):.1f} µs + mailbox write {gm(ref, "mailbox"):.1f} µs + after mailbox {gm(ref, "after_H"):.1f} µs. The sum of these medians is {chain_sum:.1f} µs; the median of the whole call is {gm(ref, "total"):.1f} µs. Sending the tokens ({gm(ref, "data"):.1f} µs from <code>g_open</code>) runs in parallel with the count exchange and ends before the return.</li>
<li><b>What the two host parts contain is not measured.</b> The launch path (at least {pc(R["launch"], 1):.0f} µs in 99 % of samples) contains the Python and C++ work before the launch and the time the GPU needs to start the kernel. "After mailbox" contains the travel of the mailbox write to host memory, the loop noticing it, the output allocations, the launch of the copy epilogue and the Python code that builds the result. No stamp separates these.</li>
<li><b>The count exchange itself is short:</b> {gm(ref, "c_D"):.1f} µs to add up the SMs' counts, {gm(ref, "c_E"):.2f} µs to send them, {gm(ref, "c_F"):.1f} µs to receive the other GPUs' counts. The {gm(ref, "open"):.1f} µs of the opening barrier are studied in Test 3.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> A 128-token dispatch call with CPU sync on takes {gm(ref, "total"):.0f} µs from call to return (p99 {pc(R["total"], 99):.0f} µs). The kernel starts {gm(ref, "launch"):.0f} µs (±5) after the call. It then spends {gm(ref, "open"):.0f} µs in the opening barrier and {gm(ref, "count") + gm(ref, "mailbox"):.0f} µs exchanging counts and writing the mailbox. The call returns {gm(ref, "after_H"):.0f} µs (±5) after the mailbox write. The return follows the GPU's progress after the opening barrier, not the kernel start. Sending the tokens takes {gm(ref, "data"):.0f} µs, runs in parallel with the count exchange, and is finished before the return, as is the whole kernel. Whether the return waits for the mailbox (as the code says) or for the kernel end cannot be decided from this run alone.</div>
<div class="warnbox"><b>Limits.</b> (1) The two host segments are not broken down; a follow-up needs host stamps inside <code>dispatch</code> (before the launch, when the mailbox is first seen, after the allocations, after the epilogue launch). (2) <code>g_H</code> is taken when SM 0 has <i>issued</i> the mailbox writes, not when the host can see them; the travel time over PCIe is inside "host after mailbox". (3) Nothing else runs on the host or the GPUs. In a real decode step, other kernels may be queued in front of the dispatch, and the host may be busy with other work. (4) The time after the return, until the GPU work is finished (<code>h_ret</code> → <code>h_sync</code>, {gm(ref, "ret_to_sync"):.1f} µs), includes the copy epilogue kernel; it is not broken down either.</div>

<h2>5. Test 3 · Why is the kernel {gm(ref, "span"):.0f} µs here but {kin_mean:.0f} µs in Kineto?</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>Kineto kernel time: from the Kineto step of the reference run (section 2.1, step 3), with probes off and with probes on, one value per GPU.</li>
<li>Traced kernel span of each sample: <b>g_end − g_entry</b> on that GPU's clock.</li>
<li>For each repeat, put the four <code>g_entry</code> stamps on GPU 4's clock with the GPU-to-GPU offsets (Test 1). The GPU with the largest value is the <b>last-starting GPU</b> of that repeat. <b>Entry skew</b> = largest − smallest.</li>
<li>For each sample, <b>gap</b> = (entry of the last-starting GPU) − (own entry). The last-starting GPU has gap = 0.</li>
<li><b>Host call skew</b> per repeat = largest − smallest <code>h_call</code> of the four processes (one shared host clock, no mapping).</li>
</ol>
<h3>What one number means</h3>
<p>"{med(P["last_span"]):.1f} µs" (span of the last-starting GPU) means: on the GPU that started the kernel last in a repeat, {med(P["last_span"]):.1f} µs passed from its <code>g_entry</code> to its <code>g_end</code> (median of {NKEPT} repeats). "{med(P["entry_skew"]):.1f} µs" entry skew means: in a median repeat, the last GPU started the kernel {med(P["entry_skew"]):.1f} µs after the first one.</p>
<h3>Results</h3>
{report.table(['GPU', 'Kineto, probes off (µs)', 'Kineto, probes on (µs)', 'traced span p50 (µs)', 'opening barrier p50 (µs)', 'h_call later than the earliest, p50 (µs)', 'repeats where this GPU started last'], t3_rows, num_cols=(1, 2, 3, 4, 5, 6))}
<ul>
<li>Span of the last-starting GPU: median {med(P["last_span"]):.1f} µs, p99 {pc(P["last_span"], 99):.1f} µs. Its opening barrier: {A_last:.1f} µs. The opening barrier of the other GPUs: {A_other:.1f} µs.</li>
<li>Entry skew: median {med(P["entry_skew"]):.1f} µs, p99 {pc(P["entry_skew"], 99):.1f} µs. Host call skew: median {med(P["call_skew"]):.1f} µs, p99 {pc(P["call_skew"], 99):.1f} µs. Correlation over repeats: {pear_skew:.2f}.</li>
</ul>
{report.figure(fig_t3, 'Figure 6. (a) Each point is one sample. x: how long before the last-starting GPU this GPU started the kernel. y: its opening-barrier time. (b) Each point is one repeat. x: the spread of the four host calls. y: the spread of the four kernel starts.')}
<h3>Reasoning</h3>
<ol>
<li><b>The opening barrier is a wait for the last GPU.</b> In Figure 6(a) the points lie on the line y = x + {A_minus_gap:.1f}. A GPU that started 15 µs before the last one spends about 15 µs + {A_minus_gap:.1f} µs in the barrier. So about {A_minus_gap:.0f} µs is the barrier's own cost, and the rest is waiting.</li>
<li><b>The late start comes from the host.</b> {G(late_gpu)}'s process called <code>dispatch</code> {med(R["call_late"][ref["S"]["rank"] == late_gpu]):.0f} µs after the earliest process in the median repeat, and {G(late_gpu)} started last in {last_counts[late_gpu]} of {NKEPT} repeats. Entry skew follows host call skew (Figure 6(b), correlation {pear_skew:.2f}). All four processes pass the same <code>dist.barrier()</code> and then zero the statistics ints just before the call (Figure 2, steps 4–5); why one of them consistently reaches the call later is not known.</li>
<li><b>So the traced span is inflated by waiting.</b> Three of four GPUs spend ~{A_other:.0f} µs in the opening barrier, which raises the median span over all GPUs to {gm(ref, "span"):.1f} µs. The last-starting GPU, which hardly waits, has a span of {med(P["last_span"]):.1f} µs.</li>
<li><b>Kineto removes most of this waiting.</b> Before each Kineto iteration, a 10 ms sleep kernel runs and the GPUs do an all-reduce. The dispatch kernel is queued behind them on every GPU, so it starts as soon as the all-reduce ends, at nearly the same time on all four GPUs. The host's lateness is hidden behind the 10 ms sleep.</li>
<li><b>A gap of {kin_mean - med(P["last_span"]):.1f} µs remains</b> between Kineto ({kin_mean:.1f} µs, mean of 4 GPUs) and the span of the last-starting GPU ({med(P["last_span"]):.1f} µs). The probes are not the cause: with probes on, Kineto gives {kin_on_mean:.1f} µs, only {kin_on_mean - kin_mean:.1f} µs more. Possible causes, none tested: Kineto flushes the L2 cache before each iteration, the all-reduce does not end at exactly the same time on all GPUs, and Kineto times the kernel from its launch on the GPU, not from SM 0's first instruction.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> In the traced run, one GPU's host call is about {med(R["call_late"][ref["S"]["rank"] == late_gpu]):.0f} µs late. The other three GPUs wait for it in the opening barrier, so their kernels take about {A_other - A_last:.0f} µs longer. The kernel duration therefore depends on how well the four host calls are lined up. The GPU that starts last runs the kernel in {med(P["last_span"]):.1f} µs. Kineto lines the GPUs up on purpose and reports {kin_mean:.1f} µs. Neither number is the time the caller waits (Test 2).</div>
<div class="warnbox"><b>Limits.</b> The {kin_mean - med(P["last_span"]):.1f} µs between Kineto and the last-starting GPU's span is unexplained. The cause of the late host call (which process, and why it leaves <code>dist.barrier()</code> later) is not measured; it may be specific to this harness. Kineto reports only a mean per GPU, so its spread cannot be compared with the traced spans.</div>

<h2>6. Test 4 · What changes when the host does not wait for the counts?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>Two runs, identical except for one argument of the traced call: the reference run (<code>do_cpu_sync=True</code>) and a run with <code>do_cpu_sync=False</code>.</li>
<li>In the CPU-sync-off run, the warm-up and the Kineto step still use <code>do_cpu_sync=True</code> (the run driver fixes it there). So its Kineto number is for the CPU-sync-on kernel. CPU sync is a compile-time parameter of the kernel, so repeat 1 is the first call of a new kernel variant.</li>
<li>Without CPU sync the kernel does not write the mailbox, so the stamp <code>g_H</code> does not exist (the probe is inside the CPU-sync-only code). For this run, segments that would start at <code>g_H</code> start at <code>g_F</code>, which comes {gm(ref, "mailbox"):.1f} µs earlier in the reference run.</li>
<li>Compute the same segments as in Test 2 and compare. The 95 % interval for the difference of the medians comes from resampling whole repeats 2,000 times.</li>
</ol>
<h3>What one number means</h3>
<p>As in Test 2. "{100 * end_after_ret_nc:.0f} % of samples where the kernel ends after h_ret" means: in that share of the {NS} samples, <code>g_end</code> came after the mapped <code>h_ret</code>.</p>
<h3>Results</h3>
{report.table(['quantity', 'CPU sync on (reference)', 'CPU sync off'], t4_rows, num_cols=(1, 2))}
{report.figure(fig_t4, 'Figure 7. Median time of each stamp after h_call, as in Figure 4. (a) CPU sync on. (b) CPU sync off: there is no mailbox, and the host does not wait for the GPU.')}
<p><b>Repeats left out.</b> Repeat 1 of the CPU-sync-off run took {med(ex["call_to_ret_us"]) / 1e6:.2f} s from call to return on all four GPUs, and {med(ex["call_to_entry_us"]) / 1e6:.2f} s of it passed before the kernel started. Repeat 2 is kept; its call took {med(nc_rep1):.0f} µs (median of 4 GPUs), and {med(nc_rep1_er):.0f} µs of that came after the kernel ended. Without repeat 2, the p99 of the call is {pc(nc_wo1, 99):.0f} µs instead of {pc(N["total"], 99):.0f} µs.</p>
<h3>Reasoning</h3>
<ol>
<li><b>The call is {abs(gm(nc, "total") - gm(ref, "total")):.1f} µs shorter</b> (95 % interval of the difference: {ci_nc[0]:+.1f} to {ci_nc[1]:+.1f} µs).</li>
<li><b>The GPU part does not change.</b> Launch path, opening barrier, count exchange and token sending agree within 1.5 µs between the two runs (table).</li>
<li><b>Without CPU sync, the return is only loosely related to the GPU.</b> The rank correlation between the call time and the time of <code>g_F</code> drops from {rho_ref:.2f} to {rho_nc:.2f}, the spread of <code>h_ret − g_F</code> grows from {pc(R["after_F"], 95) - pc(R["after_F"], 5):.0f} to {pc(N["after_F"], 95) - pc(N["after_F"], 5):.0f} µs, and the kernel now ends after the return in {100 * end_after_ret_nc:.0f} % of samples. The code agrees: without CPU sync the host does not read anything written by the kernel. The call returns when the host has done its own work.</li>
<li><b>So {gm(nc, "total"):.0f} µs is host work.</b> With CPU sync off, the host never waits for the GPU, yet the call still takes {gm(nc, "total"):.0f} µs. The kernel starts {gm(nc, "launch"):.0f} µs (±5) after the call. With CPU sync on, the extra {gm(ref, "total") - gm(nc, "total"):.0f} µs is the time the host spends waiting for the mailbox.</li>
<li><b>Work on the GPU finishes earlier too.</b> <code>h_call → h_sync</code> is {gm(nc, "to_sync"):.0f} µs instead of {gm(ref, "to_sync"):.0f} µs, because the copy epilogue is launched earlier.</li>
<li><b>Repeat 1 (2.5 s).</b> The stall is before the kernel starts, on all four GPUs in the same repeat, and it happened in the first call that needs the CPU-sync-off kernel variant. This fits a just-in-time compilation of that variant. It was not confirmed (no compile log was kept). Repeat 2 (the slow return path) is not explained.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> Turning CPU sync off shortens the 128-token call from {gm(ref, "total"):.0f} µs to {gm(nc, "total"):.0f} µs. The GPU part does not change. What disappears is the host's wait for the mailbox. The remaining {gm(nc, "total"):.0f} µs is host work inside <code>dispatch</code>, and the kernel may still be running when the call returns.</div>
<div class="warnbox"><b>Limits.</b> (1) Without CPU sync, DeepEP allocates the output for the largest possible number of tokens: by the formula in the code, {worst_rows:,} rows × 14,336 bytes ≈ {worst_rows * 14336 / 1e9:.1f} GB per call in this configuration. The run does not measure what this costs. The caching allocator reuses the block after the first call. (2) The cause of the repeat-1 stall is inferred, not shown. (3) The cause of the slow return in repeat 2 is unknown.</div>

<h2>7. Test 5 · Does the number of SMs change the call time?</h2>
{SRC['t5']}
<h3>Steps</h3>
<ol>
<li>Three runs with CPU sync on that differ only in the number of SMs the kernel uses: 4, 16 (the reference run) and 32.</li>
<li>Each SM runs 15 dispatch warps. Warp w of SM s handles tokens s + 15·S·k for k = 0, 1, … (S = number of SMs). The table counts how many warps ran and how many tokens each handled (from the trace of one repeat).</li>
<li>Compute the segments of Test 2 for each run, plus the span of the last-starting GPU (Test 3's definition). 95 % intervals for the change of the call time as in Test 4.</li>
<li>Use the 4-SM run to decide what the return waits for. With 4 SMs the part of the kernel after the mailbox write gets longer. Figure 8 shows what each rule predicts for <code>h_ret − g_H</code> and <code>h_ret − g_end</code>.</li>
</ol>
{report.figure(predict_svg, 'Figure 8. Two rules for when dispatch() returns, and what each predicts when the kernel after the mailbox write gets longer.')}
<h3>What one number means</h3>
<p>As in Test 2. "{tpw_str(C["base_sms4"])}" means: 60 dispatch warps ran; 52 of them handled 2 tokens, 8 handled 3.</p>
<h3>Results</h3>
{report.table(['quantity', '4 SMs', '16 SMs (reference)', '32 SMs'], t5_rows, num_cols=(1, 2, 3))}
{report.figure(fig_t5, 'Figure 9. (a) GPU-side times against the number of SMs: Kineto kernel time, span of the last-starting GPU, and the time to send all tokens. (b) Times the caller sees: from the call to the mailbox write, to the return, and to the end of all GPU work.')}
<h3>Reasoning</h3>
<ol>
<li><b>Sending tokens.</b> With 16 or 32 SMs there are at least 128 warps, so every token gets its own warp and the time to send them all is the time for one token: {gm(C["base_sms16"], "data"):.1f} and {gm(C["base_sms32"], "data"):.1f} µs. With 4 SMs there are 60 warps, each sends 2–3 tokens in a row, and the time grows to {gm(C["base_sms4"], "data"):.1f} µs. The kernel grows with it: {np.mean(C["base_sms4"]["kin"]):.1f} µs in Kineto against {np.mean(ref["kin"]):.1f} µs.</li>
<li><b>Count exchange.</b> With 4 SMs, each SM counts more tokens, and adding them up on SM 0 takes longer ({gm(C["base_sms4"], "c_D"):.1f} µs against {gm(ref, "c_D"):.1f} µs). With 32 SMs, the wait for the other GPUs' counts is longer ({gm(C["base_sms32"], "c_F"):.1f} µs against {gm(ref, "c_F"):.1f} µs). The trace does not show why. The opening barrier does not grow with more SMs ({gm(C["base_sms32"], "open"):.1f} µs at 32 SMs).</li>
<li><b>The return waits for the mailbox, not for the kernel end.</b> From 16 to 4 SMs, the time from the mailbox write to the kernel end grows by about {(gm(C["base_sms4"], "after_H") - gm(C["base_sms4"], "end_to_ret")) - (gm(ref, "after_H") - gm(ref, "end_to_ret")):.0f} µs. <code>h_ret − g_H</code> stays the same ({gm(C["base_sms4"], "after_H"):.1f} / {gm(ref, "after_H"):.1f} / {gm(C["base_sms32"], "after_H"):.1f} µs for 4 / 16 / 32 SMs), while <code>h_ret − g_end</code> shrinks from {gm(ref, "end_to_ret"):.1f} to {gm(C["base_sms4"], "end_to_ret"):.1f} µs. This is Prediction 2 of Figure 8. It agrees with the code (the host polls the mailbox).</li>
<li><b>So the call time does not change.</b> The mailbox is written at about the same time in all three runs ({gm(C["base_sms4"], "call_to_H"):.0f} / {gm(ref, "call_to_H"):.0f} / {gm(C["base_sms32"], "call_to_H"):.0f} µs after the call). The change of the median call time against 16 SMs: 4 SMs {gm(C["base_sms4"], "total") - gm(ref, "total"):+.1f} µs (95 % interval {ci_4[0]:+.1f} to {ci_4[1]:+.1f}), which is no change; 32 SMs {gm(C["base_sms32"], "total") - gm(ref, "total"):+.1f} µs ({ci_32[0]:+.1f} to {ci_32[1]:+.1f}), a small but real increase. It fits the longer count exchange at 32 SMs ({gm(C["base_sms32"], "count") - gm(ref, "count"):+.1f} µs), which comes before the mailbox write; the token sending does not change between 16 and 32 SMs. The end of all GPU work (<code>h_sync</code>) moves by at most {max(abs(gm(C[n], "to_sync") - gm(ref, "to_sync")) for n in ("base_sms4", "base_sms32")):.0f} µs.</li>
<li><b>Why the longer kernel is hidden.</b> With 4 SMs the kernel ends {gm(C["base_sms4"], "call_to_end") - gm(ref, "call_to_end"):.0f} µs later after the call than with 16 SMs, but still {gm(C["base_sms4"], "end_to_ret"):.0f} µs before the return, because about {gm(ref, "after_H"):.0f} µs of host work follow the mailbox write.</li>
</ol>
<div class="finding"><b>Conclusion of Test 5.</b> Going from 16 to 4 SMs makes the kernel about {np.mean(C["base_sms4"]["kin"]) - np.mean(ref["kin"]):.0f} µs longer (Kineto), because each warp must send 2–3 tokens. Going to 32 SMs does not make it shorter, because 16 SMs already give every token its own warp. The return does not follow the kernel: it comes a fixed {gm(ref, "after_H"):.0f} µs after the mailbox write, and the mailbox write does not depend on the token sending. So the call takes {gm(C["base_sms4"], "total"):.0f} / {gm(ref, "total"):.0f} / {gm(C["base_sms32"], "total"):.0f} µs with 4 / 16 / 32 SMs. The 3 µs increase at 32 SMs comes from the longer count exchange, which is before the mailbox write.</div>
<div class="warnbox"><b>Limits.</b> (1) This holds while the host work after the mailbox (about {gm(ref, "after_H"):.0f} µs) is longer than the remaining kernel. With CPU sync off, CUDA graphs, or a host that runs ahead of the GPU, the kernel duration would be on the critical path and the SM count would matter. (2) Sending one token takes about {gm(ref, "data"):.0f} µs here; why one token takes this long was not studied in E9. (3) The longer wait for other GPUs' counts at 32 SMs is unexplained. (4) Only three SM counts, one run each.</div>

<h2>8. Test 6 · Does giving each slot counter its own cache line help at 128 tokens?</h2>
{SRC['t6']}
<h3>Steps</h3>
<ol>
<li>Background: before sending a token to a GPU, a dispatch warp takes a free slot in that GPU's receive buffer with an atomic add on a counter (one counter per destination GPU). Normally the 4 counters are next to each other in one 128-byte cache line. The padded build puts each counter in its own 128-byte line.</li>
<li>Two runs, identical except for the build: the reference run and the padded run (16 SMs, CPU sync on).</li>
<li>Per lane that took a slot: atomic latency = stamp after the atomic − stamp before it, in ns. Pool all lanes of all kept samples.</li>
<li>Compare the atomic latency, the kernel times and the call time. 95 % interval for the call-time difference as in Test 4.</li>
</ol>
<h3>What one number means</h3>
<p>"{pc(ref["atomic"], 50):.0f} ns" means: from just before the warp's atomic add on the slot counter until the slot index came back, {pc(ref["atomic"], 50):.0f} ns passed (median over all lanes). The GPU timer moves in steps of 32 ns, so values are multiples of 32.</p>
<h3>Results</h3>
{report.table(['quantity', 'reference (shared line)', 'padded (one line per counter)'], t6_rows, num_cols=(1, 2))}
<h3>Reasoning</h3>
<ol>
<li>The atomic takes {pc(ref["atomic"], 50):.0f} ns in the median in both builds; the p99 is {pc(ref["atomic"], 99):.0f} and {pc(pdd["atomic"], 99):.0f} ns. With 128 tokens each warp sends one token, so it makes at most one atomic per destination GPU. At this load, sharing one cache line does not make the atomics slower.</li>
<li>The median call time differs by {gm(pdd, "total") - gm(ref, "total"):+.1f} µs, with a 95 % interval of {ci_pd[0]:+.1f} to {ci_pd[1]:+.1f} µs. The interval contains 0, so the difference is not distinguishable from noise.</li>
<li>Kineto gives {np.mean(pdd["kin"]) - np.mean(ref["kin"]):+.1f} µs for the padded build, but the span of the last-starting GPU is the same ({med(pdd["P"]["last_span"]):.1f} against {med(P["last_span"]):.1f} µs). Kineto gives only one mean per GPU, so we cannot tell whether {np.mean(pdd["kin"]) - np.mean(ref["kin"]):.1f} µs is noise.</li>
</ol>
<div class="finding"><b>Conclusion of Test 6.</b> At 128 tokens per GPU, putting each slot counter in its own cache line changes neither the atomic latency ({pc(ref["atomic"], 50):.0f} ns in both builds) nor the call time.</div>
<div class="warnbox"><b>Limits.</b> This says nothing about larger token counts, where many warps request slots at the same time. The small Kineto difference is not resolved.</div>

<h2>9. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>The caller of a 128-token dispatch with CPU sync waits {gm(ref, "total"):.0f} µs</b> (Test 2). The return comes {gm(ref, "after_H"):.0f} µs after the kernel writes the counts into the mailbox (Test 2), and this time stays the same when the kernel after the mailbox gets longer (Test 5: {gm(C["base_sms4"], "after_H"):.1f} / {gm(ref, "after_H"):.1f} / {gm(C["base_sms32"], "after_H"):.1f} µs for 4 / 16 / 32 SMs). So the return waits for the mailbox, not for the kernel end. The two host segments, before the kernel starts and after the mailbox, are {gm(ref, "launch") + gm(ref, "after_H"):.0f} µs of the {gm(ref, "total"):.0f} µs (Test 2), each known to ±5 µs (Test 1).</li>
<li><b>Three different "dispatch times" exist, and they differ a lot:</b> the kernel of the last-starting GPU, {med(P["last_span"]):.0f} µs (Test 3); the Kineto kernel time, {kin_mean:.0f} µs (Test 3); and the call, {gm(ref, "total"):.0f} µs (Test 2). The kernel time of the other GPUs depends on how late the last host call is: about {gm(ref, "span"):.0f} µs in this harness (Test 3).</li>
<li><b>Only the host wait can be removed with a flag.</b> CPU sync off saves {gm(ref, "total") - gm(nc, "total"):.0f} µs and leaves the GPU part unchanged (Test 4). Changing the SM count from 4 to 32 changes the kernel by up to {np.mean(C["base_sms4"]["kin"]) - np.mean(ref["kin"]):.0f} µs (Test 5) but not the call. Padding the slot counters changes nothing at this size (Test 6).</li>
<li><b>What a tool must record for decode.</b> The kernel duration alone misses most of the call. A tool needs the host stamps around the call, the mailbox stamp, and the start time of every GPU (Tests 2, 3). The mailbox stamp is what the return waits for (Test 5).</li>
</ol>

<h2>10. What this means for DeepEP</h2>
{SRC['deepep']}
<ul>
<li>With the default <code>do_cpu_sync=True</code>, <code>buffer.dispatch</code> blocks the calling thread until the kernel has exchanged the counts and written them into the mailbox; then it does its host work and returns. In this experiment, the GPU work that moves the tokens is finished before the call returns, so the token path is not what limits a small dispatch.</li>
<li>The largest parts of a small dispatch are on the host: before the kernel starts and after the mailbox (Test 2). DeepEP's C++ code releases the Python GIL while it waits for the mailbox, but the calling thread itself is blocked.</li>
<li>DeepEP offers ways to avoid the wait: <code>do_cpu_sync=False</code> (worst-case allocation), a cached <code>handle</code> from an earlier dispatch (no CPU sync), and <code>defer_epilogue</code> (the wait moves to a later point). E9 measured only the first. It shortened the call but left about {gm(nc, "total"):.0f} µs of host work (Test 4).</li>
<li>When <code>num_sms</code> is not given, DeepEP picks the SM count from a bandwidth model; for this configuration it would pick {ref["auto_sms"]} (recorded by the run). For a 128-token call with CPU sync on, the SM count between 4 and 32 changed the call time by at most 3 µs (Test 5), so this choice matters for the kernel duration but hardly for the caller.</li>
<li>The kernel's opening barrier makes every GPU wait for the latest one. Any delay on one host (here about {med(R["call_late"][ref["S"]["rank"] == late_gpu]):.0f} µs) shows up as barrier time on all the others (Test 3). A tool that sees a long opening barrier on one GPU should look for a late host call on another GPU.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li>The earlier report cut the call into eight segments in a row and drew them as a stacked bar. That was wrong: the token sending runs <i>in parallel</i> with the count exchange (both start after the opening barrier), and the kernel end is not on the path to the return. The return waits for the mailbox: <code>h_ret − g_H</code> is {gm(C["base_sms4"], "after_H"):.1f} / {gm(ref, "after_H"):.1f} / {gm(C["base_sms32"], "after_H"):.1f} µs for 4 / 16 / 32 SMs, while <code>h_ret − g_end</code> is {gm(C["base_sms4"], "end_to_ret"):.1f} / {gm(ref, "end_to_ret"):.1f} / {gm(C["base_sms32"], "end_to_ret"):.1f} µs (Test 5), and the kernel ends before the return in {100 * end_before_ret:.0f} % of reference samples (Test 2). The new breakdown has five segments in a row and four in parallel.</li>
<li>The earlier segment "C/D data: H done → last warp" was called "the data plane (13 µs)". It is only the part of the token sending that is still running after the mailbox write. The time to send all tokens is {gm(ref, "data"):.1f} µs from <code>g_open</code>.</li>
<li>The earlier segment "B′ F → H" was described as "prefix sums written, mailbox". The stamp <code>g_H</code> is taken right after the mailbox write and <i>before</i> the prefix sums.</li>
<li>The earlier report said "the SM count is a latency knob in decode: fewer SMs lengthen the data plane one for one; more SMs lengthen the barriers". Neither part holds. 4 SMs (a quarter of 16) make the token sending {gm(C["base_sms4"], "data") / gm(ref, "data"):.1f} times longer, not 4 times. 32 SMs do not lengthen the barriers (opening {gm(C["base_sms32"], "open"):.1f} against {gm(ref, "open"):.1f} µs, closing {gm(C["base_sms32"], "closeb"):.1f} against {gm(ref, "closeb"):.1f} µs). And the call time does not change with the SM count at all (Test 5).</li>
<li>The earlier report said "the kernel itself is 43 µs" next to "32 µs by Kineto" without explaining the difference. Test 3 now explains most of it: three GPUs wait for one late GPU at the opening barrier. The last-starting GPU's kernel is {med(P["last_span"]):.1f} µs. A {kin_mean - med(P["last_span"]):.1f} µs gap to Kineto remains unexplained.</li>
<li>The earlier report said the opening barrier had "18 µs of entry skew behind it" but not where the skew comes from. It follows the host call skew (correlation {pear_skew:.2f}): one process calls about {med(R["call_late"][ref["S"]["rank"] == late_gpu]):.0f} µs late.</li>
<li>The earlier report called the 2.5 s outlier "a host event unrelated to the kernel" and said it was "kept in the table's p99". The stall is in repeat 1 of the CPU-sync-off run, before the kernel starts, on all four GPUs; it most likely is the first-use compilation of the CPU-sync-off kernel. The old p99 of 734 µs was set by repeat 2, not by the 2.5 s repeat. Repeat 1 is now dropped in every run, and repeat 2 is reported.</li>
<li>The earlier report did not say that the CPU-sync-off run has no <code>g_H</code> stamp (the probe is in the CPU-sync-only code), nor that its Kineto number was measured with CPU sync on.</li>
<li>The earlier methods said the Kineto step uses 20 dispatches; E9 used 50 recorded iterations (plus 50 profiler warm-up iterations).</li>
<li>The earlier report said the call-to-entry segment was "as large as the biggest in-kernel segment". It is {gm(ref, "launch"):.0f} µs, more than three times the largest in-kernel segment ({gm(ref, "data"):.0f} µs, token sending).</li>
<li>Comparisons with other experiments ("as E3 predicted", "E6 showed the same number") were removed. Test 6 now argues from its own data.</li>
<li>The earlier report called the −3 µs call-time difference of the padded build "nothing" without a noise estimate. It now has a resampling interval ({ci_pd[0]:+.1f} to {ci_pd[1]:+.1f} µs), and the SM-count comparisons have one too. The 32-SM run is in fact 3 µs slower (interval {ci_32[0]:+.1f} to {ci_32[1]:+.1f} µs).</li>
<li>The earlier report said "the segment p99s show which segment carries the tail" without saying which. Table 2 now gives p90 and p99 of every segment: from p50 to p99, the opening barrier grows by {pc(R["open"], 99) - gm(ref, "open"):.0f} µs, the launch path by {pc(R["launch"], 99) - gm(ref, "launch"):.0f} µs and the time after the mailbox by {pc(R["after_H"], 99) - gm(ref, "after_H"):.0f} µs; the count exchange and the mailbox write by {max(pc(R['count'], 99) - gm(ref, 'count'), pc(R['mailbox'], 99) - gm(ref, 'mailbox')):.0f} µs or less.</li>
</ol></div>
'''
meta = (f"experiment E9 · runs {ref['time'][:16]}–{max(C[n]['time'] for n in CASES)[11:16]} · 4 × H100 on host GPUs 4–7 · 5 runs × 100 repeats · "
        f"scripts: e9_sweep.py, common/run_dispatch.py (--host-ts 1, --cpu-sync), e9_analyze.py")
html = report.page('E9 · What a small dispatch call waits for',
                   f'One 128-token buffer.dispatch call per GPU, timed from the host call to the host return and cut into parts with host and in-kernel timestamps; then the same with CPU sync off, with 4 and 32 SMs, and with padded slot counters.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
