"""Build report.html for E8 from results/*.pt.

E8 is four separate tests that share eight runs (four cases, each run once without and once with the NVML
counter read). The report presents each test on its own (question, source code, steps, what one number
means, results, reasoning, conclusion, limits) and never uses a number from one test inside another test's
section. Only the section "Putting the tests together" combines them, and it names the test of every number.
"""
import os, sys, statistics, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, traceload as TLD, trace_layout as TL
from viz import PALETTE, MUTED, INK

CASES = ['alone', 'combine', 'nccl6', 'nccl16']
CNAME = {'alone': 'dispatch alone', 'combine': '+ DeepEP combine', 'nccl6': '+ 6 NCCL all-to-all', 'nccl16': '+ 16 NCCL all-to-all'}
HOSTGPU0 = 4                                          # CUDA_VISIBLE_DEVICES=4,5,6,7: rank r runs on host GPU 4 + r
G = lambda r: f'GPU {HOSTGPU0 + r}'
TOKEN_BYTES = 14464                                   # bytes of one dispatched token (BF16 hidden + metadata, see token.cuh)
med = statistics.median


# =====================================================================================================
# Load every run: per rank and repeat, the phase durations, host stamps and NVML deltas
# =====================================================================================================
def load(name):
    run = TLD.load(os.path.join(HERE, 'results', f'{name}.pt')); NR = run['NR']; raw = run['raw']
    out = dict(name=name, time=raw['time'], args=run['args'], NR=NR, nrep=run['nrep'], rows=[], reps=[], slot=[], issue=[], lane=[])
    for i in range(run['nrep']):
        ents, calls, row_i = [], [], []
        for r in range(NR):
            rep = run['ranks'][r]['reps'][i]; ph = TLD.phase_durations(rep); rel = ph['open_release']
            tok = rep['tok']; iss = (tok[:, TL.T_ISSUE] - tok[:, TL.T_LOAD_DONE]).double().numpy()
            # the first token of each dispatch warp = the token with the earliest load stamp for that (SM, warp) id
            ids = tok[:, TL.T_ID].numpy(); ld = tok[:, TL.T_LOAD_DONE].numpy(); first = {}
            for j, (w, l) in enumerate(zip(ids, ld)):
                if w not in first or l < ld[first[w]]: first[w] = j
            fi = np.array(list(first.values()))
            tp = TLD.token_parts(rep)
            out['slot'] += tp['slot_wait'].tolist(); out['issue'] += tp['issue'].tolist()
            out['lane'] += TLD.lane_latencies(rep, run['args']['topk'])[0].tolist()
            h = rep['host']
            row = dict(r=r, i=i, data=ph['data_us'], span=ph['span_us'], tail=ph['tail_us'], notify=ph['B_us'], open_wait=ph['A_wait_us'],
                       first_issue=float(np.median(iss[fi])) / 1e3, first_stalled=int((iss[fi] > 60000).sum()), nwarps=len(fi),
                       entry0=TLD.to_rank0_clock(run, i, r, ph['entry']), release0=TLD.to_rank0_clock(run, i, r, rel),
                       done0=TLD.to_rank0_clock(run, i, r, ph['last_warp_done']), end0=TLD.to_rank0_clock(run, i, r, ph['end']),
                       call=h['call'], ret=h['ret'], sync=h['sync'], ov=(rep['overlap']['overlapped_ms'][i] if rep['overlap']['overlapped_ms'] else None))
            out['rows'].append(row); row_i.append(row)
        e = [x['entry0'] for x in row_i]; c = [x['call'] for x in row_i]
        out['reps'].append(dict(entry_spread=(max(e) - min(e)) / 1e3, call_spread=(max(c) - min(c)) / 1e3,
                                entry_order=tuple(int(k) for k in np.argsort(e)), rows=row_i))
    out['ov_alone'] = [g['overlap']['alone_ms'] for g in raw['ranks']]
    # NVML: rank 0 holds the two readings (before the barrier, after the final synchronize) of all four GPUs
    out['nvml'] = []
    for s in (raw['ranks'][0]['nvml'] or []):
        (t0, a), (t1, b) = s[0], s[-1]
        per = {gpu: ((np.array(b[gpu][0]) - np.array(a[gpu][0])) * 1024 / 1e6, (np.array(b[gpu][1]) - np.array(a[gpu][1])) * 1024 / 1e6) for gpu in a}
        out['nvml'].append(dict(window_ms=(t1 - t0) / 1e6, per=per, start=t0))
    out['dst_counts'] = {g['rank']: [int(v) for v in g['dst_counts']] for g in raw['ranks']}
    return out


R = {}
for c in CASES:
    R[c + '_nonvml'] = load(c + '_nonvml')     # timing runs: no NVML read
    R[c] = load(c)                             # counter runs: NVML read before the barrier and after the sync
R_first = load('old/alone_first')              # first copy of the 'alone' counter run (kept for the reproducibility check)
T = lambda c: R[c + '_nonvml']                 # timing run of case c
N = lambda c: R[c]                             # counter run of case c


def col(run, key): return [x[key] for x in run['rows']]
def p(xs, q): return viz.pct(xs, q)
def rng(xs, f='{:.0f}'): return f'{f.format(min(xs))}–{f.format(max(xs))}'
def us(ns_list, q): return p(ns_list, q) / 1e3


NR = T('alone')['NR']; NREP = T('alone')['nrep']; NW = T('alone')['rows'][0]['nwarps']
NTOK = T('alone')['args']['num_tokens']; SMS = T('alone')['args']['num_sms']
dc = T('alone')['dst_counts']
remote_tokens = {r: sum(dc[r][d] for d in range(NR) if d != r) for r in range(NR)}
recv_remote = {r: sum(dc[s][r] for s in range(NR) if s != r) for r in range(NR)}

# =====================================================================================================
# Test 1: dispatch beside a queue of NCCL all-to-all calls (timing runs)
# =====================================================================================================
t1_cases = ['alone', 'nccl6', 'nccl16']
t1 = {c: dict(data=col(T(c), 'data'), span=col(T(c), 'span'), notify=col(T(c), 'notify'), first=col(T(c), 'first_issue'),
              slot=T(c)['slot'], issue=T(c)['issue'], lane=T(c)['lane']) for c in t1_cases}
t1_rows = [[CNAME[c], f'{med(t1[c]["data"]):.0f} ({rng(t1[c]["data"])})', f'{med(t1[c]["span"]):.0f}', f'{med(t1[c]["notify"]):.0f}',
            f'{us(t1[c]["slot"], 50):.1f} / {us(t1[c]["slot"], 99):.1f}', f'{us(t1[c]["issue"], 50):.1f} / {us(t1[c]["issue"], 99):.1f}',
            f'{med(t1[c]["first"]):.0f}'] for c in t1_cases]
d_alone, d6, d16 = (med(t1[c]['data']) for c in t1_cases)
# NCCL timing: one synchronous call alone (mean of 5) vs the event pair around the queue launch in each repeat
nccl_rows = []; nccl_fig = {}
for c, cnt in (('nccl6', 6), ('nccl16', 16)):
    one = med(T(c)['ov_alone']) * 1e3; ev = [x['ov'] * 1e3 for x in T(c)['rows']]
    nccl_fig[c] = (cnt, one, ev)
    nccl_rows.append([str(cnt), f'{one:.0f}', f'{cnt * one:,.0f}', f'{med(ev):.0f} ({rng(ev)})', f'{med(ev) / cnt:.0f}'])
lane_vs_slot = (us(t1['alone']['lane'], 50), us(t1['alone']['slot'], 50), us(t1['alone']['lane'], 99), us(t1['alone']['slot'], 99))

# Figure: data phase per rank-repeat
f, ax = viz.fig(8.6, 3.0)
for k, c in enumerate(t1_cases):
    ys = t1[c]['data']; xs = k + (np.random.RandomState(k).rand(len(ys)) - 0.5) * 0.25
    ax.scatter(xs, ys, s=16, color=PALETTE[k], alpha=0.8, zorder=3)
    ax.plot([k - 0.25, k + 0.25], [med(ys)] * 2, color=INK, lw=1.5, zorder=4)
    ax.annotate(f'median {med(ys):.0f} µs', (k, max(ys)), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
ax.set_xticks(range(len(t1_cases))); ax.set_xticklabels([CNAME[c] for c in t1_cases]); ax.set_xlim(-0.5, len(t1_cases) - 0.5)
ax.set_ylim(0, 1450); ax.set_ylabel('data phase (µs)'); ax.set_title('Data phase per GPU and repeat (20 dots per case)')
fig_t1a = viz.to_svg(f)

# Figure: store wait and issue time percentiles
f, axs = viz.fig(9.4, 3.3, ncols=2)
Q = [50, 90, 99]
for ax, key, title in [(axs[0], 'slot', '(a) store wait per token'), (axs[1], 'issue', '(b) issue time per token')]:
    x = np.arange(len(Q)); w = 0.26
    for k, c in enumerate(t1_cases):
        ys = [us(t1[c][key], q) for q in Q]
        ax.bar(x + (k - 1) * w, ys, w, color=PALETTE[k], label=CNAME[c])
        for xi, y in zip(x, ys): ax.annotate(f'{y:.0f}', (xi + (k - 1) * w, y), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f'p{q}' for q in Q]); ax.set_ylabel('µs'); ax.set_title(title)
axs[0].legend(fontsize=8, loc='upper left')
fig_t1b = viz.to_svg(f)

# Figure: NCCL event pair vs the smallest possible queue time
f, ax = viz.fig(8.6, 2.8)
labels, mins, evs = [], [], []
for c in ('nccl6', 'nccl16'):
    cnt, one, ev = nccl_fig[c]; labels.append(f'{cnt} calls'); mins.append(cnt * one); evs.append(ev)
y = np.arange(2)
ax.barh(y + 0.18, mins, 0.34, color=PALETTE[0])
for yi, m in zip(y, mins): ax.annotate(f'{m:,.0f} µs: smallest possible time of the queue (calls × one call alone)', (m, yi + 0.18), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8.5)
for yi, ev in zip(y, evs):
    ax.scatter(ev, [yi - 0.18] * len(ev), s=14, color=PALETTE[1], zorder=3)
    ax.annotate(f'event pair in the repeats: {min(ev):.0f}–{max(ev):.0f} µs', (max(ev), yi - 0.18), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5)
ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 6200); ax.set_xlabel('µs'); ax.invert_yaxis()
ax.set_title('NCCL queue: what the event pair measured vs the smallest possible queue time')
fig_t1c = viz.to_svg(f)

# =====================================================================================================
# Test 2: dispatch with a DeepEP combine on a second buffer (timing runs)
# =====================================================================================================
t2_cases = ['alone', 'combine']
t2 = {c: dict(ret=[(x['ret'] - x['call']) / 1e3 for x in T(c)['rows']], sync=[(x['sync'] - x['call']) / 1e3 for x in T(c)['rows']],
              data=col(T(c), 'data'), span=col(T(c), 'span')) for c in t2_cases}
comb_alone = med(T('combine')['ov_alone']) * 1e3; comb_ev = [x['ov'] * 1e3 for x in T('combine')['rows']]
comb_ev_later = [x['ov'] * 1e3 for x in T('combine')['rows'] if x['i'] > 0]
t2_rows = [[CNAME[c], f'{med(t2[c]["ret"]):.0f} ({rng(t2[c]["ret"])})', f'{med(t2[c]["sync"]):.0f} ({rng(t2[c]["sync"])})',
            f'{med(t2[c]["data"]):.0f}', f'{med(t2[c]["span"]):.0f}'] for c in t2_cases]
extra_ret = med(t2['combine']['ret']) - med(t2['alone']['ret']); extra_sync = med(t2['combine']['sync']) - med(t2['alone']['sync'])

f, axs = viz.fig(9.4, 3.2, ncols=2, sharey=True)
for ax, key, title in [(axs[0], 'ret', '(a) host time inside dispatch()'), (axs[1], 'sync', '(b) host time until all GPU work is done')]:
    for k, c in enumerate(t2_cases):
        ys = t2[c][key]; xs = k + (np.random.RandomState(10 + k).rand(len(ys)) - 0.5) * 0.25
        ax.scatter(xs, ys, s=16, color=PALETTE[k], alpha=0.8, zorder=3)
        ax.plot([k - 0.25, k + 0.25], [med(ys)] * 2, color=INK, lw=1.5, zorder=4)
        ax.annotate(f'{med(ys):.0f}', (k + 0.28, med(ys)), va='center', fontsize=9)
    ax.set_xticks(range(2)); ax.set_xticklabels(['dispatch alone', '+ combine\n(second buffer)']); ax.set_xlim(-0.5, 1.6); ax.set_title(title)
axs[0].set_ylabel('µs after the dispatch call'); axs[0].set_ylim(0, 1800)
fig_t2 = viz.to_svg(f)

# =====================================================================================================
# Test 3: per-link NVLink byte counters (counter runs)
# =====================================================================================================
nccl_bytes_call = 64 * 2 ** 20 * (NR - 1) / NR / 1e6       # MB that one 64 MiB all-to-all sends to the other three GPUs
comb_bpt = {}; t3_rows = []; t3_dev = []; link_spread = {}
for c in CASES:
    nv = N(c)['nvml']
    tx_rep = {gpu: [x['per'][gpu][0].sum() for x in nv] for gpu in nv[0]['per']}
    gpus = sorted(tx_rep)
    meas = {g: med(tx_rep[g]) for g in gpus}
    rep_var = max(max(v) - min(v) for v in tx_rep.values())
    disp = {g: remote_tokens[g - HOSTGPU0] * TOKEN_BYTES / 1e6 for g in gpus}
    if c == 'alone': other = {g: 0.0 for g in gpus}; other_txt = '0'
    elif c == 'combine':
        other = None; other_txt = 'not predicted'
        comb_bpt = {g: (meas[g] - med([x['per'][g][0].sum() for x in N('alone')['nvml']])) * 1e6 / recv_remote[g - HOSTGPU0] for g in gpus}
    else:
        cnt = 6 if c == 'nccl6' else 16; other = {g: cnt * nccl_bytes_call for g in gpus}; other_txt = f'{cnt} × {nccl_bytes_call:.2f}'
    exp = {g: disp[g] + (other[g] if other else 0) for g in gpus}
    dev = max(abs(meas[g] - exp[g]) / exp[g] * 100 for g in gpus) if other is not None else None
    if dev is not None: t3_dev.append(dev)
    ls = max(float((x['per'][g][0].max() - x['per'][g][0].min()) / x['per'][g][0].mean() * 100) for x in nv for g in gpus)
    link_spread[c] = ls
    t3_rows.append([CNAME[c], ' / '.join(f'{meas[g]:.1f}' for g in gpus), ' / '.join(f'{disp[g]:.1f}' for g in gpus), other_txt,
                    (f'{dev:.3f}' if dev is not None else '—'), f'{rep_var:.2f}', f'{ls:.2f}'])
win = [x['window_ms'] for c in CASES for x in N(c)['nvml']]
first_vs_rerun = (med([x['per'][4][0].sum() for x in R_first['nvml']]), med([x['per'][4][0].sum() for x in N('alone')['nvml']]))

f, axs = viz.fig(9.6, 3.6, ncols=2, gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.35))
ax = axs[0]
g4 = HOSTGPU0
disp4 = remote_tokens[0] * TOKEN_BYTES / 1e6
meas4 = {c: med([x['per'][g4][0].sum() for x in N(c)['nvml']]) for c in CASES}
x = np.arange(len(CASES))
ax.bar(x, [disp4] * len(CASES), 0.6, color=PALETTE[0], label='dispatch (tokens × 14,464 B)')
ax.bar(x, [meas4[c] - disp4 for c in CASES], 0.6, bottom=disp4, color=PALETTE[3], label='the other kernel (measured − dispatch)')
for xi, c in zip(x, CASES): ax.annotate(f'{meas4[c]:.0f}', (xi, meas4[c]), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(['alone', '+\ncombine', '+ 6\nNCCL', '+ 16\nNCCL'], fontsize=8.5); ax.set_ylabel(f'MB sent by {G(0)} in one repeat')
ax.set_ylim(0, 1450); ax.set_title(f'(a) {G(0)}: bytes sent, all links'); ax.legend(fontsize=7.5, loc='upper left')
ax = axs[1]
for k, c in enumerate(CASES):
    per_link = np.median([x['per'][g4][0] for x in N(c)['nvml']], axis=0)
    ax.plot(np.arange(18), per_link, marker='o', ms=3, color=PALETTE[k])
    viz.end_label(ax, 17, per_link[-1], CNAME[c].replace('dispatch alone', 'alone'), PALETTE[k])
ax.set_ylim(0, 62); ax.set_xticks([0, 3, 6, 9, 12, 15]); ax.set_xlabel('NVLink link number on ' + G(0)); ax.set_ylabel('MB in one repeat')
ax.set_title(f'(b) {G(0)}: bytes sent on each of the 18 links')
fig_t3 = viz.to_svg(f)

# =====================================================================================================
# Test 4: the NVML read perturbs the dispatch (timing run vs counter run of the same case)
# =====================================================================================================
t4_rows = []; t4 = {}
for c in CASES:
    for nv, run in ((False, T(c)), (True, N(c))):
        cs = [x['call_spread'] for x in run['reps']]; es = [x['entry_spread'] for x in run['reps']]
        ordered = sum(1 for x in run['reps'] if x['entry_order'] == (0, 1, 2, 3))
        d = dict(cs=cs, es=es, data=col(run, 'data'), span=col(run, 'span'), first=col(run, 'first_issue'), notify=col(run, 'notify'),
                 stalled=col(run, 'first_stalled'), ordered=ordered, slot=run['slot'])
        t4[(c, nv)] = d
        t4_rows.append([CNAME[c], 'yes' if nv else 'no', f'{med(cs):.0f} ({rng(cs)})', f'{med(es):.0f} ({rng(es)})', f'{ordered} / {len(es)}',
                        f'{med(d["data"]):.0f}', f'{med(d["span"]):.0f}', f'{med(d["first"]):.0f}', f'{med(d["stalled"]):.0f} / {NW}', f'{med(d["notify"]):.0f}'])
read_to_call = [(x['rows'][0]['call'] - nvr['start']) / 1e6 for c in CASES for x, nvr in zip(N(c)['reps'], N(c)['nvml'])]
A0, A1 = t4[('alone', False)], t4[('alone', True)]
nv_spread_cases = [x for c in ('alone', 'nccl6', 'nccl16') for x in t4[(c, True)]['es']]
off_spread_all = [x for c in CASES for x in t4[(c, False)]['es']]
off_big = sorted(x for x in off_spread_all if x > 100)
first_rerun = (med(col(R_first, 'data')), med(A1['data']))

# Figure: one repeat of 'alone' without and with the read, on rank 0's clock
def timeline(ax, run, i, title):
    rows = [x for x in run['rows'] if x['i'] == i]; t0 = min(x['entry0'] for x in rows)
    for x in rows:
        yy = 3 - x['r']
        ax.barh(yy, (x['release0'] - x['entry0']) / 1e3, left=(x['entry0'] - t0) / 1e3, color=PALETTE[3], height=0.55)
        ax.barh(yy, (x['done0'] - x['release0']) / 1e3, left=(x['release0'] - t0) / 1e3, color=PALETTE[0], height=0.55)
        ax.barh(yy, (x['end0'] - x['done0']) / 1e3, left=(x['done0'] - t0) / 1e3, color=MUTED, height=0.55)
    ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([G(r) for r in range(4)]); ax.set_xlim(0, 1100); ax.set_title(title)
f, axs = viz.fig(9.4, 3.6, nrows=2, sharex=True)
timeline(axs[0], T('alone'), 0, '(a) timing run (no counter read), repeat 1')
timeline(axs[1], N('alone'), 0, '(b) counter run (read before the barrier), repeat 1')
axs[1].set_xlabel('µs after the earliest kernel start (all GPUs on GPU 4’s clock)')
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=PALETTE[3], label='waiting at the opening barrier'), Patch(color=PALETTE[0], label='data phase'), Patch(color=MUTED, label='closing barrier and end')],
              fontsize=8, loc='lower right', ncol=1)
fig_t4a = viz.to_svg(f)

# Figure: per-repeat launch spread and first-token issue time, without and with the read
f, axs = viz.fig(9.4, 3.4, ncols=2)
for ax, key, title, ylab in [(axs[0], 'es', '(a) spread of the 4 kernel starts', 'latest − earliest start (µs)'),
                             (axs[1], 'first', '(b) issue time of each warp’s first token', 'median over 240 warps (µs)')]:
    for k, c in enumerate(CASES):
        for j, nv in enumerate((False, True)):
            ys = t4[(c, nv)][key]; xs = k + (j - 0.5) * 0.36 + (np.random.RandomState(20 + 2 * k + j).rand(len(ys)) - 0.5) * 0.14
            ax.scatter(xs, ys, s=14, color=PALETTE[1] if nv else PALETTE[0], alpha=0.85, zorder=3, label=('with the read' if nv else 'without the read') if k == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels(['alone', '+ combine', '+ 6 NCCL', '+ 16 NCCL'], fontsize=8.5); ax.set_ylabel(ylab); ax.set_title(title); ax.set_ylim(0, None)
axs[0].legend(fontsize=8, loc='upper left'); axs[0].set_ylim(0, 470)
fig_t4b = viz.to_svg(f)

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
streams_svg = '''<svg viewBox="0 0 880 352" role="img" aria-label="Two cases on one GPU. Case combine: the combine launched from a side stream and the dispatch launched from the main stream both run on DeepEP's single communication stream, so the dispatch kernel waits until the combine kernel ends. Case NCCL: the all-to-all kernels run on NCCL's own stream, so they run at the same time as the dispatch kernel.">
<defs><marker id="sa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">(a) Case "combine": both DeepEP kernels go to DeepEP's communication stream</text>
<text x="20" y="52" class="small">main stream</text><rect x="190" y="38" width="150" height="22" rx="4" class="box-acc"/><text x="265" y="53" text-anchor="middle" class="small">buffer A .dispatch()</text>
<text x="20" y="82" class="small">side stream</text><rect x="150" y="68" width="150" height="22" rx="4" class="box-warn"/><text x="225" y="83" text-anchor="middle" class="small">buffer B .combine()</text>
<text x="20" y="118" class="small">DeepEP communication</text><text x="20" y="131" class="small">stream (one per process)</text>
<rect x="190" y="106" width="260" height="28" rx="4" class="box-warn"/><text x="320" y="124" text-anchor="middle">combine kernel</text>
<rect x="450" y="106" width="230" height="28" rx="4" class="box-acc"/><text x="565" y="124" text-anchor="middle">dispatch kernel</text>
<path d="M225 90 L225 104" class="ln-mut" marker-end="url(#sa)"/><path d="M265 60 C300 80 430 80 455 104" class="ln-mut" marker-end="url(#sa)"/>
<text x="690" y="118" class="small">the dispatch starts only</text><text x="690" y="131" class="small">when the combine has ended</text>
<text x="20" y="180" class="head">(b) Case "NCCL": the all-to-all kernels go to NCCL's own stream</text>
<text x="20" y="208" class="small">main stream</text><rect x="250" y="194" width="150" height="22" rx="4" class="box-acc"/><text x="325" y="209" text-anchor="middle" class="small">buffer A .dispatch()</text>
<text x="20" y="238" class="small">side stream</text><rect x="150" y="224" width="90" height="22" rx="4" class="box-warn"/><text x="195" y="239" text-anchor="middle" class="small">6 or 16 calls</text>
<text x="20" y="272" class="small">DeepEP communication</text><text x="20" y="285" class="small">stream</text>
<rect x="260" y="262" width="300" height="26" rx="4" class="box-acc"/><text x="410" y="279" text-anchor="middle">dispatch kernel</text>
<text x="20" y="314" class="small">NCCL stream</text>
<rect x="170" y="302" width="75" height="22" rx="4" class="box-warn"/><rect x="247" y="302" width="75" height="22" rx="4" class="box-warn"/><rect x="324" y="302" width="75" height="22" rx="4" class="box-warn"/><rect x="401" y="302" width="75" height="22" rx="4" class="box-warn"/><rect x="478" y="302" width="75" height="22" rx="4" class="box-warn"/><rect x="555" y="302" width="75" height="22" rx="4" class="box-warn"/>
<text x="207" y="317" text-anchor="middle" class="small">all-to-all</text><text x="284" y="317" text-anchor="middle" class="small">all-to-all</text><text x="361" y="317" text-anchor="middle" class="small">…</text>
<path d="M300 216 L300 260" class="ln-mut" marker-end="url(#sa)"/><path d="M180 246 L180 300" class="ln-mut" marker-end="url(#sa)"/>
<text x="650" y="282" class="small">the two run at the same time</text><text x="650" y="295" class="small">on different SMs; they share</text><text x="650" y="308" class="small">memory, NVLink ports, switch</text>
<text x="20" y="344" class="small">A CUDA stream runs its kernels one after another. Kernels on different streams may run at the same time. Time goes from left to right.</text>
</svg>'''

steps_svg = '''<svg viewBox="0 0 880 300" role="img" aria-label="One traced repeat, in order: clock calibration, zero the trace, in counter runs rank 0 reads NVLink counters, barrier of all four processes, record event, launch the other kernel on the side stream, record event, host stamp call, dispatch, host stamp ret, synchronize, host stamp sync, in counter runs rank 0 reads counters again, copy the trace, clock calibration">
<defs><marker id="st" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One traced repeat, done 5 times in every run (each of the four processes runs the same steps)</text>
<rect x="20" y="40" width="120" height="56" rx="6" class="box-type"/><text x="80" y="62" text-anchor="middle" class="small">1. clock calibration</text><text x="80" y="78" text-anchor="middle" class="small">(all GPU pairs)</text>
<rect x="155" y="40" width="110" height="56" rx="6" class="box"/><text x="210" y="62" text-anchor="middle" class="small">2. zero the trace</text><text x="210" y="78" text-anchor="middle" class="small">+ synchronize</text>
<rect x="280" y="40" width="150" height="56" rx="6" class="box-bad"/><text x="355" y="60" text-anchor="middle" class="small">3. counter runs only:</text><text x="355" y="75" text-anchor="middle" class="small">rank 0 reads 18 links ×</text><text x="355" y="89" text-anchor="middle" class="small">4 GPUs (NVML), ~70 ms</text>
<rect x="445" y="40" width="110" height="56" rx="6" class="box"/><text x="500" y="62" text-anchor="middle" class="small">4. barrier of the</text><text x="500" y="78" text-anchor="middle" class="small">4 processes</text>
<rect x="570" y="40" width="290" height="56" rx="6" class="box-warn"/><text x="715" y="60" text-anchor="middle" class="small">5. event A on the side stream; launch the other</text><text x="715" y="75" text-anchor="middle" class="small">work (nothing / combine / 6 or 16 all-to-all)</text><text x="715" y="89" text-anchor="middle" class="small">from the side stream; event B on the side stream</text>
<path d="M140 68 L153 68 M265 68 L278 68 M430 68 L443 68 M555 68 L568 68" class="ln-mut" marker-end="url(#st)"/>
<path d="M715 96 L715 118" class="ln-mut" marker-end="url(#st)"/>
<rect x="20" y="120" width="840" height="64" rx="6" class="box-acc"/>
<text x="30" y="142" class="small">6. host stamp "call" → buffer.dispatch(...) with do_cpu_sync=True: the host waits until the GPU has reported how many tokens</text>
<text x="30" y="158" class="small">this rank receives → host stamp "ret". The dispatch kernel writes its timestamps (kernel start, barrier release, each token, each warp's end)</text>
<text x="30" y="174" class="small">into the trace buffer, on the GPU's nanosecond clock.</text>
<path d="M440 184 L440 200" class="ln-mut" marker-end="url(#st)"/>
<rect x="20" y="202" width="190" height="56" rx="6" class="box"/><text x="115" y="224" text-anchor="middle" class="small">7. torch.cuda.synchronize()</text><text x="115" y="240" text-anchor="middle" class="small">(all streams) → host stamp "sync"</text>
<rect x="225" y="202" width="170" height="56" rx="6" class="box-bad"/><text x="310" y="224" text-anchor="middle" class="small">8. counter runs only:</text><text x="310" y="240" text-anchor="middle" class="small">rank 0 reads again</text>
<rect x="410" y="202" width="140" height="56" rx="6" class="box"/><text x="480" y="224" text-anchor="middle" class="small">9. copy the trace</text><text x="480" y="240" text-anchor="middle" class="small">to the host</text>
<rect x="565" y="202" width="140" height="56" rx="6" class="box-type"/><text x="635" y="224" text-anchor="middle" class="small">10. clock calibration</text><text x="635" y="240" text-anchor="middle" class="small">again</text>
<path d="M210 230 L223 230 M395 230 L408 230 M550 230 L563 230" class="ln-mut" marker-end="url(#st)"/>
<text x="20" y="284" class="small">Host stamps use the host's monotonic clock, which all four processes share. Kernel stamps from different GPUs are put on GPU 4's clock with steps 1 and 10.</text>
</svg>'''

loop_svg = '''<svg viewBox="0 0 880 196" role="img" aria-label="The per-token loop of one dispatch warp with the stamps: store wait start and end around wait_group, load done, stores issued; store wait and issue time are the differences">
<defs><marker id="lp" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One dispatch warp, one token (the loop repeats for about 17 tokens per warp)</text>
<rect x="20" y="40" width="200" height="54" rx="6" class="box-warn"/><text x="120" y="60" text-anchor="middle">wait_group 0</text><text x="120" y="78" text-anchor="middle" class="small">until earlier copies have left</text>
<rect x="240" y="40" width="190" height="54" rx="6" class="box"/><text x="335" y="60" text-anchor="middle">load the token</text><text x="335" y="78" text-anchor="middle" class="small">into shared memory, pick slots</text>
<rect x="450" y="40" width="230" height="54" rx="6" class="box-acc"/><text x="565" y="60" text-anchor="middle">issue the bulk copies</text><text x="565" y="78" text-anchor="middle" class="small">one cp.async.bulk per destination GPU</text>
<rect x="700" y="40" width="160" height="54" rx="6" class="box"/><text x="780" y="60" text-anchor="middle">next token</text><text x="780" y="78" text-anchor="middle" class="small">(back to wait_group)</text>
<path d="M220 67 L238 67 M430 67 L448 67 M680 67 L698 67" class="ln-mut" marker-end="url(#lp)"/>
<circle cx="20" cy="110" r="4" class="fill-ok"/><circle cx="220" cy="110" r="4" class="fill-ok"/><circle cx="430" cy="110" r="4" class="fill-ok"/><circle cx="680" cy="110" r="4" class="fill-ok"/>
<text x="20" y="128" class="small" text-anchor="start">s1</text><text x="220" y="128" class="small" text-anchor="middle">s2</text><text x="430" y="128" class="small" text-anchor="middle">s3</text><text x="680" y="128" class="small" text-anchor="middle">s4</text>
<path d="M22 146 L218 146" class="ln"/><text x="120" y="162" text-anchor="middle" class="small">store wait = s2 − s1</text>
<path d="M432 146 L678 146" class="ln"/><text x="555" y="162" text-anchor="middle" class="small">issue time = s4 − s3</text>
<text x="20" y="186" class="small">Green dots are the stamps the kernel writes. s3 is taken when the token has arrived in shared memory; s4 right after the last copy instruction.</text>
</svg>'''

predict_svg = '''<svg viewBox="0 0 880 236" role="img" aria-label="Two predictions for the combine case. If the kernels run at the same time, the host gets the dispatch result as early as when the dispatch runs alone. If they run one after another, the dispatch result arrives later by about the remaining combine time.">
<text x="20" y="20" class="head">Prediction 1: the two kernels run at the same time</text>
<text x="460" y="20" class="head">Prediction 2: the dispatch waits for the combine</text>
<g transform="translate(20,36)">
<text x="0" y="14" class="small">combine</text><rect x="70" y="2" width="200" height="18" rx="3" class="box-warn"/>
<text x="0" y="40" class="small">dispatch</text><rect x="100" y="28" width="150" height="18" rx="3" class="box-acc"/>
<path d="M100 60 L100 70 M100 65 L180 65 M180 60 L180 70" class="ln"/><text x="100" y="86" class="small">call → ret: as when alone</text>
<text x="0" y="112" class="small">The dispatch's own times may grow a little</text><text x="0" y="126" class="small">(shared memory and links), but it is not delayed.</text>
</g>
<g transform="translate(460,36)">
<text x="0" y="14" class="small">combine</text><rect x="70" y="2" width="200" height="18" rx="3" class="box-warn"/>
<text x="0" y="40" class="small">dispatch</text><rect x="270" y="28" width="150" height="18" rx="3" class="box-acc"/>
<path d="M100 60 L100 70 M100 65 L350 65 M350 60 L350 70" class="ln"/><text x="100" y="86" class="small">call → ret: as when alone + the rest of the combine</text>
<text x="0" y="112" class="small">The dispatch's own durations stay as when alone,</text><text x="0" y="126" class="small">because nothing runs beside it.</text>
</g>
<text x="20" y="190" class="small">"call" is the host stamp just before buffer.dispatch(...); "ret" is the host stamp when it returns. With do_cpu_sync=True it returns only after</text>
<text x="20" y="206" class="small">the dispatch kernel has told the host the number of received tokens, which happens early in the kernel. So a later kernel start means a later "ret".</text>
<text x="20" y="226" class="small">The combine was launched before the dispatch (step 5 of the procedure), so in Prediction 2 the combine goes first.</text>
</svg>'''

# =====================================================================================================
# Source-code pointers (line numbers resolved when the report is built)
# =====================================================================================================
E8D = 'experiments/observability-exploration/h100x4/E8-shared-links/'
CM = 'experiments/observability-exploration/h100x4/common/'
S = lambda f, pat, lab='': report.src(E8D + f, pat, lab)
C = lambda f, pat, lab='': report.src(CM + f, pat, lab)
DE = 'deep_ep/include/deep_ep/'
SRC = {
 'setup': report.source_box([
    ('the eight runs (four cases × with/without the counter read)', S('e8_sweep.py', "('alone', (), base + ['--nvml', 1")),
    ('sweep runner: patch, pin to cores 52–103, launch', C('sweep.py', 'def run_cases(')),
    ('trace probes inserted into the dispatch kernel', C('apply_trace_patch.py', 'def main():')),
    ('one traced repeat (Figure 2): the loop', C('run_dispatch.py', 'for r in range(args.repeats):')),
    ('clock calibration around each repeat', C('run_dispatch.py', 'c0 = cs.measure()') + ', ' + C('run_dispatch.py', 'c1 = cs.measure()')),
    ('host stamps "call", "ret", "sync"', C('run_dispatch.py', "hts['call'] = time.perf_counter_ns()") + ', ' + C('run_dispatch.py', "hts['ret'] = time.perf_counter_ns()") + ', ' + C('run_dispatch.py', "torch.cuda.synchronize(); hts['sync']")),
    ('stamps → durations; stamps on GPU 4’s clock', C('traceload.py', 'def phase_durations(rep):') + ', ' + C('traceload.py', 'def to_rank0_clock(')),
    ('load all runs (this page)', S('e8_analyze.py', 'def load(name):')),
 ]),
 't1': report.source_box([
    ('NCCL group and the 64 MiB buffers', C('run_dispatch.py', "ov_group = dist.new_group(backend='nccl')") + ', ' + C('run_dispatch.py', 'a2a_in = torch.randn(64 * 1024 * 1024 // 2')),
    ('the queue launched from the side stream (async)', C('run_dispatch.py', 'dist.all_to_all_single(a2a_out, a2a_in, group=ov_group, async_op=True)')),
    ('one call alone: 5 synchronous calls between two events, ÷ 5', C('run_dispatch.py', 'oe0.record(); [dist.all_to_all_single(')),
    ('the event pair around the launch in each repeat', C('run_dispatch.py', 'ev_a.record(bg_stream); overlap_launch(); ev_b.record(bg_stream)') + ', read at ' + C('run_dispatch.py', 'ov_ms.append(ev_a.elapsed_time(ev_b))')),
    ('store-wait stamps (s1, s2)', C('apply_trace_patch.py', 'if (tr_on) t_slot_wait_start = trace::now();') + ', ' + C('apply_trace_patch.py', 'TOKREC(token_idx)[2] = t_done;')),
    ('issue stamps (s3, s4)', C('apply_trace_patch.py', 'TOKREC(token_idx)[5] = trace::now();') + ', ' + C('apply_trace_patch.py', 'TOKREC(token_idx)[6] = t_issue;')),
    ('barrier release, last warp end (data phase)', C('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + C('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('the cases in the driver', S('e8_sweep.py', "('nccl6_nonvml'") + ', ' + S('e8_sweep.py', "('nccl16_nonvml'")),
    ('table and Figures 4–6', S('e8_analyze.py', '# Test 1: dispatch beside a queue')),
 ]),
 't2': report.source_box([
    ('second EPBuffer, its handle from one untraced dispatch, 3 warm-up combines', C('run_dispatch.py', 'ov_buf = deep_ep.EPBuffer(group') + ', ' + C('run_dispatch.py', 'ov_recv_x, _, ov_recv_w, ov_handle, _ = ov_buf.dispatch(')),
    ('combine launched from the side stream', C('run_dispatch.py', 'def overlap_launch():')),
    ('one combine alone, between two events', C('run_dispatch.py', 'oe0.record(); ov_buf.combine(')),
    ('DeepEP: one communication stream per process', report.src('csrc/comm/stream.hpp', 'static const auto comm_stream = at::cuda::getStreamFromPool(true);')),
    ('DeepEP: the comm stream waits for the calling stream; the calling stream waits for the comm stream', report.src('csrc/buffers/ep.hpp', 'comm::stream_wait(comm_stream, compute_stream);') + ', ' + report.src('csrc/buffers/ep.hpp', 'comm::stream_wait(compute_stream, comm_stream);')),
    ('host stamps', C('run_dispatch.py', "hts['call'] = time.perf_counter_ns()") + ', ' + C('run_dispatch.py', "torch.cuda.synchronize(); hts['sync']")),
    ('the case in the driver', S('e8_sweep.py', "('combine_nonvml'")),
    ('table and Figure 8', S('e8_analyze.py', '# Test 2: dispatch with a DeepEP combine')),
 ]),
 't3': report.source_box([
    ('the sampler: 18 TX and 18 RX fields per GPU, all four GPUs', C('nvml_links.py', 'def read(self):') + ', ' + C('nvml_links.py', 'NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX')),
    ('created on rank 0 only, for GPUs 4–7', C('run_dispatch.py', 'sampler = LinkSampler(vis, period_s=0.001)')),
    ('first read: before the barrier', C('run_dispatch.py', 'if sampler is not None: sampler.start()')),
    ('second read: after the synchronize', C('run_dispatch.py', 'nvml_samples.append(sampler.stop())')),
    ('expected dispatch bytes: size of one token', report.src(DE + 'layout/ep/token.cuh', 'get_num_bytes() const')),
    ('the counter runs in the driver', S('e8_sweep.py', "('alone', (), base + ['--nvml', 1") + ', ' + S('e8_sweep.py', "('nccl16', (), base + ['--nvml', 1")),
    ('deltas, expected bytes, table and Figure 9', S('e8_analyze.py', '# Test 3: per-link NVLink byte counters')),
 ]),
 't4': report.source_box([
    ('the read and its place before the barrier', C('run_dispatch.py', 'if sampler is not None: sampler.start()') + ', ' + C('nvml_links.py', 'def start(self)')),
    ('kernel start stamp (launch spread)', C('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 0] = trace::now();')),
    ('count exchange end stamp', C('apply_trace_patch.py', 'if (tr_on and thread_idx == 0) TR[trace::kSM + 6] = trace::now();')),
    ('issue stamps (first token of each warp)', C('apply_trace_patch.py', 'TOKREC(token_idx)[6] = t_issue;')),
    ('the paired runs in the driver', S('e8_sweep.py', "('alone', (), base + ['--nvml', 1") + ', ' + S('e8_sweep.py', "('alone_nonvml'")),
    ('spreads, first-token stall, table and Figures 10–11', S('e8_analyze.py', '# Test 4: the NVML read perturbs')),
 ]),
 'deepep': report.source_box([
    ('one communication stream per process, shared by every EPBuffer', report.src('csrc/comm/stream.hpp', 'static const auto comm_stream = at::cuda::getStreamFromPool(true);')),
    ('dispatch and combine both enqueue on it', report.src('csrc/buffers/ep.hpp', 'comm::stream_wait(comm_stream, compute_stream);')),
    ('dispatch: opening barrier (absorbs launch spread)', report.src(DE + 'impls/ep/dispatch.cuh', 'comm::kDispatchTag0')),
    ('dispatch: the store wait at the top of the token loop', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_wait();')),
    ('dispatch: the bulk copy to a peer GPU (issue time)', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr')),
    ('combine: opening and closing barriers', report.src(DE + 'impls/ep/combine.cuh', 'comm::kCombineTag0') + ', ' + report.src(DE + 'impls/ep/combine.cuh', 'comm::kCombineTag1')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
s50a, s99a = us(t1['alone']['slot'], 50), us(t1['alone']['slot'], 99)
s50n, s99n = us(t1['nccl6']['slot'], 50), us(t1['nccl6']['slot'], 99)
i50a, i99a = us(t1['alone']['issue'], 50), us(t1['alone']['issue'], 99)
i50n, i99n = us(t1['nccl6']['issue'], 50), us(t1['nccl6']['issue'], 99)
n6_one, n16_one = nccl_fig['nccl6'][1], nccl_fig['nccl16'][1]
n6_ev, n16_ev = nccl_fig['nccl6'][2], nccl_fig['nccl16'][2]
co0, co1 = t4[('combine', False)], t4[('combine', True)]
n60, n61 = t4[('nccl6', False)], t4[('nccl6', True)]
tx_alone4, tx_comb4 = meas4['alone'], meas4['combine']

body = f'''
<div class="callout"><b>How to read this report.</b> E8 is <b>four separate tests</b>. They share eight runs: four cases (what runs beside the dispatch), each run once without and once with a read of the NVLink counters. Each test has its own section with the same parts: the question, the source code, the steps, what one number means, the results, the reasoning, the conclusion and the limits. A test's section uses only that test's numbers. Section 7 is the only place where results from different tests are put together, and there every number is repeated with the name of its test.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · NCCL beside the dispatch</td><td>What does a queue of NCCL all-to-all calls, running at the same time, cost the dispatch, and what do the dispatch's own stamps show?</td><td>The data phase grows from {d_alone:.0f} to {d6:.0f} µs (×{d6 / d_alone:.1f}). Every part of the token loop is slower; the slowest 1 % of store waits grow ×{s99n / s99a:.1f}. The NCCL queue's own duration was <i>not</i> measured: the timer used for it measured something else.</td></tr>
<tr><td>2 · combine on a second buffer</td><td>Do a DeepEP combine (on a second buffer) and the dispatch run at the same time, and what does each cost the other?</td><td>They do not run at the same time. DeepEP uses one communication stream per process, so the dispatch waited for the combine. The dispatch's durations are unchanged; it only starts later.</td></tr>
<tr><td>3 · link counters</td><td>Do the per-link NVLink byte counters (read through NVML) count every kernel's bytes, and how are the bytes spread over the 18 links?</td><td>Yes: within {max(t3_dev):.2f} % of the bytes the kernels must send. All 18 links carry the same share (within {max(link_spread.values()):.1f} %). The counters give one total per repeat, not a time profile.</td></tr>
<tr><td>4 · cost of reading the counters</td><td>Does reading the counters change the dispatch it is meant to observe?</td><td>Yes. With the read, the four GPUs start the dispatch {med(nv_spread_cases):.0f} µs apart (median, alone and NCCL cases) instead of {med(off_spread_all):.0f} µs, and in the "alone" case the first copy of almost every warp stalls for about 100 µs, so the data phase grows by {med(A1["data"]) - med(A0["data"]):.0f} µs ({(med(A1["data"]) / med(A0["data"]) - 1) * 100:.0f} %).</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>Dispatch.</b> In a mixture-of-experts (MoE) layer every token is sent to the GPUs that hold its chosen experts. DeepEP's <i>dispatch</i> kernel does this sending. Here four GPUs (GPU 4 to GPU 7) each send 4,096 tokens. One token is 14,464 bytes: 7,168 BF16 values (14,336 bytes) plus routing data, rounded up to 128 bytes. A token goes to 3.6 GPUs on average, one of which can be the sender itself; copies to other GPUs travel over NVLink.</p>
<p><b>Combine.</b> The reverse step: every GPU sends the expert outputs back to the GPU the token came from. DeepEP's <i>combine</i> kernel does this. It moves about as many bytes as the dispatch.</p>
<p><b>Buffer (EPBuffer).</b> The DeepEP object that owns the communication memory. A process can create two of them, for example to keep one micro-batch's dispatch and another micro-batch's combine apart.</p>
<p><b>NCCL all-to-all.</b> A collective call from the NCCL library: every GPU sends one equal part of its buffer to every other GPU. Here the buffer is 64 MiB, so each GPU sends 48 MiB (50.3 MB) to the other three GPUs per call.</p>
<p><b>Stream.</b> A CUDA stream is a queue of GPU work. Kernels in one stream run one after another. Kernels in different streams may run at the same time. The tests launch the "other" work (the combine, or the NCCL calls) from a separate <i>side stream</i>. But the stream from which a library is <i>called</i> is not always the stream on which its kernels <i>run</i>. DeepEP runs all its kernels on one internal <b>communication stream</b>, and this stream is created once per process and shared by every buffer (source pointers in sections 4 and 8). NCCL runs its kernels on its own internal stream. Figure 1 shows what this means for the two cases.</p>
{report.figure(streams_svg, 'Figure 1. Where the kernels run. (a) The combine and the dispatch are called from different streams, but both kernels go to DeepEP’s single communication stream, so the dispatch kernel can start only after the combine kernel. (b) The NCCL kernels run on NCCL’s own stream, so they run beside the dispatch kernel.')}
<p><b>Shared hardware.</b> Two kernels that run at the same time on different SMs (the GPU's 132 processors) still share the GPU's memory, its 18 NVLink ports, and the NVSwitch chips that connect the four GPUs. Inside the dispatch kernel nothing tells the kernel that another kernel is using these.</p>
<p><b>NVLink counters (NVML).</b> NVML is NVIDIA's management library. For each of the 18 NVLink links of a GPU it keeps a counter of data bytes sent (TX) and received (RX). A program can read the counters. Reading twice and subtracting gives the bytes that crossed each link in between.</p>
<p><b>Dispatch phases and stamps.</b> The dispatch kernel starts with an <i>opening barrier</i>: each GPU waits until all four GPUs have started the kernel. Then comes the <i>data phase</i>: on each GPU, 240 warps (15 on each of 16 SMs) each take about 17 tokens, one after another. For each token a warp waits until the copies of its previous token have left the SM (the <b>store wait</b>; experiment E1 of this series, Test 1, measured that this wait, <code>cp.async.bulk.wait_group 0</code>, returns when the bytes have left the sending SM, not when they have arrived), loads the token into shared memory, and issues one bulk copy (<code>cp.async.bulk</code>) per destination GPU (the <b>issue time</b>). In parallel, SM 0 runs the <b>count exchange</b>: it sends to every GPU how many tokens it will receive and waits for the counts from the other GPUs. The kernel ends with a <i>closing barrier</i>. Instrumented probes write the GPU's nanosecond clock (<code>%globaltimer</code>) at these points into a trace buffer. Figure 3 in section 3 shows the stamps of the token loop.</p>
<p><b>The question of E8.</b> In a real MoE layer the dispatch often runs while other communication is in flight. Then the dispatch becomes slower, but its own stamps only show that its copies take longer, not why. E8 asks: (1) what a second communication kernel running at the same time costs the dispatch, and what the stamps show; (2) whether DeepEP's own combine on a second buffer can be that second kernel; (3) whether the NVLink counters, which see every kernel's bytes, can tell whose bytes were on the links; (4) whether reading those counters changes the measurement.</p>

<h2>2. Setup shared by all four tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> 4 × H100 (host GPUs 4–7) connected by NVLink through NVSwitch. Each GPU has 18 NVLink links. GPU <i>k</i> runs rank <i>k</i> − 4. The processes are pinned to CPU cores 52–103.</li>
<li><b>Workload.</b> DeepEP dispatch (version 2.5.0, private copy with trace probes), 16 SMs, 4,096 tokens per GPU, hidden size 7,168 (BF16), top-8 routing over 256 experts with balanced random scores (DeepEP's own generator, seed 0). Each GPU sends {min(remote_tokens.values()):,}–{max(remote_tokens.values()):,} token copies to the other three GPUs. The same tokens and routing are used in every repeat and in every run.</li>
<li><b>The four cases.</b> What runs beside each traced dispatch: <b>alone</b> (nothing); <b>combine</b> (a DeepEP combine on a second buffer, 16 SMs, replaying one fixed handle); <b>6 NCCL</b> (six asynchronous NCCL all-to-all calls of 64 MiB through a second process group); <b>16 NCCL</b> (sixteen of them).</li>
<li><b>Two runs per case.</b> In the <b>counter runs</b> rank 0 reads the NVLink counters of all four GPUs before and after each repeat (steps 3 and 8 of Figure 2). In the <b>timing runs</b> (file names ending in <code>_nonvml</code>) these two reads are left out; everything else is identical. The counter runs were made first ({N("combine")["time"][:16]}–{N("nccl16")["time"][11:16]}; the "alone" counter run was repeated at {N("alone")["time"][11:16]}, and its first copy, kept in <code>results/old/</code>, gives the same results). The timing runs were made at {T("alone")["time"][11:16]}–{T("nccl16")["time"][11:16]}, after it was found that the read changes the dispatch (Test 4). They were launched by hand with the same arguments plus <code>--nvml 0</code>; the driver now lists all eight runs.</li>
<li><b>Which test uses which runs.</b> Tests 1 and 2 use only timing runs. Test 3 uses only counter runs (only they have counter readings). Test 4 compares the timing run and the counter run of each case.</li>
<li><b>Repeats and statistics.</b> Each run does 3 untraced warm-up dispatches, then {NREP} traced repeats. Durations of a whole phase are taken per GPU and per repeat (4 × {NREP} = {NR * NREP} values per run); tables give their median and range. Per-token durations are pooled over all tokens of all GPUs and repeats ({NR * NREP * NTOK:,} tokens per run); tables give percentiles (p50 = median, p99 = the value that 99 % of tokens stay below). No Kineto timing is done in E8.</li>
<li><b>Clocks.</b> Kernel stamps are in ns on each GPU's own clock. To compare GPUs, stamps are moved onto GPU 4's clock with the offsets measured just before and just after the repeat (steps 1 and 10 of Figure 2; their mean is used). Host stamps use the host's monotonic clock, which all four processes share.</li>
<li><b>Results.</b> One <code>.pt</code> file per run in <code>results/</code>. This page is generated from them by <code>e8_analyze.py</code>.</li>
</ul>
<h3>2.1 Steps of one traced repeat</h3>
{report.figure(steps_svg, 'Figure 2. One traced repeat. All four processes run these steps; only rank 0 (GPU 4) does steps 3 and 8, and only in the counter runs. The barrier in step 4 makes the four processes leave together; step 5 is empty in the “alone” case.')}

<h2>3. Test 1 · What does a NCCL all-to-all running at the same time cost the dispatch?</h2>
{SRC['t1']}
<h3>Steps</h3>
{report.figure(loop_svg, 'Figure 3. The token loop of one dispatch warp and the four stamps that give the store wait and the issue time.')}
<ol>
<li>Use the timing runs of three cases: alone, 6 NCCL, 16 NCCL.</li>
<li>Before the repeats, each process measures <b>one NCCL call alone</b>: two CUDA events around five synchronous all-to-all calls; the time between them ÷ 5.</li>
<li>In each repeat (Figure 2), step 5 records event A on the side stream, launches 6 or 16 all-to-all calls with <code>async_op=True</code> from the side stream, and records event B on the side stream. The NCCL kernels go to NCCL's own stream (Figure 1b). Then the traced dispatch is called.</li>
<li>From each GPU's trace: the data phase, the kernel span and the count exchange (one value per GPU per repeat), and the store wait and issue time of every token.</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>Data phase</b> = (time the last of the 240 warps finished its last token) − (time the opening barrier released on this GPU). "{d_alone:.0f} µs" means: on one GPU, from the barrier release until all its tokens had been sent, {d_alone:.0f} µs passed (median of {NR * NREP} GPU-repeats).</li>
<li><b>Kernel span</b> = (last SM's end stamp) − (SM 0's start stamp). It includes the wait at the opening barrier.</li>
<li><b>Count exchange</b> = (SM 0 has received all counts) − (barrier release).</li>
<li><b>Store wait</b> = s2 − s1 and <b>issue time</b> = s4 − s3 (Figure 3), per token. The <b>first-token issue time</b> is the issue time of each warp's first token, median over the 240 warps of one GPU in one repeat.</li>
<li><b>Event pair</b> = time between event A and event B on the side stream. <b>Smallest possible queue time</b> = number of calls × time of one call alone.</li>
</ul>
<h3>Results</h3>
{report.table(['case', 'data phase µs: median (range)', 'kernel span µs', 'count exchange µs', 'store wait p50 / p99 µs', 'issue time p50 / p99 µs', 'first-token issue µs'], t1_rows, num_cols=(2, 3, 6))}
{report.figure(fig_t1a, 'Figure 4. Data phase of each GPU in each repeat. One dot = one GPU in one repeat; the black line is the median. The three groups do not overlap.')}
{report.figure(fig_t1b, 'Figure 5. Percentiles of the per-token store wait (a) and issue time (b), pooled over all tokens of all GPUs and repeats. Numbers on the bars are µs.')}
<p><b>The NCCL queue's own time.</b></p>
{report.table(['NCCL calls in the queue', 'one call alone µs', 'smallest possible queue time µs', 'event pair in the repeats µs: median (range)', 'event pair ÷ calls µs'], nccl_rows, num_cols=(0, 1, 2, 4))}
{report.figure(fig_t1c, 'Figure 6. Blue bar: the smallest time the NCCL queue can take (calls × one call alone). Orange dots: the event pair recorded in each repeat (one dot per GPU and repeat). Every dot is far below the bar.')}
<h3>Reasoning</h3>
<ol>
<li><b>The dispatch is slower.</b> The data phase is {d_alone:.0f} µs alone and {d6:.0f} µs (6 calls) or {d16:.0f} µs (16 calls) beside NCCL, ×{d6 / d_alone:.1f}. The ranges do not overlap (Figure 4), so this is not noise.</li>
<li><b>6 and 16 calls give the same slowdown.</b> The six-call queue already lasts at least {6 * n6_one:,.0f} µs, longer than the dispatch's data phase, and it was launched just before the dispatch. So, most likely, both queues cover the whole dispatch, and the extra ten calls run after the dispatch has ended. This is an inference: E8 has no stamps of the NCCL kernels.</li>
<li><b>Every part of the loop is slower, and the slow tail grows most.</b> The median store wait grows from {s50a:.1f} to {s50n:.1f} µs, the p99 from {s99a:.1f} to {s99n:.1f} µs (×{s99n / s99a:.1f}). The median issue time grows from {i50a:.1f} to {i50n:.1f} µs, the p99 from {i99a:.0f} to {i99n:.0f} µs. The count exchange grows from {med(t1["alone"]["notify"]):.0f} to {med(t1["nccl6"]["notify"]):.0f} µs. Both the store wait and the issue time measure how fast the SM's copy unit can push bytes out (the store wait waits until the earlier copies have left the SM; and experiment E1 of this series, Test 4, measured that a <code>cp.async.bulk</code> instruction itself blocks once a few copies are waiting in the SM). So the dispatch's copies leave more slowly.</li>
<li><b>What the stamps cannot say.</b> The stamps only show that copies leave more slowly. They do not say that another kernel is the reason, and they do not say which shared part (memory, NVLink ports, or the switch) is the bottleneck.</li>
<li><b>The event pair is not the NCCL time.</b> One call alone takes {n6_one:.0f} µs, so six calls need at least {6 * n6_one:,.0f} µs. The event pair gave {rng(n6_ev)} µs. A queue cannot finish faster than its calls run alone back to back, so the event pair did not measure the queue. The reason is in the code: with <code>async_op=True</code> the side stream does not wait for NCCL's stream, so event B is recorded as soon as the calls have been queued. The event pair ÷ calls is {min(med(n6_ev) / 6, med(n16_ev) / 16):.0f}–{max(med(n6_ev) / 6, med(n16_ev) / 16):.0f} µs per call, which fits the host time to queue one call. That last point is inferred, not measured.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> A queue of NCCL all-to-all calls running at the same time makes the dispatch's data phase {d6 / d_alone:.1f} times longer ({d_alone:.0f} → {d6:.0f} µs). In the dispatch's own stamps this shows up as longer store waits and issue times, mostly in the slow tail (p99 store wait {s99a:.0f} → {s99n:.0f} µs). The stamps alone do not name the cause. How much the dispatch slowed the NCCL calls was not measured.</div>
<div class="warnbox"><b>Limits of Test 1.</b>
<ul>
<li>The NCCL queue's duration with the dispatch beside it is unknown. A correct measurement needs event B to wait for the NCCL work (for example <code>work.wait()</code> before recording it) or a profiler trace of the NCCL kernels. This needs a new GPU run.</li>
<li>The test does not separate the shared resources (memory, NVLink ports, switch). NCCL kernels also run on SMs, possibly on the same SMs as the dispatch; nothing here shows whether SM-level resources matter.</li>
<li>The probes cannot split the slowdown by destination GPU: all lanes of one token get the same issue stamp and the same completion stamp. (The old "per-lane store latency" is therefore the same measurement as the next token's store wait: p50 {lane_vs_slot[0]:.2f} vs {lane_vs_slot[1]:.2f} µs, p99 {lane_vs_slot[2]:.1f} vs {lane_vs_slot[3]:.1f} µs alone.)</li>
<li>E8 has no run in which the dispatch overloads the links by itself, so it cannot test whether that looks different in the stamps from a foreign kernel.</li>
<li>Five repeats per run, one routing, four GPUs.</li>
</ul></div>

<h2>4. Test 2 · Do a DeepEP combine on a second buffer and the dispatch run at the same time?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>Use the timing runs of two cases: alone and combine.</li>
<li>Before the repeats, each process creates a second EPBuffer (buffer B), runs one untraced dispatch on it to get a handle, runs three warm-up combines, and times <b>one combine alone</b> between two CUDA events.</li>
<li>In each repeat, step 5 of Figure 2 records event A on the side stream, calls <code>buffer_B.combine(...)</code> from the side stream, and records event B. Then the traced dispatch on buffer A is called from the main stream.</li>
<li>Record the host stamps "call", "ret" and "sync" of the dispatch, and the dispatch's own phase durations.</li>
<li>Compare with the two predictions of Figure 7.</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>call → ret</b> = host time inside <code>buffer.dispatch(...)</code>. With <code>do_cpu_sync=True</code> the call returns only after the dispatch kernel has reported the received-token counts, which happens in the count exchange early in the kernel. "{med(t2["alone"]["ret"]):.0f} µs" means: {med(t2["alone"]["ret"]):.0f} µs passed on the host between calling the dispatch and getting its result (median of {NR * NREP} GPU-repeats).</li>
<li><b>call → sync</b> = host time until <code>torch.cuda.synchronize()</code> returns, that is until all work on the GPU (all streams, so also the combine) has finished.</li>
<li><b>Data phase</b> and <b>kernel span</b>: as in Test 1.</li>
</ul>
{report.figure(predict_svg, 'Figure 7. What each explanation predicts for the host times. Prediction 1: call → ret stays as in the “alone” case. Prediction 2: call → ret grows by about the part of the combine that is still running when the dispatch is called.')}
<h3>Results</h3>
{report.table(['case', 'call → ret µs: median (range)', 'call → sync µs: median (range)', 'data phase µs', 'kernel span µs'], t2_rows, num_cols=(3, 4))}
<p>The combine alone took {comb_alone:.0f} µs (median of the four GPUs). The event pair around the combine in the repeats gave {med(comb_ev):.0f} µs (median; {rng(comb_ev_later)} µs after the first repeat).</p>
{report.figure(fig_t2, 'Figure 8. Host times of the dispatch, alone and with the combine launched just before it. One dot = one GPU in one repeat; the number is the median. The four low dots in (b) are the first repeat (see the limits).')}
<h3>Reasoning</h3>
<ol>
<li>With the combine, call → ret is {extra_ret:.0f} µs longer (median {med(t2["alone"]["ret"]):.0f} → {med(t2["combine"]["ret"]):.0f} µs), and call → sync is {extra_sync:.0f} µs longer. Prediction 1 says call → ret should not change. Prediction 2 says it grows by the rest of the combine, at most the combine's {comb_alone:.0f} µs. The measurement fits Prediction 2.</li>
<li>The dispatch's own durations do not change: data phase {med(t2["alone"]["data"]):.0f} vs {med(t2["combine"]["data"]):.0f} µs, kernel span {med(t2["alone"]["span"]):.0f} vs {med(t2["combine"]["span"]):.0f} µs. If the two kernels had shared the links at the same time, the dispatch would have become slower, as the NCCL calls made it. This also fits Prediction 2.</li>
<li>The code explains it. DeepEP creates its communication stream once per process (a <code>static</code> variable) and uses it for every buffer. Calling the combine from a side stream only makes the communication stream wait for the side stream. So the combine kernel and the dispatch kernel are in one queue, in the order they were called.</li>
<li>The combine's event pair ({med(comb_ev):.0f} µs) is close to the combine alone ({comb_alone:.0f} µs). This is expected, because nothing ran beside it. (Here, unlike Test 1, event B is meaningful: DeepEP makes the calling stream wait for its communication stream when <code>async_with_compute_stream</code> is off.)</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> A combine on a second DeepEP buffer, launched from another stream, does <b>not</b> run at the same time as the dispatch. Both kernels go to DeepEP's one communication stream, so the dispatch starts only after the combine has ended: the dispatch result arrived {extra_ret:.0f} µs later, while the dispatch's own data phase stayed at {med(t2["combine"]["data"]):.0f} µs. So this case did not test two kernels sharing the links.</div>
<div class="warnbox"><b>Limits of Test 2.</b>
<ul>
<li>The order inside the queue is inferred from host times and from the code. E8 has no stamps of the combine kernel, so the start and end of the combine on the GPU are not measured.</li>
<li>Running a dispatch and a combine truly at the same time needs two processes per GPU, or a DeepEP change that gives each buffer its own communication stream. Neither was tested.</li>
<li>The first repeat is different: its combine event is longer ({comb_ev[0]:.0f} µs on GPU 4), and its call → sync is shorter (the four low dots in Figure 8b). It was not analysed.</li>
</ul></div>

<h2>5. Test 3 · Do the NVLink counters count every kernel's bytes?</h2>
{SRC['t3']}
<h3>Steps</h3>
<ol>
<li>Use the four counter runs.</li>
<li>In each repeat, rank 0 reads, for each of GPUs 4–7, the TX and RX data counters of all 18 links (in KiB): once in step 3 of Figure 2, before the barrier, and once in step 8, after <code>torch.cuda.synchronize()</code> has returned on rank 0.</li>
<li>For each GPU and link: bytes in this repeat = (second reading − first reading) × 1,024. Sum over the 18 links for the GPU total.</li>
<li>Compute the bytes each kernel must send and compare:
<ul><li>dispatch: (token copies to the other three GPUs) × 14,464 B;</li>
<li>NCCL: calls × 48 MiB (three of the four 16 MiB parts of the 64 MiB buffer go to other GPUs);</li>
<li>combine: not predicted from the code; the measured difference to the "alone" case is reported instead.</li></ul></li>
</ol>
<h3>What one number means</h3>
<p>"{tx_alone4:.1f} MB" means: between the two readings, {G(0)} sent {tx_alone4:.1f} MB of data over its 18 NVLink links in total (median of {NREP} repeats; MB = 10<sup>6</sup> bytes). <b>Link spread</b> = (largest link − smallest link) ÷ mean over the 18 links of one GPU, in percent, worst GPU and repeat. <b>Repeat-to-repeat change</b> = largest difference of a GPU total between two repeats of the same run.</p>
<h3>Results</h3>
{report.table(['case', 'measured TX MB, GPU 4 / 5 / 6 / 7', 'dispatch must send MB, GPU 4 / 5 / 6 / 7', 'other kernel must send MB per GPU', 'largest deviation %', 'repeat-to-repeat change MB', 'link spread %'], t3_rows, num_cols=(4, 5, 6))}
<p>The time between the two readings was {rng(win)} ms; most of it is the first read itself (about 70 ms). The repeated "alone" counter run gave the same total on {G(0)} ({first_vs_rerun[0]:.1f} and {first_vs_rerun[1]:.1f} MB).</p>
{report.figure(fig_t3, f'Figure 9. (a) Bytes sent by {G(0)} in one repeat: the part the dispatch must send (blue) and the rest (yellow); the number on top is the measured total. (b) The same bytes per link, one line per case: all 18 links carry the same amount.')}
<h3>Reasoning</h3>
<ol>
<li>With the dispatch alone, each GPU sent what the dispatch must send, to within {t3_dev[0]:.3f} %. The counters count the payload bytes of the bulk copies; nothing else in the window adds a measurable amount.</li>
<li>With 6 or 16 NCCL calls, the total is the dispatch's bytes plus calls × 48 MiB, again within {max(t3_dev[1:]):.3f} %. So the counters also count the bytes of a kernel that the dispatch's trace cannot see.</li>
<li>With the combine, the extra bytes are {tx_comb4 - tx_alone4:.1f} MB on {G(0)}. Divided by the tokens {G(0)} received from the other GPUs, that is {med(list(comb_bpt.values())):,.0f} B per token on every GPU: the 14,336 B of BF16 values plus 32 B. We did not check the combine's token layout for these 32 B.</li>
<li>The counts do not change between repeats (at most a few hundredths of a MB), because every repeat sends the same tokens.</li>
<li>All 18 links of a GPU carry the same share, within {max(link_spread.values()):.1f} %, in every case. So on this node the traffic of both DeepEP and NCCL is spread evenly over all links, and a single overloaded link does not occur.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> The NVML per-link counters count the bytes of every kernel that used the links, exactly: the dispatch's {tx_alone4:.1f} MB per GPU, plus 48 MiB per NCCL call, plus the combine's bytes, to within {max(t3_dev):.2f} %. The bytes are spread evenly over the 18 links.</div>
<div class="warnbox"><b>Limits of Test 3.</b>
<ul>
<li>Each reading takes tens of milliseconds, so one repeat gives one total over a window of about {med(win):.0f} ms, more than 100 times longer than the dispatch. The totals cannot say <i>when</i> inside the window the bytes moved, or whether two kernels' bytes crossed the links at the same time or one after the other.</li>
<li>Only TX totals are analysed; RX was read and matches TX in sum, but it is not shown per link.</li>
<li>The cost of the reading itself is the subject of Test 4.</li>
</ul></div>

<h2>6. Test 4 · Does reading the counters change the dispatch?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>For each of the four cases, take the timing run (no read) and the counter run (read in steps 3 and 8 of Figure 2). Everything else is the same.</li>
<li>Per repeat, compute the <b>host call spread</b> and the <b>kernel start spread</b> (definitions below), and the order in which the four GPUs started.</li>
<li>Per GPU and repeat, compute the data phase, the kernel span, the first-token issue time and the count exchange.</li>
<li>Find where in the kernel the extra time is spent: compare the store wait and issue time percentiles, and the first-token issue time.</li>
</ol>
<h3>What one number means</h3>
<ul>
<li><b>Host call spread</b> = latest − earliest host stamp "call" of the four processes in one repeat (host clock, shared by all processes).</li>
<li><b>Kernel start spread</b> = latest − earliest SM 0 start stamp of the four GPUs in one repeat, after moving all stamps to GPU 4's clock. "{med(A1["es"]):.0f} µs" means: in that repeat the last GPU started the dispatch kernel {med(A1["es"]):.0f} µs after the first.</li>
<li><b>Started in order 4, 5, 6, 7</b>: number of repeats in which GPU 4 started first, then GPU 5, then GPU 6, then GPU 7.</li>
<li><b>First-token issue time</b>: the issue time (s4 − s3 in Figure 3) of each warp's first token, median over the {NW} warps of one GPU in one repeat. <b>Warps stalled</b>: how many of the {NW} first tokens took more than 60 µs to issue (median over GPU-repeats).</li>
<li>Data phase, kernel span, count exchange: as in Test 1.</li>
</ul>
<h3>Results</h3>
{report.table(['case', 'counter read', 'host call spread µs: median (range)', 'kernel start spread µs: median (range)', 'started in order 4, 5, 6, 7', 'data phase µs', 'kernel span µs', 'first-token issue µs', 'warps stalled > 60 µs', 'count exchange µs'], t4_rows, num_cols=(5, 6, 7, 9))}
{report.figure(fig_t4a, 'Figure 10. One repeat of the “alone” case on the four GPUs, all on GPU 4’s clock. Yellow: waiting at the opening barrier. Blue: data phase. Grey: closing barrier and kernel end. (a) Without the counter read the GPUs start together. (b) With the read, GPU 4 starts first and GPU 7 last; the data phase begins on each GPU only after GPU 7 has arrived, and it is longer.')}
{report.figure(fig_t4b, 'Figure 11. Every repeat of every case, without (blue) and with (orange) the counter read. (a) Spread of the four kernel starts. (b) First-token issue time. One dot = one repeat in (a), one GPU in one repeat in (b).')}
<h3>Reasoning</h3>
<ol>
<li><b>The read spreads the launches.</b> Without the read the kernel start spread is {med(off_spread_all):.0f} µs (median over all {len(off_spread_all)} repeats of the four timing runs; {len(off_big)} repeats exceed 100 µs: {", ".join(f"{v:.0f}" for v in off_big)} µs). With the read, in the alone and NCCL cases, it is {rng(nv_spread_cases)} µs in every repeat, and GPU 4 starts first and GPU 7 last in {sum(t4[(c, True)]["ordered"] for c in ("alone", "nccl6", "nccl16"))} of 15 repeats.</li>
<li><b>The spread is made on the host.</b> The host call spread is about the same as the kernel start spread (table), so the processes call the dispatch at different times after leaving the barrier. The process that read the counters (GPU 4) is the earliest, not the latest. Why the other three processes leave the barrier or reach the call later, in rank order, is not explained by this data.</li>
<li><b>The read also makes the data phase longer, in the "alone" case.</b> Data phase {med(A0["data"]):.0f} → {med(A1["data"]):.0f} µs (+{med(A1["data"]) - med(A0["data"]):.0f} µs, +{(med(A1["data"]) / med(A0["data"]) - 1) * 100:.0f} %). Kernel span {med(A0["span"]):.0f} → {med(A1["span"]):.0f} µs (+{(med(A1["span"]) / med(A0["span"]) - 1) * 100:.0f} %); the span grows more because it also contains the wait for the late GPUs at the opening barrier. The repeated counter run gave the same data phase ({first_rerun[0]:.0f} µs).</li>
<li><b>The extra time is one stall at the start of the data phase.</b> The first-token issue time grows from {med(A0["first"]):.0f} to {med(A1["first"]):.0f} µs, and {med(A1["stalled"]):.0f} of {NW} warps per GPU take more than 60 µs to issue their first token (without the read: {med(A0["stalled"]):.0f}). The count exchange, which also writes to the other GPUs at that time, grows from {med(A0["notify"]):.0f} to {med(A1["notify"]):.0f} µs. After the first token the loop runs at normal speed: the store wait p50 / p99 is {us(A0["slot"], 50):.1f} / {us(A0["slot"], 99):.1f} µs without and {us(A1["slot"], 50):.1f} / {us(A1["slot"], 99):.1f} µs with the read. The stall is on all four GPUs; the read queried all four.</li>
<li><b>In the combine and NCCL cases the dispatch does not stall.</b> The first-token issue time and the data phase are the same with and without the read (table). In the combine case the dispatch also starts together on all GPUs (spread {rng(co1["es"])} µs), although the host calls are {rng(co1["cs"])} µs apart. This fits Figure 1(a): the dispatch kernel waits in the communication stream behind the combine, and the combine ends on all GPUs together. Two explanations fit why the stall is missing in these cases, and the data cannot separate them: (A) the stall is paid by the first kernel that uses NVLink after the read, which here is the combine or the NCCL kernel; (B) the effect fades within some hundreds of µs, and in these cases the dispatch starts later after the barrier.</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> Reading the NVLink counters through NVML on one process, just before the barrier, changed the dispatch it was meant to observe. The four GPUs started {rng(nv_spread_cases)} µs apart instead of together, in the order GPU 4 to GPU 7. When the dispatch was the first kernel after the read, the first copy of almost every warp stalled for about 100 µs, which made the data phase {(med(A1["data"]) / med(A0["data"]) - 1) * 100:.0f} % longer and the kernel span {(med(A1["span"]) / med(A0["span"]) - 1) * 100:.0f} % longer. Timing results must therefore come from runs without the read.</div>
<div class="warnbox"><b>Limits of Test 4.</b>
<ul>
<li>The mechanism is unknown: neither why the launch order follows the rank, nor why the first copies stall. A follow-up GPU run should vary the time between the read and the barrier (for example 0, 1, 5 and 20 ms), read only one GPU, and add host stamps right after the barrier.</li>
<li>Explanations (A) and (B) in step 5 are not separated; the same follow-up would separate them.</li>
<li>The read was always made on rank 0 and always for all four GPUs. Other NVML queries, or other tools (DCGM, <code>nvidia-smi</code>), were not tested.</li>
</ul></div>

<h2>7. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>Only NCCL really ran beside the dispatch.</b> A NCCL all-to-all queue on its own stream made the data phase ×{d6 / d_alone:.1f} longer (Test 1: {d_alone:.0f} → {d6:.0f} µs). A DeepEP combine on a second buffer did not run beside the dispatch at all, because both kernels share DeepEP's one communication stream (Test 2: dispatch result {extra_ret:.0f} µs later, data phase unchanged at {med(t2["combine"]["data"]):.0f} µs).</li>
<li><b>Counters see whose bytes, not when.</b> The counters counted the combine's bytes together with the dispatch's (Test 3: {tx_comb4:.1f} MB on {G(0)}, against {tx_alone4:.1f} MB alone). But the two kernels did not run at the same time (Test 2). So a window total that holds two kernels' bytes does not prove that the kernels competed for the links. To know that, one needs the counters at a time resolution comparable to the kernel (sub-millisecond), or the other kernel's start and end times.</li>
<li><b>Stamps see that, counters see who.</b> The dispatch's stamps show that its copies leave more slowly when NCCL runs (Test 1: p99 store wait {s99a:.0f} → {s99n:.0f} µs) but cannot name the cause. The counters show bytes of another kernel in the same window (Test 3: 48 MiB per NCCL call on top of the dispatch's bytes). Together they point to the cause; neither does alone.</li>
<li><b>The observer must be outside the measured window.</b> The counter read was needed for Test 3, but it moved the launches apart by {rng(nv_spread_cases)} µs and added a stall of about 100 µs (Test 4). This is why Tests 1 and 2 use separate timing runs without the read, and Test 3 uses the counter runs only for byte totals, which match the bytes the kernels must send (Test 3: within {max(t3_dev):.2f} %).</li>
<li><b>Another piece of evidence for Test 2.</b> In the combine counter run the host calls were {rng(co1["cs"])} µs apart, yet the dispatch kernels started within {max(co1["es"]):.0f} µs of each other (Test 4 table). A dispatch that waits in the queue behind the combine, which ends on all GPUs together, behaves exactly like this.</li>
</ol>

<h2>8. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li><b>Two buffers do not give two streams.</b> DeepEP keeps one communication stream per process and runs every buffer's dispatch and combine on it. So "dispatch of micro-batch 2 while combine of micro-batch 1 is in flight" cannot happen inside one process, whatever stream the calls come from. Overlap with other communication is possible only with a library that has its own stream (NCCL here) or with another process.</li>
<li><b>A foreign kernel on the links shows up as slower copies.</b> In the dispatch's token loop, the time is spent in the store wait (<code>tma_store_wait</code> at the top of the loop) and in issuing the bulk copies (<code>tma_store_1d</code>). Both grow when NCCL traffic shares the GPU. They tell an observer <i>that</i> the copies leave slowly, not <i>why</i>.</li>
<li><b>Launch spread is absorbed by the opening barrier.</b> When the four GPUs start apart, the early GPUs wait at the opening barrier. This wait is part of the kernel's time but not of the data phase. A tool should report the two separately.</li>
<li><b>For a monitoring tool.</b> Per-link byte counters are exact and cheap to interpret, but reading them through NVML takes tens of ms, gives one total per window, and disturbs the GPUs. Read them outside the timed region and use them as per-window byte totals; do not read them between the barrier and the launch of a kernel you are timing.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Wrong:</b> "A concurrent combine costs little; both DeepEP kernels keep their time to within 10 % (the two together stay under the link capacity)." The combine and the dispatch never ran at the same time: DeepEP has one communication stream per process, so the dispatch waited for the combine (Test 2). The numbers (data phase 537 vs 543 µs, combine 806 vs 871 µs) were right; their meaning was not.</li>
<li><b>Wrong:</b> "Dispatch and combine on separate buffers co-exist without deadlock; the pipelined-MoE overlap is a scenario the traced kernel can be run in directly." They did not overlap, so this was not shown.</li>
<li><b>Wrong:</b> "The all-to-all queue slows by about a third" (and the old Figure 3). The "overlapped" NCCL number is the time between two events on a stream that does not wait for NCCL; it is below the smallest possible queue time. The old table also put the time of <i>one</i> call next to the time of the whole queue. How much NCCL slowed down was not measured (Test 1 limits).</li>
<li><b>Holds, made precise:</b> "537 → 1165 µs, the dispatch doubles": data phase median {d_alone:.0f} → {d6:.0f} µs (6 calls) and {d16:.0f} µs (16 calls), ×{d6 / d_alone:.1f}, from the timing runs.</li>
<li><b>Imprecise:</b> "An NVML read cost the dispatch about 20 %." Data phase +{(med(A1["data"]) / med(A0["data"]) - 1) * 100:.0f} %, kernel span +{(med(A1["span"]) / med(A0["span"]) - 1) * 100:.0f} %, and only in the "alone" case; with the combine or NCCL first, no change in the data phase (Test 4).</li>
<li><b>Imprecise:</b> "100–400 µs of launch stagger between ranks." The spread between the first and last of the four kernel starts is {rng(nv_spread_cases)} µs in the alone and NCCL counter runs; the GPUs start in the order 4, 5, 6, 7; the spread is made on the host between the barrier and the call (Test 4).</li>
<li><b>Wrong:</b> "The first set of runs read the counters a few tens of ms before each launch." The read starts {rng(read_to_call)} ms before GPU 4's dispatch call and takes most of that time; it ends just before the barrier, so the launch follows the end of the read closely.</li>
<li><b>Not supported:</b> "The effect lasts about a millisecond after the read, so the combine case was not affected." The combine case is explained by the dispatch waiting behind the combine; two explanations for the missing stall remain open (Test 4, step 5).</li>
<li><b>Wrong:</b> "The side-stream work is enqueued right before the barrier." It is launched after the barrier, right before the dispatch call (Figure 2).</li>
<li><b>Removed:</b> the old procedure box described a Kineto timing step and an L2 flush that E8 does not run.</li>
<li><b>Not tested in E8:</b> "The signature is the same as link saturation by the dispatch's own fan-out ... uniformly across destinations." E8 has no self-saturation run, and the probes give all lanes of a token the same stamps, so no per-destination split exists. The "per-lane store latency" was shown as a separate signal; it is the same measurement as the store wait (Test 1 limits).</li>
<li><b>Made precise:</b> link balance. The old table printed "0 %" and the conclusion said "a few percent"; the link spread is below {max(link_spread.values()):.1f} % (Test 3). The counters were also checked against the bytes the kernels must send (new).</li>
<li><b>Imprecise:</b> "one NVML read of four GPUs takes milliseconds" and "161 MB", "48 MB". The read takes about 70 ms; the dispatch sends {tx_alone4:.1f} MB per GPU; one all-to-all sends 48 MiB = {nccl_bytes_call:.1f} MB.</li>
<li>Labels from other documents ("C1", "C3", "E0", "E2") are replaced by definitions. Every test now has its own steps, definitions, reasoning and source pointers.</li>
</ol></div>
'''
meta = f"experiment E8 · 8 runs, {T('alone')['time'][:10]} · 4 × H100 on host GPUs 4–7 · scripts: e8_sweep.py, common/run_dispatch.py (--overlap, --nvml), common/nvml_links.py, e8_analyze.py"
html = report.page('E8 · A second kernel beside the dispatch, and the cost of watching it',
                   'Four tests: a NCCL all-to-all running at the same time as the dispatch, a DeepEP combine on a second buffer, the NVLink byte counters, and what reading those counters does to the dispatch.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
