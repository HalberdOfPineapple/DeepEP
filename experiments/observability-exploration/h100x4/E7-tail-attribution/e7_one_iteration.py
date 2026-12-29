"""Build one-iteration.html: one dispatch of E7, looked at one warp and one loop iteration at a time.

Two separate tests on the existing trace (nothing is re-run): (A) which phase of the token loop holds the
extra time of the late warps, (B) which warp is last and whether it is special. Each test section uses only
its own numbers; section 6 is the only place where they meet.
"""
import os, sys, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, traceload as TLD, trace_layout as TL
from viz import PALETTE, MUTED

NWB = 15                          # dispatch warps per block
RUN_FILE = os.path.join(HERE, 'results', 'ratio1_smid.pt')
R, REP = 1, 0                     # the dispatch studied: GPU 5 (rank 1), first traced repeat
GPU = lambda r: f'GPU {4 + r}'
PH = [('c1', 'C1', 'wait for previous stores'), ('c2a', 'C2a', 'start load, read routing'),
      ('c2b', 'C2b', 'pick slots, wait for load'), ('c3', 'C3', 'start the stores')]
PCOL = {'c1': PALETTE[3], 'c2a': PALETTE[0], 'c2b': PALETTE[6], 'c3': PALETTE[1]}

run = TLD.load(RUN_FILE); K = run['args']['topk']; NW = NWB * run['sms']


def analyse(rank, rep_i):
    rep = run['ranks'][rank]['reps'][rep_i]; t0 = TLD.phase_durations(rep)['open_release']
    rec = rep['tok']; w = rep['warp']
    gw = ((rec[:, TL.T_ID] >> 32) * NWB + (rec[:, TL.T_ID] & 0xffffffff)).numpy()
    fin = (w[:, 1] - t0).double().numpy() / 1e3      # subtract in int64 first (float64 resolves only 256 ns at 1.8e18)
    smid = (w[:, 3] >> 32).numpy()
    T = lambda k: (rec[:, k] - t0).double().numpy()   # relative to time zero, in int64 before the float conversion
    # the four phases of one loop iteration (one token), from the per-token stamps
    phase = dict(c1=(T(TL.T_SLOTWAIT_END) - T(TL.T_SLOTWAIT_START)) / 1e3, c2a=(T(TL.T_ATOMIC_START) - T(TL.T_SLOTWAIT_END)) / 1e3,
                 c2b=(T(TL.T_LOAD_DONE) - T(TL.T_ATOMIC_START)) / 1e3, c3=(T(TL.T_ISSUE) - T(TL.T_LOAD_DONE)) / 1e3)
    start = T(TL.T_SLOTWAIT_START) / 1e3
    tot = {k: np.bincount(gw, weights=v, minlength=NW) for k, v in phase.items()}
    stores = np.bincount(gw, weights=(rec[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + K].numpy() > 0).sum(1), minlength=NW)
    ntok = np.bincount(gw, minlength=NW)
    slope = {k: float(np.polyfit(fin, tot[k], 1)[0]) for k in tot}
    resid = fin - sum(tot.values())
    bm = np.array([np.median(fin[b * NWB:(b + 1) * NWB]) for b in range(run['sms'])])
    srt = np.sort(bm); cuts = [(a + b) / 2 for a, b in zip(srt, srt[1:]) if b - a > 40]
    grp = np.searchsorted(cuts, bm)
    return dict(fin=fin, smid=smid, gw=gw, phase=phase, start=start, tot=tot, stores=stores, ntok=ntok, slope=slope, resid=resid, bm=bm, grp=grp, ng=len(cuts) + 1)


D = analyse(R, REP)
ALLD = {(r, i): analyse(r, i) for r in range(4) for i in range(3)}
fin, smid = D['fin'], D['smid']
order = np.argsort(fin)
strag, med, fast = int(order[-1]), int(order[len(order) // 2]), int(order[0])
dname = lambda g: f'block {g // NWB}, dispatch warp {g % NWB}, SM {smid[g]}'


def per_iter(g, d=D):
    m = d['gw'] == g; o = np.argsort(d['start'][m])
    return {k: d['phase'][k][m][o] for k in d['phase']}


# =====================================================================================================
# Test A: which phase of the loop iteration holds the extra time?
# =====================================================================================================
three = [(strag, 'last warp'), (med, 'median warp'), (fast, 'first warp')]
tA_rows = [[lab, dname(g), str(int(D['ntok'][g])), str(int(D['stores'][g])), f'{fin[g]:.0f}'] + [f'{D["tot"][k][g]:.0f}' for k, _, _ in PH] + [f'{D["resid"][g]:.1f}'] for g, lab in three]
slope_rows = [[f'{c} · {desc}', f'{D["slope"][k]:.2f}', f'{min(x["slope"][k] for x in ALLD.values()):.2f} – {max(x["slope"][k] for x in ALLD.values()):.2f}'] for k, c, desc in PH]
slope_sum = sum(D['slope'].values())
resid_med = float(np.median(D['resid'])); resid_max = float(D['resid'].max())
sp, fp = per_iter(strag), per_iter(fast)
# Figure 2: stacked phases per iteration for three warps
f, axs = viz.fig(9.4, 3.8, ncols=3, sharey=True)
for ax, (g, lab) in zip(axs, three):
    p = per_iter(g); n = len(p['c1']); x = np.arange(1, n + 1); bottom = np.zeros(n)
    for k, c, desc in PH:
        ax.bar(x, p[k], 0.8, bottom=bottom, color=PCOL[k], label=f'{c}: {desc}'); bottom += p[k]
    ax.set_title(f'{lab}, {fin[g]:.0f} µs\nblock {g // NWB} · warp {g % NWB} · SM {smid[g]}', fontsize=9.5, loc='center'); ax.set_xlabel('token number in the warp’s list')
axs[0].set_ylabel('µs spent on this token')
f.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02), frameon=False)
fig_A1 = viz.to_svg(f)
# Figure 3: median phase duration against the time the iteration started, per SM speed group
GN = {2: ['fast', 'slow'], 3: ['fast', 'middle', 'slow']}[D['ng']]
GCOL = {'fast': PALETTE[0], 'middle': PALETTE[2], 'slow': PALETTE[1]}
grp_sms = {GN[k]: sorted({int(smid[b * NWB]) for b in range(run['sms']) if D['grp'][b] == k}) for k in range(D['ng'])}
grp_end = {GN[k]: float(D['bm'][D['grp'] == k].max()) for k in range(D['ng'])}
tok_grp = D['grp'][D['gw'] // NWB]
BIN = 50
curves = {}
for k, c, desc in PH:
    for j, gname in enumerate(GN):
        m = tok_grp == j; st = D['start'][m]; v = D['phase'][k][m]; cs = []
        for a in range(0, 650, BIN):
            mm = (st >= a) & (st < a + BIN)
            if mm.sum() >= 10: cs.append((a + BIN / 2, float(np.median(v[mm]))))
        curves[(k, gname)] = cs
f, axs = viz.fig(9.4, 5.8, ncols=2, nrows=2, sharex=True)
f.subplots_adjust(hspace=0.32)
ymax = max(y for cs in curves.values() for _, y in cs)
for ax, (k, c, desc) in zip(axs.flat, [PH[3], PH[0], PH[1], PH[2]]):
    for gname in GN:
        xs, ys = zip(*curves[(k, gname)]); ax.plot(xs, ys, marker='o', ms=3, lw=1.6, color=GCOL[gname], label=f'{gname} SMs')
    for gname in GN[:-1]: ax.axvline(grp_end[gname], color=GCOL[gname], lw=0.9, ls='--')
    ax.set_title(f'{c} · {desc}', fontsize=10, loc='center'); ax.set_ylim(0, ymax * 1.08 if k == 'c3' else None); ax.set_xlim(0, 620)
    if k != 'c3': ax.set_ylim(0, max(y for g in GN for _, y in curves[(k, g)]) * 1.15)
for ax in axs[1]: ax.set_xlabel('time the iteration started (µs)')
for ax in axs[:, 0]: ax.set_ylabel('median µs')
axs[0, 0].legend(fontsize=8, loc='upper right')
fig_A2 = viz.to_svg(f)
c3_early = {g: float(np.median(D['phase']['c3'][(tok_grp == j) & (D['start'] < grp_end[GN[0]] - 20)])) for j, g in enumerate(GN)}
c3_late_slow = float(np.median(D['phase']['c3'][(tok_grp == D['ng'] - 1) & (D['start'] > grp_end[GN[-2]] + 10)]))
c1_early = {g: float(np.median(D['phase']['c1'][(tok_grp == j) & (D['start'] < grp_end[GN[0]] - 20) & (D['phase']['c1'] > 0)])) for j, g in enumerate(GN)}


# =====================================================================================================
# Test B: which warp is last, and is it special?
# =====================================================================================================
top = order[::-1][:8]
tB_top = [[str(i + 1), str(int(g // NWB)), str(int(g % NWB)), str(int(smid[g])), f'{fin[g]:.1f}', f'{fin[strag] - fin[g]:.1f}'] for i, g in enumerate(top)]
top_sms = sorted({int(smid[g]) for g in top})
lastw = []
for (r, i), d in sorted(ALLD.items()):
    o = np.argsort(d['fin']); g = int(o[-1]); slow_grp = d['grp'][g // NWB] == d['ng'] - 1
    lastw.append(dict(r=r, i=i, blk=g // NWB, w=g % NWB, sm=int(d['smid'][g]), fin=float(d['fin'][g]), gap=float(d['fin'][g] - d['fin'][o[-2]]),
                      gap5=float(d['fin'][g] - d['fin'][o[-5]]), slow=bool(slow_grp)))
tB_last = [[GPU(x['r']), str(x['i'] + 1), str(x['blk']), str(x['w']), str(x['sm']), 'yes' if x['slow'] else 'no', f'{x["fin"]:.0f}', f'{x["gap"]:.1f}', f'{x["gap5"]:.1f}'] for x in lastw]
n_w0 = sum(1 for x in lastw if x['w'] == 0); n_slow = sum(1 for x in lastw if x['slow'])
gap_max = max(x['gap'] for x in lastw)
dev = {k: [] for k in range(NWB)}
for d in ALLD.values():
    for b in range(run['sms']):
        x = d['fin'][b * NWB:(b + 1) * NWB]; mdn = np.median(x)
        for k in range(NWB): dev[k].append(float(x[k] - mdn))
dmed = {k: float(np.median(v)) for k, v in dev.items()}; d10 = {k: viz.pct(v, 10) for k, v in dev.items()}; d90 = {k: viz.pct(v, 90) for k, v in dev.items()}
dev_g3 = float(np.median(dev[3] + dev[7] + dev[11]))
blk_s = strag // NWB; xs_blk = fin[blk_s * NWB:(blk_s + 1) * NWB]
others = [k for k in range(NWB) if k % 4 != 3]
spread12 = float(np.ptp(xs_blk[others]))
it_mean = float(np.median(fin / D['ntok']))
# Figure 4: finish by block, this dispatch, three kinds of warps
f, axs = viz.fig(9.4, 3.6, ncols=2)
ax = axs[0]
kind = np.array([0 if g % NWB == 0 else (2 if g % NWB % 4 == 3 else 1) for g in range(NW)])
xj = np.arange(NW) // NWB + (np.arange(NW) % NWB - 7) * 0.03
for kd, lab, col, mk in [(1, 'other dispatch warps', PALETTE[0], 'o'), (2, 'dispatch warps 3, 7, 11', PALETTE[1], 'D'), (0, 'dispatch warp 0', PALETTE[5], 's')]:
    m = kind == kd; ax.scatter(xj[m], fin[m], s=12, color=col, marker=mk, linewidths=0, label=lab)
ax.annotate('last warp', (xj[strag], fin[strag]), xytext=(95, 4), textcoords='offset points', fontsize=8, va='center', arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
ax.set_xticks(range(run['sms'])); ax.set_xlabel('block'); ax.set_ylabel('warp finish (µs)'); ax.set_title(f'(a) {GPU(R)}, repeat {REP + 1}: every warp')
viz.legend_below(ax, ncol=1)
ax = axs[1]
ks = np.arange(NWB); cols = [PALETTE[5] if k == 0 else (PALETTE[1] if k % 4 == 3 else PALETTE[0]) for k in ks]
ax.bar(ks, [dmed[k] for k in ks], color=cols, width=0.65)
ax.errorbar(ks, [dmed[k] for k in ks], yerr=[[dmed[k] - d10[k] for k in ks], [d90[k] - dmed[k] for k in ks]], fmt='none', ecolor=MUTED, elinewidth=1, capsize=2)
ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(ks); ax.set_xlabel('dispatch warp number inside the block'); ax.set_ylabel('finish − block median (µs)')
ax.set_title('(b) All 12 dispatches of the run × 16 blocks')
fig_B = viz.to_svg(f)


# =====================================================================================================
# Hand-drawn figure: one loop iteration and its stamps
# =====================================================================================================
iter_svg = '''<svg viewBox="0 0 880 300" role="img" aria-label="One iteration of the token loop of a dispatch warp, split into four phases by five time stamps: C1 waits for the previous token's stores, C2a starts the token load and reads the routing, C2b picks destination slots and waits for the load, C3 starts one bulk store per destination.">
<defs><marker id="ia" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">One iteration = one token. A dispatch warp repeats it 17 or 18 times.</text>
<path d="M30 150 L860 150" class="ln" marker-end="url(#ia)"/><text x="858" y="140" text-anchor="end" class="small">time</text>
<rect x="40" y="50" width="190" height="80" rx="6" class="box-warn"/><text x="135" y="72" text-anchor="middle" class="head">C1</text><text x="135" y="92" text-anchor="middle" class="small">wait_group 0: wait until the</text><text x="135" y="106" text-anchor="middle" class="small">previous token's stores</text><text x="135" y="120" text-anchor="middle" class="small">have left the SM</text>
<rect x="240" y="50" width="190" height="80" rx="6" class="box-acc"/><text x="335" y="72" text-anchor="middle" class="head">C2a</text><text x="335" y="92" text-anchor="middle" class="small">start loading the token into</text><text x="335" y="106" text-anchor="middle" class="small">shared memory; read its 8</text><text x="335" y="120" text-anchor="middle" class="small">experts; write its header</text>
<rect x="440" y="50" width="190" height="80" rx="6" class="box-type"/><text x="535" y="72" text-anchor="middle" class="head">C2b</text><text x="535" y="92" text-anchor="middle" class="small">pick a slot in each destination</text><text x="535" y="106" text-anchor="middle" class="small">(atomicAdd); wait until the</text><text x="535" y="120" text-anchor="middle" class="small">token is in shared memory</text>
<rect x="640" y="50" width="190" height="80" rx="6" class="box-bad"/><text x="735" y="72" text-anchor="middle" class="head">C3</text><text x="735" y="92" text-anchor="middle" class="small">start one bulk store per</text><text x="735" y="106" text-anchor="middle" class="small">destination GPU (cp.async.bulk)</text><text x="735" y="120" text-anchor="middle" class="small">and commit them</text>
<circle cx="40" cy="150" r="5" class="fill-ok"/><circle cx="235" cy="150" r="5" class="fill-ok"/><circle cx="435" cy="150" r="5" class="fill-ok"/><circle cx="635" cy="150" r="5" class="fill-ok"/><circle cx="830" cy="150" r="5" class="fill-ok"/>
<text x="40" y="176" text-anchor="middle" class="mono">[1]</text><text x="235" y="176" text-anchor="middle" class="mono">[2]</text><text x="435" y="176" text-anchor="middle" class="mono">[3]</text><text x="635" y="176" text-anchor="middle" class="mono">[5]</text><text x="830" y="176" text-anchor="middle" class="mono">[6]</text>
<text x="40" y="192" text-anchor="middle" class="small">top of loop</text><text x="235" y="192" text-anchor="middle" class="small">wait returned</text><text x="435" y="192" text-anchor="middle" class="small">before atomic</text><text x="635" y="192" text-anchor="middle" class="small">token loaded</text><text x="830" y="192" text-anchor="middle" class="small">stores started</text>
<text x="20" y="226" class="small">The green dots are the stamps in the token record; [n] is the field number. Each stamp reads the GPU clock (%globaltimer, 32 ns steps).</text>
<text x="20" y="244" class="small">C1 = [2] − [1], C2a = [3] − [2], C2b = [5] − [3], C3 = [6] − [5]. The next iteration starts right after [6]; its C1 waits for the stores started in this C3.</text>
<text x="20" y="262" class="small">After the last token, the warp runs one more wait_group 0 and writes its finish stamp into its warp record.</text>
<text x="20" y="280" class="small">So a warp's finish time ≈ the sum of all its C1 + C2a + C2b + C3, plus that final wait.</text>
</svg>'''


# ---------- source-code pointers ----------
E7D = 'experiments/observability-exploration/h100x4/E7-tail-attribution/'
CM = 'experiments/observability-exploration/h100x4/common/'
S = lambda pat: report.src(E7D + 'e7_one_iteration.py', pat)
C = lambda f, pat: report.src(CM + f, pat)
DE = 'deep_ep/include/deep_ep/impls/ep/dispatch.cuh'
SRC = {
 'setup': report.source_box([
    ('the run that is read (recorded with %smid, uniform routing, seed 0)', S("RUN_FILE = os.path.join(HERE, 'results', 'ratio1_smid.pt')")),
    ('traced repeats in the run driver', C('run_dispatch.py', 'for r in range(args.repeats):')),
    ('the clock read by every probe', C('apply_trace_patch.py', 'mov.u64 %0, %globaltimer;')),
    ('warp record: loop entry and %smid; finish after the final wait', C('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 0] = trace::now();') + ', ' + C('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('time zero: opening barrier released (latest SM)', C('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();') + ', ' + C('traceload.py', 'def phase_durations(rep):')),
    ('per-warp analysis of one dispatch', S('def analyse(rank, rep_i):')),
 ]),
 'A': report.source_box([
    ('stamp [1], top of the loop iteration', C('apply_trace_patch.py', 'if (tr_on) t_slot_wait_start = trace::now();')),
    ('stamp [2], after wait_group, and the warp id of the token', C('apply_trace_patch.py', 'TOKREC(token_idx)[2] = t_done;')),
    ('stamp [3], before the slot atomic', C('apply_trace_patch.py', 'const int64_t t_atomic_start = tr_on ? trace::now() : 0;')),
    ('stamp [5], token arrived in shared memory', C('apply_trace_patch.py', 'TOKREC(token_idx)[5] = trace::now();')),
    ('stamp [6], after the bulk stores were started and committed', C('apply_trace_patch.py', 'TOKREC(token_idx)[6] = t_issue;')),
    ('phase durations, per-warp sums, slopes', S('# the four phases of one loop iteration')),
    ('tables and Figures 2–3', S('# Test A: which phase')),
 ]),
 'B': report.source_box([
    ('physical SM number read at loop entry', C('apply_trace_patch.py', 'mov.u32 %0, %smid;') + ', stored at ' + C('apply_trace_patch.py', '(static_cast<int64_t>(trace::smid()) << 32) | sm_idx')),
    ('ranking of the warps, last warp of each dispatch, within-block deviations; Figure 4', S('# Test B: which warp is last')),
 ]),
 'deepep': report.source_box([
    ('C1: wait for the previous stores', report.src(DE, '// Wait TMA store arrivals') + ', ' + report.src(DE, 'ptx::tma_store_wait();')),
    ('C2a: start the token load, read the experts, write the header', report.src(DE, 'ptx::tma_load_1d(') + ', ' + report.src(DE, '// Load top-k indices and weights') + ', ' + report.src(DE, 'ptx::tma_store_fence();')),
    ('C2b: pick slots, wait for the load', report.src(DE, 'stored_dst_slot_idx = atomicAdd(') + ', ' + report.src(DE, 'ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);')),
    ('C3: one bulk store per destination', report.src(DE, 'ptx::tma_store_1d(dst_ptr')),
    ('static token list of each warp', report.src(DE, 'const auto token_start = dispatch_warp_idx * kNumSMs + sm_idx;') + ', ' + report.src(DE, 'const auto token_stride = kNumDispatchWarps * kNumSMs;')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
gl = GN[-1]
body = f'''
<div class="callout"><b>How to read this page.</b> This page looks at <b>one dispatch</b> of experiment E7, warp by warp and token by token. It contains <b>two separate tests</b> on the trace that was already recorded; nothing was run again. Each test has its own section: question, source code, steps, what one number means, results, reasoning, conclusion and limits. Section 6 is the only place where the two tests are put together.</div>
<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>A · which phase</td><td>In which part of the loop iteration do the late warps lose their time?</td><td>Mostly in C3, starting the bulk stores ({D["slope"]["c3"] * 100:.0f} % of the extra time), then in C1, waiting for the previous stores ({D["slope"]["c1"] * 100:.0f} %). Both are about sending.</td></tr>
<tr><td>B · which warp</td><td>Which warp is last, and is it special?</td><td>Here: {dname(strag)}. But the next warps are within {fin[strag] - fin[order[-2]]:.1f} µs, and in other dispatches another block is last. What repeats: the last warp is dispatch warp 0 on one of the slowest SMs.</td></tr>
</tbody></table>

<h2>1. Background: the words this page uses</h2>
<p><b>SM, warp, block.</b> A GPU has many SMs ("streaming multiprocessors"). An SM runs groups of 32 threads called warps. The DeepEP dispatch kernel here runs 16 blocks, one per SM. Each block has 4 notify warps and 15 <b>dispatch warps</b>, numbered 0 to 14. The hardware number of the SM a block runs on is read from the register <code>%smid</code>; we call it the <b>physical SM</b>.</p>
<p><b>Token list.</b> Dispatch warp d of block b sends a fixed list of tokens: b + 16·d, then every 240th token after it. With 4,096 tokens, warp 0 of each block gets 18 tokens and every other warp 17.</p>
<p><b>Bulk store and <code>wait_group</code>.</b> For each token, the warp starts one bulk store (<code>cp.async.bulk</code>, 14,464 bytes) to each GPU that needs the token. The SM does the copy in the background. <code>wait_group 0</code> waits until the warp's started stores have left the SM.</p>
<p><b>Loop iteration and its phases.</b> The warp handles one token per iteration of its loop. Five clock stamps split each iteration into four phases, C1, C2a, C2b and C3 (Figure 1).</p>
<p><b>Warp finish.</b> The time after the warp's final <code>wait_group</code>, measured from time zero, the release of the kernel's opening barrier on this GPU.</p>
<p><b>Speed groups.</b> On this GPU the 16 blocks finish at {D['ng']} clearly separated levels. We call the blocks of each level a speed group: {", ".join(f"{g} (SMs {', '.join(map(str, grp_sms[g]))})" for g in GN)}. A group is found by sorting the 16 block medians and cutting wherever two neighbours differ by more than 40 µs.</p>
<p><b>Warp scheduler.</b> Each SM has four warp schedulers. A scheduler chooses, every clock cycle, one of its warps to run the next instruction. The trace does not record which scheduler a warp uses.</p>
{report.figure(iter_svg, 'Figure 1. One iteration of a dispatch warp’s loop and the stamps that split it into four phases.')}
<p><b>The questions.</b> On this GPU the last warp finishes much later than the first. (A) In which phase do the late warps spend their extra time? (B) Which warp is the very last one, and is there something special about it?</p>

<h2>2. Setup</h2>
{SRC['setup']}
<ul>
<li><b>Data.</b> Run <code>results/ratio1_smid.pt</code> of E7: four H100 GPUs (host GPUs 4–7), DeepEP's dispatch with trace probes, 4,096 tokens per GPU, top-8 of 256 experts, uniform routing, 16 SMs, seed 0, three traced repeats. Each warp also recorded its physical SM.</li>
<li><b>The dispatch studied.</b> {GPU(R)} (DeepEP rank {R}) in the first traced repeat. It is the GPU with the largest gap between its first and last warp in this run. Where a result is checked on more data, we use all 12 dispatches of the run (4 GPUs × 3 repeats) and say so.</li>
<li><b>How the run was recorded.</b> Four processes, one per GPU. Three untraced warm-up dispatches. Then three traced dispatches; for each one the trace buffer is zeroed, one dispatch runs with the probes on, and the trace is copied to the host. All stamps used here come from one GPU, so no clock correction between GPUs is needed.</li>
</ul>

<h2>3. Test A · In which phase do the late warps lose their time?</h2>
{SRC['A']}
<h3>Steps</h3>
<ol>
<li>For each of the 240 warps, take its 17 or 18 token records and sort them by stamp [1].</li>
<li>For each token, compute the four phase durations C1, C2a, C2b and C3 from the stamps (Figure 1).</li>
<li>For each warp, add up each phase over its tokens. Check: finish − (sum of all four phases) should be small, because the phases follow each other without gaps. It is the final wait plus the tiny gaps between iterations.</li>
<li>Look at three warps in detail: the last, the median and the first to finish.</li>
<li>Over the 240 warps, fit a straight line of each phase's sum against the warp's finish (least squares) and take its slope. Repeat for all 12 dispatches of the run.</li>
<li>For the time course, put every token into 50 µs bins by the time its iteration started, and take the median of each phase per speed group and bin.</li>
</ol>
<h3>What one number means</h3>
<p>"Slope of C3 = {D["slope"]["c3"]:.2f}" means: comparing the 240 warps, a warp that finishes 10 µs later spends on average {D["slope"]["c3"] * 10:.1f} µs more in C3. Because the four phase sums add up to almost the whole finish time, the four slopes add up to about 1 (here {slope_sum:.2f}). So each slope is the share of the extra finish time that sits in that phase.</p>
<h3>Results</h3>
<p>Phase sums of three warps (µs):</p>
{report.table(['warp', 'where', 'tokens', 'stores', 'finish (µs)', 'C1 sum', 'C2a sum', 'C2b sum', 'C3 sum', 'finish − sum'], tA_rows, num_cols=(2, 3, 4, 5, 6, 7, 8, 9))}
<p>Over all 240 warps, finish − sum of phases is {resid_med:.1f} µs (median) and at most {resid_max:.1f} µs.</p>
{report.table(['phase', f'slope, this dispatch', 'range over the 12 dispatches of the run'], slope_rows, num_cols=(1, 2))}
{report.figure(fig_A1, 'Figure 2. Time spent on each token of three warps of this dispatch, split into the four phases. Left: the last warp to finish. Middle: the median warp. Right: the first warp to finish. Token 1 is the first in the warp’s list.')}
{report.figure(fig_A2, f'Figure 3. Median duration of each phase against the time the iteration started, for the {D["ng"]} speed groups of this dispatch. Dashed lines: when the faster groups finished. Note the different vertical scales. C1 of a warp’s first token is zero, because there are no earlier stores to wait for.')}
<h3>Reasoning</h3>
<ol>
<li>The four phases account for the whole finish time, except about {resid_med:.0f} µs for the final wait. So the extra time of a late warp must be in one or more of the four phases.</li>
<li>The slopes say where: C3 takes {D["slope"]["c3"] * 100:.0f} % of the extra time, C1 {D["slope"]["c1"] * 100:.0f} %, C2a {D["slope"]["c2a"] * 100:.0f} % and C2b {D["slope"]["c2b"] * 100:.0f} %. All 12 dispatches give nearly the same slopes (table).</li>
<li>C3 only starts bulk stores. When the SM has room, starting one store takes about 0.1 µs (E1, Test 4, measured about 110 ns per copy instruction). Yet on the slow SMs, C3 takes about {c3_early[gl]:.0f} µs per token while all SMs are sending, against {c3_early['fast']:.0f} µs on the fast SMs (Figure 3). E1 (Test 4) measured why the start of a store can take this long: when the SM already holds a few stores that have not left yet, the <code>cp.async.bulk</code> instruction itself waits until one of them leaves. So a long C3 means the SM is not getting rid of its stores fast enough.</li>
<li>C1 waits until the previous token's stores have left the SM. It is also longer on the slow SMs ({c1_early[gl]:.0f} µs against {c1_early['fast']:.0f} µs per token while all send). Together, C3 and C1 hold {(D["slope"]["c3"] + D["slope"]["c1"]) * 100:.0f} % of the extra time. Both are waiting for stores to leave the SM.</li>
<li>C2a and C2b also grow a little on the slow SMs. They start a load from the GPU's own memory and do an atomic add, which do not send anything to other GPUs. We do not know why they grow.</li>
<li>The time course (Figure 3): C3 on the slow SMs is long only while the faster groups are still sending. After the faster groups finish, C3 on the slow SMs drops to {c3_late_slow:.0f} µs. So the long C3 is not a fixed property of those SMs.</li>
</ol>
<div class="finding"><b>Conclusion of Test A.</b> The late warps lose their time while sending: {D["slope"]["c3"] * 100:.0f} % of the extra time is in starting the bulk stores (C3) and {D["slope"]["c1"] * 100:.0f} % in waiting for the previous stores to leave (C1). On the slow SMs C3 is long only while the other SMs are still sending.</div>
<div class="warnbox"><b>Limits of Test A.</b>
<ul>
<li>The stamps show <i>when</i> the warp waits, not <i>what</i> it waits for. That the store instruction waits for space in the SM is taken from E1, not measured here.</li>
<li>Slopes describe the 240 warps of a dispatch together. They do not say that every late warp has the same split.</li>
<li>The clock moves in steps of 32 ns. This does not matter for phases of microseconds.</li>
<li>One run with uniform routing.</li>
</ul></div>

<h2>4. Test B · Which warp is last, and is it special?</h2>
{SRC['B']}
<h3>Steps</h3>
<ol>
<li>Sort the 240 warps of this dispatch by finish time. List the last eight with their block, dispatch-warp number and physical SM.</li>
<li>Repeat for all 12 dispatches of the run: which warp is last, is it in the slowest speed group of its GPU, and how much earlier did the 2nd and the 5th last warps finish?</li>
<li>Inside each block, compute each warp's deviation = its finish − the median finish of its block. Collect by dispatch-warp number over the 12 dispatches × 16 blocks.</li>
</ol>
<h3>What one number means</h3>
<p>"Gap to 2nd = {fin[strag] - fin[order[-2]]:.1f} µs" means: the second-last warp finished {fin[strag] - fin[order[-2]]:.1f} µs before the last one.</p>
<h3>Results</h3>
<p>The last eight warps of this dispatch:</p>
{report.table(['rank', 'block', 'dispatch warp', 'physical SM', 'finish (µs)', 'earlier than the last (µs)'], tB_top, num_cols=(0, 1, 2, 3, 4, 5))}
<p>The last warp in each of the 12 dispatches of the run:</p>
{report.table(['GPU', 'repeat', 'block', 'dispatch warp', 'physical SM', 'in the slowest group', 'finish (µs)', 'gap to 2nd (µs)', 'gap to 5th (µs)'], tB_last, num_cols=(1, 2, 3, 4, 6, 7, 8))}
{report.figure(fig_B, f'Figure 4. (a) Finish of every warp of this dispatch, by block. Green squares: dispatch warp 0; orange diamonds: dispatch warps 3, 7, 11; blue: the others. (b) Deviation from the block median by dispatch-warp number, over the 12 dispatches × 16 blocks of the run; the bar is the median, the line spans the 10th to 90th percentile.')}
<h3>Reasoning</h3>
<ol>
<li>In this dispatch the last warp is {dname(strag)}, at {fin[strag]:.1f} µs. The second-last finished only {fin[strag] - fin[order[-2]]:.1f} µs earlier, and the eight last warps are all within {fin[strag] - fin[top[-1]]:.1f} µs. All eight run on SMs {', '.join(map(str, top_sms))}, which belong to the slowest speed group. So "the last warp" is one of many warps that finish at nearly the same moment, not a warp that stands out.</li>
<li>Across the 12 dispatches, the last warp is in the slowest speed group of its GPU in {n_slow} of 12 cases, and it is dispatch warp 0 in {n_w0} of 12. The block changes between repeats and GPUs. The gap to the second-last warp is at most {gap_max:.1f} µs.</li>
<li>Why dispatch warp 0? It is the only warp with an 18th token. Inside a block it finishes {dmed[0]:.1f} µs after the median (Figure 4(b)). That is enough to make it the last of its group, but small compared with one average iteration ({it_mean:.0f} µs on this GPU). We do not explain why one more token costs so little.</li>
<li>In the block of the last warp, 12 of the 15 warps finish within {spread12:.0f} µs. The other three, dispatch warps 3, 7 and 11, finish about {-dev_g3:.0f} µs earlier than their block's median, in every block of every dispatch of this run.</li>
<li><b>A possible reason for warps 3, 7 and 11 (not measured).</b> The 19 warps of a block are numbered 0–18: the notify warps are 0–3, dispatch warp d is warp 4 + d. It is widely assumed, but not documented by NVIDIA, that warp w runs on scheduler w mod 4. Then dispatch warps 3, 7 and 11 are the only dispatch warps on scheduler 3, which holds 3 dispatch warps while each other scheduler holds 4. (Every scheduler also holds one notify warp.) Fewer warps on a scheduler could let each one go faster. The trace cannot confirm this.</li>
</ol>
<div class="finding"><b>Conclusion of Test B.</b> In this dispatch the last warp is {dname(strag)}, but only by {fin[strag] - fin[order[-2]]:.1f} µs. What repeats across all 12 dispatches is the kind of warp: dispatch warp 0 (one extra token) on one of the slowest SMs of its GPU. Inside a block, warps 3, 7 and 11 finish about {-dev_g3:.0f} µs early.</div>
<div class="warnbox"><b>Limits of Test B.</b> One run of 12 dispatches. The scheduler explanation is a hypothesis. The small effect of the 18th token is not explained.</div>

<h2>5. What this means for DeepEP</h2>
{SRC['deepep']}
<ul>
<li>The late warps of a dispatch are not doing more work. They spend their extra time in the part of the loop that starts the bulk stores (C3) and in the wait for the previous stores (C1). These are the lines that send data.</li>
<li>The very last warp is decided by small things (one extra token, which SM a block lands on), and it changes between dispatches. A tool that names "the straggler" should name the group of nearly tied warps and the SMs they run on, not one warp.</li>
<li>Possible changes, not tested here: give the extra tokens to warps that are known to finish early (for example dispatch warps 3, 7 and 11), or let warps take tokens from a shared counter instead of a fixed list.</li>
</ul>

<h2>6. Putting the two tests together</h2>
<ol>
<li>The last warp is on one of the slowest SMs (Test B: {n_slow} of 12 dispatches). On those SMs, C3 takes about {c3_early[gl]:.0f} µs per token while all SMs send, against {c3_early['fast']:.0f} µs on the fast SMs (Test A).</li>
<li>Its extra delay compared with its own block-mates is small, about {dmed[0]:.0f} µs for the extra token (Test B). Its extra delay compared with the first warp of the GPU is large, {fin[strag] - fin[fast]:.0f} µs, and {D["slope"]["c3"] * 100:.0f} % of such differences lie in C3 (Test A).</li>
</ol>

<div class="warnbox"><b>Changes from the earlier version of this page.</b>
<ol>
<li><b>Wrong phase definition: "C2a: top-k loads and the destination-slot atomic issued".</b> The atomic is in C2b. C2a starts the token load, reads the experts and writes the token header.</li>
<li><b>Wrong: "the per-lane queue of about seven stores (E1)".</b> E1 measured that the store instruction blocks when the SM already holds a few unsent stores; the number depends on the size, and the limit belongs to the SM, not to a lane.</li>
<li><b>Wrong: "the dark band in the first iterations is the start-of-kernel burst, when all 240 warps issue at once".</b> On the slow SMs C3 stays long for as long as the faster SMs are sending (about the first 300 µs on this GPU), then drops (Test A, Figure 3). It is not a burst at the start.</li>
<li><b>Imprecise: "the exact straggler is block 2, dispatch warp 0, on SM 128".</b> True for this dispatch, but the second-last warp was only {fin[strag] - fin[order[-2]]:.1f} µs earlier, and other dispatches have other last blocks (Test B).</li>
<li><b>Imprecise: "its fifteen warps all finish within about 10 µs of each other except three".</b> The 12 warps finish within {spread12:.0f} µs.</li>
<li><b>Wrong reason: "scheduler 3 holds a notify warp that finishes early, so its warps share it with two other dispatch warps instead of three".</b> Every scheduler holds one notify warp. Scheduler 3 holds 3 dispatch warps, the others 4, if warp w runs on scheduler w mod 4 — which is an assumption. The value "62 µs" was this dispatch; over the run the median is {-dev_g3:.0f} µs.</li>
<li><b>Imprecise: "an 18th token, 14 KB more work".</b> An extra token means one store per destination GPU, about 3.6 stores. Its measured cost is only about {dmed[0]:.0f} µs.</li>
<li><b>Replaced: correlations of each phase with the finish.</b> All four phases are parts of the finish time, so they all correlate with it. The slopes, which add up to 1, show the share of each phase instead.</li>
<li><b>Removed:</b> the arbitrary cut at "the first six iterations" (replaced by the time course), the claims that every effect is "predictable before the kernel runs" and that the remedies are "all software" (untested), and references to "the dark segment" of another document.</li>
</ol></div>
'''
html = report.page('E7 · One dispatch: where do the late warps lose time, and which warp is last?',
                   'One dispatch of E7 looked at warp by warp and token by token: which phase of the loop holds the extra time of the late warps, and whether the last warp is special.',
                   f'experiment E7, follow-up · {GPU(R)}, traced repeat {REP + 1} of results/ratio1_smid.pt (plus the other 11 dispatches of that run) · script: e7_one_iteration.py', body)
open(os.path.join(HERE, 'one-iteration.html'), 'w').write(html)
print('wrote one-iteration.html', len(html) // 1024, 'KB')
