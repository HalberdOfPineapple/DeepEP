"""Blind diagnosis of case04: compare cases/case04/run.pt with baseline/run.pt and write cases/case04/diagnosis.html.

Run (CPU only):
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate deepep
  CUDA_VISIBLE_DEVICES="" python blind/cases/case04/diagnose.py
"""
import os, sys, json, time, html
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
BLIND = os.path.dirname(os.path.dirname(HERE))
COMMON = os.path.join(os.path.dirname(BLIND), 'common')
sys.path.insert(0, COMMON)
import viz, report, traceload as TLD, trace_layout as TL
from viz import PALETTE, INK, MUTED

CASE = 'case04'
_orig_load = torch.load
torch.load = lambda p, *a, **k: _orig_load(p, weights_only=False, map_location='cpu')  # CPU-only loading


def host_to_gpu(host, h_ns):
    """Map a host perf_counter stamp onto this rank's GPU clock through the two (host, gpu) samples that bracket the repeat."""
    (h0, g0, _), (h1, g1, _) = host['map0'], host['map1']
    if h1 == h0: return g0 + (h_ns - h0)
    return g0 + (h_ns - h0) * (g1 - g0) / (h1 - h0)


def analyse(path):
    run = TLD.load(path); NR = run['NR']; K = run['args']['topk']
    rows = []  # one dict per (rep, rank)
    for i in range(run['nrep']):
        tl = {}
        for r in range(NR):
            rep = run['ranks'][r]['reps'][i]; ph = TLD.phase_durations(rep); h = rep['host']
            conv = lambda v: TLD.to_rank0_clock(run, i, r, v)
            tl[r] = dict(rep=i, rank=r, call=conv(host_to_gpu(h, h['call'])), ret=conv(host_to_gpu(h, h['ret'])), sync=conv(host_to_gpu(h, h['sync'])),
                         entry=conv(ph['entry']), entry_spread_us=(max(rep['sm'][0]) - min(rep['sm'][0])) / 1e3,
                         open_release=conv(ph['open_release']), close_arrive=conv(ph['close_arrive']), close_release=conv(ph['close_release']), end=conv(ph['end']),
                         call_entry_us=(ph['entry'] - host_to_gpu(h, h['call'])) / 1e3, call_ret_us=(h['ret'] - h['call']) / 1e3, end_sync_us=(host_to_gpu(h, h['sync']) - ph['end']) / 1e3,
                         map_unc_us=max(h['map0'][2], h['map1'][2]) / 1e3, **{k: ph[k] for k in ph if k.endswith('_us')})
        t0 = min(tl[r]['call'] for r in range(NR))
        for r in range(NR):
            tl[r]['call_lag_us'] = (tl[r]['call'] - t0) / 1e3
            tl[r]['entry_lag_us'] = (tl[r]['entry'] - min(tl[q]['entry'] for q in range(NR))) / 1e3
            rows.append(tl[r])
    # loop parts and lane latencies, pooled over repeats, per rank
    loop = {}
    for r in range(NR):
        c1, c2, c3, lat, dst, at = [], [], [], [], [], []
        for i in range(run['nrep']):
            rep = run['ranks'][r]['reps'][i]; p = TLD.token_parts(rep)
            c1.append(p['slot_wait']); c2.append(p['prepare']); c3.append(p['issue'])
            l, d, _, _ = TLD.lane_latencies(rep, K); lat.append(l); dst.append(d); at.append(TLD.atomic_latencies(rep, K))
        c1, c2, c3, lat, dst, at = [np.concatenate(v) for v in (c1, c2, c3, lat, dst, at)]
        loop[r] = dict(C1_med=np.median(c1) / 1e3, C1_p99=np.percentile(c1, 99) / 1e3, C2_med=np.median(c2) / 1e3, C2_p99=np.percentile(c2, 99) / 1e3,
                       C3_med=np.median(c3) / 1e3, C3_p99=np.percentile(c3, 99) / 1e3, lat_med=np.median(lat) / 1e3, lat_p99=np.percentile(lat, 99) / 1e3,
                       lat_by_dst=[float(np.median(lat[dst == d])) / 1e3 for d in range(NR)], atomic_med=np.median(at) / 1e3, atomic_p99=np.percentile(at, 99) / 1e3)
    # per-block finish (last warp store accepted - open release), median over repeats
    blocks = {}
    for r in range(NR):
        fins = []
        for i in range(run['nrep']):
            rep = run['ranks'][r]['reps'][i]; w = rep['warp']; rel = max(rep['sm'][2]); done = w[:, 1].numpy(); blk = np.arange(len(done)) // 15; m = done > 0
            fins.append([(done[m][blk[m] == b].max() - rel) / 1e3 for b in range(run['sms'])])
        blocks[r] = np.median(np.array(fins), axis=0)
    return run, rows, loop, blocks


base_run, base_rows, base_loop, base_blocks = analyse(os.path.join(BLIND, 'baseline', 'run.pt'))
case_run, case_rows, case_loop, case_blocks = analyse(os.path.join(BLIND, 'cases', CASE, 'run.pt'))
NR = base_run['NR']; NREP = base_run['nrep']
nv_b = json.load(open(os.path.join(BLIND, 'baseline', 'nvlink.json'))); nv_c = json.load(open(os.path.join(BLIND, 'cases', CASE, 'nvlink.json')))


def med(rows, key, rank=None, rep=None):
    v = [x[key] for x in rows if (rank is None or x['rank'] == rank) and (rep is None or x['rep'] == rep)]
    return float(np.median(v))


def rng(rows, key, rank):
    v = [x[key] for x in rows if x['rank'] == rank]; return min(v), max(v)


def f1(v): return f'{v:.1f}'


# ---------------- 1. configuration, routing, link bytes ----------------
args_b, args_c = base_run['args'], case_run['args']
arg_rows = [(k, args_b.get(k), args_c.get(k), 'same' if args_b.get(k) == args_c.get(k) else '<span class="tag bad">differs</span>') for k in sorted(set(args_b) | set(args_c))]
args_same = all(args_b.get(k) == args_c.get(k) for k in set(args_b) | set(args_c))
route_rows = []
route_same = True
for r in range(NR):
    gb = next(g for g in base_run['raw']['ranks'] if g['rank'] == r); gc = next(g for g in case_run['raw']['ranks'] if g['rank'] == r)
    same_dst = torch.equal(gb['dst_counts'], gc['dst_counts']); same_topk = torch.equal(gb['topk_idx'], gc['topk_idx'])
    route_same &= same_dst and same_topk
    route_rows.append((f'rank {r} (GPU {4 + r})', str(gb['dst_counts'].tolist()), str(gc['dst_counts'].tolist()), f'{gb["k_mean"]:.3f} / {gc["k_mean"]:.3f}',
                       f'{gb["num_recv_token_expert_pairs"]} / {gc["num_recv_token_expert_pairs"]}', 'identical' if same_topk else '<span class="tag bad">differs</span>'))
nv_rows = []
for g in sorted(nv_b['before']):
    dtb = nv_b['after'][g]['tx'] - nv_b['before'][g]['tx']; drb = nv_b['after'][g]['rx'] - nv_b['before'][g]['rx']
    dtc = nv_c['after'][g]['tx'] - nv_c['before'][g]['tx']; drc = nv_c['after'][g]['rx'] - nv_c['before'][g]['rx']
    nv_rows.append((f'GPU {g} (rank {int(g) - 4})', f'{dtb / 2**20:.3f}', f'{dtc / 2**20:.3f}', f'{(dtc - dtb) / 2**10:+.3f}', f'{drb / 2**20:.3f}', f'{drc / 2**20:.3f}', f'{(drc - drb) / 2**10:+.3f}'))
kin_rows = [(f'rank {r} (GPU {4 + r})', f'{base_run["ranks"][r]["t_untraced_s"] * 1e6:.1f}', f'{case_run["ranks"][r]["t_untraced_s"] * 1e6:.1f}',
             f'{(case_run["ranks"][r]["t_untraced_s"] - base_run["ranks"][r]["t_untraced_s"]) * 1e6:+.1f}',
             f'{base_run["ranks"][r]["t_traced_s"] * 1e6:.1f}', f'{case_run["ranks"][r]["t_traced_s"] * 1e6:.1f}') for r in range(NR)]

# ---------------- 2. per-phase excess table ----------------
PHASES = [('A_us', 'A · sync in (entry → open-barrier release)'), ('B_us', 'B · counts (release → count stores issued)'), ('data_us', 'C · data plane (release → last warp done)'),
          ('E_wait_us', 'E · sync out (last warp done → close release)'), ('F_us', 'F · hand-off (close release → kernel end)'), ('end_sync_us', 'return path (kernel end → host sync, ±5 µs)'),
          ('span_us', 'whole kernel (entry → end)')]
phase_rows = []
excess = {}
for key, label in PHASES:
    cells = [label]
    for r in range(NR):
        b = med(base_rows, key, r); c = med(case_rows, key, r); bmin, bmax = rng(base_rows, key, r); cmin, cmax = rng(case_rows, key, r)
        excess[(key, r)] = c - b
        flag = ' <span class="tag bad">excess</span>' if (c - b) > max(20.0, bmax - b) and cmin > bmax else ''
        cells.append(f'<span>{b:.1f} [{bmin:.0f}–{bmax:.0f}] → <b>{c:.1f}</b> [{cmin:.0f}–{cmax:.0f}] = <b>{c - b:+.1f}</b>{flag}</span>')
    phase_rows.append(cells)

# ---------------- 3. tests ----------------
# Test A1: entry skew on one clock, who entered last
skew_rows = []
for i in range(NREP):
    for name, rows in (('baseline', base_rows), ('case', case_rows)):
        rr = [x for x in rows if x['rep'] == i]; last = max(rr, key=lambda x: x['entry'])
        skew_rows.append((name, i, f'{max(x["entry_lag_us"] for x in rr):.1f}', f'rank {last["rank"]} (GPU {4 + last["rank"]})',
                          ' / '.join(f'{x["call_lag_us"]:.0f}' for x in rr), ' / '.join(f'{x["call_entry_us"]:.0f}' for x in rr), ' / '.join(f'{x["A_wait_us"]:.0f}' for x in rr)))
# summary numbers for the text
late_rank = 2
case_call_lag = [x['call_lag_us'] for x in case_rows if x['rank'] == late_rank]
case_entry_lag = [x['entry_lag_us'] for x in case_rows if x['rank'] == late_rank]
case_ce_late = [x['call_entry_us'] for x in case_rows if x['rank'] == late_rank]
case_ce_other = [x['call_entry_us'] for x in case_rows if x['rank'] != late_rank]
base_ce = [x['call_entry_us'] for x in base_rows]
base_call_lag_max = max(x['call_lag_us'] for x in base_rows)
base_entry_lag_max = max(x['entry_lag_us'] for x in base_rows)
others_wait = [x['A_wait_us'] for x in case_rows if x['rank'] != late_rank]
late_wait = [x['A_wait_us'] for x in case_rows if x['rank'] == late_rank]
base_wait = [x['A_wait_us'] for x in base_rows]
case_call_ret_late = [x['call_ret_us'] for x in case_rows if x['rank'] == late_rank]
case_call_ret_other = [x['call_ret_us'] for x in case_rows if x['rank'] != late_rank]
base_call_ret = [x['call_ret_us'] for x in base_rows]
map_unc = max(x['map_unc_us'] for x in case_rows + base_rows)
drift = []
for run in (base_run, case_run):
    for i in range(NREP):
        c = run['raw']['ranks'][0]['clocks'][i]
        drift += [abs(c['after']['offset'][k] - c['before']['offset'][k]) for k in c['before']['offset'] if k[0] == 0]
drift_max_us = max(drift) / 1e3

# loop table
loop_rows = []
for r in range(NR):
    b, c = base_loop[r], case_loop[r]
    loop_rows.append((f'rank {r}', f'{b["C1_med"]:.2f} / {b["C1_p99"]:.1f} → {c["C1_med"]:.2f} / {c["C1_p99"]:.1f}', f'{b["C2_med"]:.2f} / {b["C2_p99"]:.1f} → {c["C2_med"]:.2f} / {c["C2_p99"]:.1f}',
                      f'{b["C3_med"]:.2f} / {b["C3_p99"]:.1f} → {c["C3_med"]:.2f} / {c["C3_p99"]:.1f}', f'{b["lat_med"]:.2f} / {b["lat_p99"]:.1f} → {c["lat_med"]:.2f} / {c["lat_p99"]:.1f}',
                      ' '.join(f'{v:.2f}' for v in b['lat_by_dst']) + ' → ' + ' '.join(f'{v:.2f}' for v in c['lat_by_dst']), f'{b["atomic_med"]:.2f} / {b["atomic_p99"]:.1f} → {c["atomic_med"]:.2f} / {c["atomic_p99"]:.1f}'))
block_rows = []
for r in range(NR):
    d = case_blocks[r] - base_blocks[r]
    block_rows.append((f'rank {r}', ' '.join(f'{v:.0f}' for v in base_blocks[r]), ' '.join(f'{v:.0f}' for v in case_blocks[r]), f'{d.min():+.0f} … {d.max():+.0f}'))
# B: count-store one-way check is not available per store in the loader; use B_us per rank (above) and the close-arrive order
close_rows = []
for i in range(NREP):
    for name, rows in (('baseline', base_rows), ('case', case_rows)):
        rr = [x for x in rows if x['rep'] == i]; last = max(rr, key=lambda x: x['close_arrive']); first = min(rr, key=lambda x: x['close_arrive'])
        close_rows.append((name, i, f'rank {last["rank"]}', f'{(last["close_arrive"] - first["close_arrive"]) / 1e3:.1f}', ' / '.join(f'{x["tail_us"]:.0f}' for x in rr)))

# ---------------- figures ----------------
def fig_timeline(rows_b, rows_c, rep):
    f, axes = viz.fig(8.6, 5.0, nrows=2, sharex=True, gridspec_kw=dict(hspace=0.45))
    for ax, rows, name in zip(axes, (rows_b, rows_c), ('baseline', CASE)):
        rr = [x for x in rows if x['rep'] == rep]; t0 = min(x['call'] for x in rr)
        for x in rr:
            r = x['rank']; y = NR - 1 - r; col = PALETTE[r]
            ax.plot([(x['call'] - t0) / 1e3], [y], marker='|', color=INK, markersize=16, ls='none', zorder=5)
            ax.plot([(x['entry'] - t0) / 1e3], [y], marker='>', color=col, markersize=7, ls='none', zorder=5)
            ax.hlines(y, (x['entry'] - t0) / 1e3, (x['open_release'] - t0) / 1e3, color=col, lw=6, alpha=0.35)
            ax.hlines(y, (x['open_release'] - t0) / 1e3, (x['end'] - t0) / 1e3, color=col, lw=6)
            ax.plot([(x['ret'] - t0) / 1e3], [y], marker='o', color=INK, markersize=4, ls='none', zorder=5, markerfacecolor='white')
        ax.set_yticks(range(NR)); ax.set_yticklabels([f'rank {NR - 1 - y} (GPU {4 + NR - 1 - y})' for y in range(NR)], fontsize=8)
        ax.set_title(f'{name}, repeat {rep}')
    axes[1].set_xlabel('µs from the earliest host call, all ranks on rank 0\'s clock')
    return viz.to_svg(f)


def fig_excess():
    keys = [('A_us', 'A sync in'), ('B_us', 'B counts'), ('data_us', 'C data'), ('E_wait_us', 'E sync out'), ('F_us', 'F hand-off'), ('end_sync_us', 'return')]
    f, ax = viz.fig(8.6, 3.4); w = 0.18
    for r in range(NR):
        ys = [excess[(k, r)] for k, _ in keys]
        bars = ax.bar(np.arange(len(keys)) + (r - 1.5) * w, ys, width=w - 0.02, color=PALETTE[r], label=f'rank {r} (GPU {4 + r})')
        for xi, y in zip(np.arange(len(keys)) + (r - 1.5) * w, ys):
            if abs(y) > 20: ax.text(xi, y + 6, f'{y:+.0f}', ha='center', fontsize=7, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel('median case − median baseline (µs)'); ax.set_title('Excess per phase and rank: only phase A on ranks 0, 1 and 3 moved')
    viz.legend_below(ax, ncol=4)
    return viz.to_svg(f)


def fig_lag():
    f, axes = viz.fig(8.6, 3.4, ncols=2)
    ax = axes[0]
    for name, rows, mk in (('baseline', base_rows, 'o'), (CASE, case_rows, 's')):
        for r in range(NR):
            rr = [x for x in rows if x['rank'] == r]
            ax.plot([x['call_lag_us'] for x in rr], [x['entry_lag_us'] for x in rr], mk, color=PALETTE[r], markersize=6, alpha=0.85, markerfacecolor='none' if name == 'baseline' else PALETTE[r],
                    label=f'rank {r} {name}' if True else None)
    lim = max(x['entry_lag_us'] for x in case_rows) * 1.1
    ax.plot([0, lim], [0, lim], color=MUTED, lw=0.8, ls='--'); ax.set_xlabel('host call lag behind the earliest rank (µs)'); ax.set_ylabel('kernel-entry lag behind the earliest rank (µs)')
    ax.set_title('Late host call → late entry, one for one (dashed: y = x)')
    viz.legend_below(ax, ncol=2)
    ax = axes[1]
    for name, rows, mk in (('baseline', base_rows, 'o'), (CASE, case_rows, 's')):
        for r in range(NR):
            rr = [x for x in rows if x['rank'] == r]
            ax.plot([x['rep'] + (r - 1.5) * 0.12 for x in rr], [x['call_entry_us'] for x in rr], mk, color=PALETTE[r], markersize=6, alpha=0.85, markerfacecolor='none' if name == 'baseline' else PALETTE[r])
    ax.set_xlabel('repeat'); ax.set_ylabel('host call → kernel entry (µs)'); ax.set_ylim(0, None); ax.set_xticks(range(NREP))
    ax.set_title('Launch path on each rank: the late rank is not slower (open: baseline, filled: case)')
    return viz.to_svg(f)


def fig_blocks():
    f, axes = viz.fig(8.6, 2.8, ncols=NR, sharey=True)
    for r, ax in enumerate(axes):
        ax.plot(range(16), base_blocks[r], 'o', color=MUTED, markersize=5, markerfacecolor='none', label='baseline')
        ax.plot(range(16), case_blocks[r], 's', color=PALETTE[r], markersize=4, label=CASE)
        ax.set_title(f'rank {r}', fontsize=9); ax.set_xlabel('block'); ax.tick_params(labelsize=7)
    axes[0].set_ylabel('block finish after open release (µs)'); viz.legend_below(axes[0], ncol=2)
    return viz.to_svg(f)


svg_timeline = fig_timeline(base_rows, case_rows, 0)
svg_excess = fig_excess(); svg_lag = fig_lag(); svg_blocks = fig_blocks()

# ---------------- page ----------------
def tab(headers, rows, num=()): return report.table(headers, rows, num_cols=num)

body = f'''
<div class="callout"><b>Verdict in one paragraph.</b> The run is degraded. Every one of the five traced dispatches is about {np.median([x["span_us"] for x in case_rows if x["rank"] != late_rank]) - np.median([x["span_us"] for x in base_rows]):.0f} µs longer than the baseline on ranks 0, 1 and 3, and all of that excess is in phase A (the opening barrier). Placing all ranks on one clock shows that rank {late_rank} (GPU {4 + late_rank}) entered the kernel {min(case_entry_lag):.0f}–{max(case_entry_lag):.0f} µs after the others, in every repeat. Rank {late_rank}'s host called <code>dispatch()</code> {min(case_call_lag):.0f}–{max(case_call_lag):.0f} µs after the other hosts, and its own launch path (host call → kernel entry) was normal, {min(case_ce_late):.0f}–{max(case_ce_late):.0f} µs. So rank {late_rank}'s GPU was idle and waiting; the delay happened on its host, before the call. The data plane, the count exchange, the closing barrier, the hand-off, the routing and the NVLink byte totals are all unchanged. Cause: a host-side delay on rank {late_rank}'s process before each launch. Confidence: high.</div>

<h2>1. What was compared with what</h2>
<p>Two recordings of the same DeepEP dispatch: <code>baseline/run.pt</code> (recorded {base_run["raw"]["time"]}, quiet) and <code>cases/{CASE}/run.pt</code> (recorded {case_run["raw"]["time"]}). Both were made by <code>common/run_dispatch.py</code> on GPUs 4–7 (ranks 0–3), 16 SMs, 4,096 tokens per rank, top-8 routing over 256 experts, 5 traced repeats each. Every number below is computed from the recorded trace stamps, host stamps and clock offsets with <code>common/traceload.py</code>; the script is <code>cases/{CASE}/diagnose.py</code>. Nothing was run on the GPUs.</p>
<p><b>Terms.</b> A <i>rank</i> is one process on one GPU (rank r is GPU 4+r). A <i>phase</i> is a stretch of the kernel between two stamps: A = kernel entry to the release of the opening barrier (all ranks must arrive before any proceeds), B = the count exchange, C = the data plane (the warps writing tokens into peers' memory), E = the closing barrier, F = the hand-off to the kernel end. <i>Excess</i> = value in the case minus the median value in the baseline. All stamps are on the GPU nanosecond clock; stamps from different GPUs are put on rank 0's clock using the offsets measured right before and after each dispatch (drift between the two measurements at most {drift_max_us:.2f} µs here). Host stamps are mapped onto the GPU clock with an uncertainty of about ±{map_unc:.0f} µs.</p>

<h3>1.1 Configuration</h3>
<p>The recorded <code>args</code> of the two runs are {"identical" if args_same else "<b>not identical</b>"}.</p>
{tab(['argument', 'baseline', CASE, ''], arg_rows)}

<h3>1.2 Routing</h3>
<p>The routing (which tokens go to which rank) is {"identical" if route_same else "<b>different</b>"}: the per-rank destination counts and the full <code>topk_idx</code> tensors match element for element, and the received token-expert pair counts match.</p>
{tab(['sender', 'baseline dst_counts', f'{CASE} dst_counts', 'mean destinations per token (base / case)', 'received pairs (base / case)', 'topk_idx'], route_rows)}

<h3>1.3 NVLink byte totals (whole run)</h3>
<p><code>nvlink.json</code> gives the bytes sent (TX) and received (RX) by each GPU over its 18 links, read once before and once after the whole run. The workload is deterministic, so the baseline's totals are the run's own traffic. Any excess in the case would be traffic from somewhere else. The differences are a few KiB on roughly 13.5 GiB, which is counter noise: <b>no foreign traffic on the links</b>.</p>
{tab(['GPU', 'TX baseline (GiB)', f'TX {CASE} (GiB)', 'TX diff (MiB)', 'RX baseline (GiB)', f'RX {CASE} (GiB)', 'RX diff (MiB)'], nv_rows, num=(1, 2, 3, 4, 5, 6))}

<h3>1.4 Kineto kernel time (20 untraced iterations, with a barrier before each)</h3>
<p>The Kineto step runs before the traced repeats. Its kernel times are the same in both runs (differences of about 1 µs). A 300 µs late rank would lengthen the kernel on the other ranks by that much in the Kineto step as well, so the delay was not present during the Kineto step; it is present in all five traced repeats (next section).</p>
{tab(['rank', 'untraced baseline (µs)', f'untraced {CASE} (µs)', 'diff (µs)', 'traced baseline (µs)', f'traced {CASE} (µs)'], kin_rows, num=(1, 2, 3, 4, 5))}

<h2>2. Per-phase excess, baseline vs case, per rank</h2>
<p>Each cell reads: baseline median [min–max over 5 repeats] → <b>case median</b> [min–max] = <b>excess</b>. A cell is flagged when the whole case range lies above the whole baseline range and the excess is more than 20 µs. Phase A is measured as kernel entry → opening-barrier release (it includes about 0.4 µs of entry work; the rest is waiting for the slowest rank).</p>
{tab(['phase'] + [f'rank {r} (GPU {4 + r})' for r in range(NR)], phase_rows)}
{report.figure(svg_excess, 'Figure 1. Excess (case median minus baseline median) per phase and per rank. Only phase A on ranks 0, 1 and 3 is above zero by more than the baseline spread; rank 2 has no excess anywhere. Every other phase is within a few µs of the baseline.')}
<p>The baseline itself contains one repeat (repeat 3) where rank 3 was about 92 µs late and ranks 0–2 waited 91–96 µs in phase A. That is the ordinary launch jitter on this machine (E6 found about 85 µs of slack in the launch path). The case's phase A on ranks 0, 1 and 3 is {min(others_wait):.0f}–{max(others_wait):.0f} µs in all five repeats, three times the largest baseline value, so it is outside baseline noise.</p>

<h2>3. Tests applied</h2>
<h3>3.1 Phase A rule: which rank entered last, and was its host or its GPU late?</h3>
<p>Step 1 of the method puts the excess in phase A. The rule for phase A has two questions. (a) Put every rank's kernel-entry stamp on one clock: the last one to arrive is the cause. (b) On that rank, compare the host-call stamp with the kernel-entry stamp: if the call was on time but the entry late, the GPU was busy before the kernel; if the call itself was late, the host was slow.</p>
{tab(['run', 'repeat', 'entry skew (µs)', 'last to enter', 'host-call lag per rank 0/1/2/3 (µs)', 'call → entry per rank 0/1/2/3 (µs)', 'opening wait per rank 0/1/2/3 (µs)'], skew_rows, num=(1, 2))}
<p><b>Reading.</b> In the case, rank {late_rank} enters last in all 5 repeats, by {min(case_entry_lag):.0f}–{max(case_entry_lag):.0f} µs (baseline: the last rank changes from repeat to repeat and the skew is at most {base_entry_lag_max:.0f} µs). Rank {late_rank}'s host call is {min(case_call_lag):.0f}–{max(case_call_lag):.0f} µs behind the earliest host call (baseline: at most {base_call_lag_max:.0f} µs). Its call → entry time is {min(case_ce_late):.0f}–{max(case_ce_late):.0f} µs, against {min(case_ce_other):.0f}–{max(case_ce_other):.0f} µs on the other ranks of the case and {min(base_ce):.0f}–{max(base_ce):.0f} µs in the baseline. So the launch itself was not slowed down on rank {late_rank}; the call was issued late. The opening wait of ranks 0, 1 and 3 ({min(others_wait):.0f}–{max(others_wait):.0f} µs) equals rank {late_rank}'s entry lag minus the few µs of the baseline wait, as E6 predicts for a host-side delay (paid almost in full), and rank {late_rank}'s own wait is {np.median(late_wait):.1f} µs in every repeat, the minimum.</p>
{report.figure(svg_timeline, f'Figure 2. One dispatch (repeat 0) in the baseline (top) and the case (bottom), the four ranks on rank 0\'s clock. The black tick is the host call, the triangle the kernel entry, the pale bar the opening-barrier wait, the solid bar the rest of the kernel, the circle the host return. In the case, rank {late_rank}\'s host call and kernel entry are both about 300 µs late while its call → entry distance is the same as everyone else\'s; the three other ranks sit in the barrier for exactly that time.')}
{report.figure(svg_lag, 'Figure 3. Left: for every rank and repeat, how far behind the earliest rank the host call was (x) against how far behind the kernel entry was (y). The case points of rank 2 (filled green squares) lie on the y = x line at about 300 µs: the entry is late by exactly the amount the call was late. Right: host call → kernel entry per rank and repeat. All values sit in the usual 77–122 µs band; rank 2 in the case is at the low end, so its GPU was not busy.')}
<p><b>Host-side durations on rank {late_rank}.</b> The host time spent inside <code>dispatch()</code> (call → return) is {min(case_call_ret_late):.0f}–{max(case_call_ret_late):.0f} µs on rank {late_rank} in the case, against {min(case_call_ret_other):.0f}–{max(case_call_ret_other):.0f} µs on the other case ranks and {min(base_call_ret):.0f}–{max(base_call_ret):.0f} µs in the baseline. It is <i>shorter</i> on the late rank because the call blocks until the kernel finishes (CPU sync on), and the late rank waits less. The time from kernel end to the host's <code>synchronize()</code> return is unchanged ({med(base_rows, "end_sync_us"):.0f} µs baseline, {med(case_rows, "end_sync_us"):.0f} µs case). The host of rank {late_rank} was therefore late only in the stretch between the barrier that precedes the repeat and the <code>dispatch()</code> call; once it called, everything on it ran at normal speed.</p>

<h3>3.2 Phase C checks (to rule out a slower data plane)</h3>
<p>The loop parts per token (C1 = waiting for a free slot, C2 = loading the token and the slot atomic, C3 = issuing the stores), the per-lane store latency (store issue → local acceptance) overall and by destination, and the slot-atomic latency. All pooled over 5 repeats; values are median / 99th percentile in µs, baseline → case.</p>
{tab(['sender', 'C1 slot wait', 'C2 prepare', 'C3 issue', 'lane latency', 'lane latency by destination 0 1 2 3', 'slot atomic'], loop_rows)}
<p>Nothing moved by more than 0.1 µs at the median or 0.6 µs at the 99th percentile. Latency is equal to all destinations in both runs (no hot destination).</p>
{report.figure(svg_blocks, 'Figure 4. Finish time of each of the 16 blocks (last store accepted, measured from the opening-barrier release), median over repeats, baseline (open grey) against case (filled). The per-block levels are the fixed per-TPC levels of each GPU seen in E7 and they are the same in both runs.')}
{tab(['rank', 'baseline block finish (µs, blocks 0–15)', f'{CASE} block finish (µs)', 'difference range (µs)'], block_rows)}

<h3>3.3 Phases B, E, F</h3>
<p>B (release → count stores issued) is {med(base_rows, "B_us"):.0f} µs baseline, {med(case_rows, "B_us"):.0f} µs case. E: the rank that arrives last at the closing barrier and the spread of arrivals, per repeat; the tail (first warp done → last warp done) per rank.</p>
{tab(['run', 'repeat', 'last to arrive at close', 'close-arrive spread (µs)', 'warp tail per rank 0/1/2/3 (µs)'], close_rows, num=(1, 3))}
<p>The closing-barrier arrivals of the four ranks are within 2.3 µs of each other in both runs (the arrive stamp is taken after the rank's last warp, so the order within 2 µs is noise). Rank 1 has the longest data plane in both runs (its GPU has the slowest TPC level, tail about 350 µs, E7) and waits only 4 µs at the closing barrier while the others wait 50–65 µs; this is unchanged. The tails are the same in both runs. F (close release → kernel end) is under 1 µs in both.</p>

<h2>4. Conclusion</h2>
<div class="finding">
<ul>
<li><b>Degraded:</b> yes. Kernel span on ranks 0, 1 and 3: {med(base_rows, "span_us"):.0f} µs baseline → {np.median([x["span_us"] for x in case_rows if x["rank"] != late_rank]):.0f} µs case, in all 5 traced repeats.</li>
<li><b>Phase:</b> A, the opening barrier (sync in). Excess {excess[("A_us", 0)]:+.0f} / {excess[("A_us", 1)]:+.0f} / {excess[("A_us", 2)]:+.0f} / {excess[("A_us", 3)]:+.0f} µs on ranks 0 / 1 / 2 / 3. No other phase moved.</li>
<li><b>Location:</b> rank {late_rank} (GPU {4 + late_rank}), on the host side. It entered last in every repeat, by {min(case_entry_lag):.0f}–{max(case_entry_lag):.0f} µs.</li>
<li><b>Cause:</b> a host-side delay on rank {late_rank}'s process between the pre-launch barrier and the <code>dispatch()</code> call: its host call was {min(case_call_lag):.0f}–{max(case_call_lag):.0f} µs late while its launch path (call → entry, {min(case_ce_late):.0f}–{max(case_ce_late):.0f} µs) and everything after it were normal. This is the "slow host" leaf of the phase-A rule, not the "busy GPU" leaf. The pattern matches E6's host-mode injection: a late call is paid almost in full by the other ranks, and the delayed rank's call → entry does not grow.</li>
<li><b>Confidence:</b> high. The signature repeats in all five repeats with little spread (about 290–325 µs), it is three times the largest baseline jitter, and the two separating signals (one-clock entry order, host call → entry on the late rank) agree. The host-to-GPU mapping uncertainty (±{map_unc:.0f} µs) is small against a 300 µs effect.</li>
<li><b>What would raise it further:</b> a re-run with the same configuration where rank {late_rank}'s process is given an uncontended core (or its CPU-side work before the call is removed) should bring phase A back to the baseline on all ranks; a run in which the Kineto step is also traced would show whether the delay was present only during the traced repeats, as the identical Kineto times suggest. A record of what rank {late_rank}'s host did between the barrier and the call (a CPU profile, or the thread's scheduling trace) would name the specific host-side reason, which the recorded data cannot do.</li>
</ul></div>
<p><b>What the data cannot tell.</b> The recorded stamps show that the call left the host late; they do not show why (a busy or shared CPU core, a slow return from the collective barrier on that rank, a sleep or extra work inserted before the call). All of these are host-side causes with the same fix: the launch on rank {late_rank}'s host, not its GPU, its links or its peers.</p>

<h2>5. Alternatives ruled out</h2>
<ul>
<li><b>Configuration difference.</b> The recorded <code>args</code> are identical (section 1.1).</li>
<li><b>Different routing (incast / hot destination).</b> <code>dst_counts</code>, <code>topk_idx</code> and the received pair counts are identical (1.2); per-lane latency is equal to all four destinations in both runs (3.2).</li>
<li><b>Foreign traffic on the links (another job or stream).</b> NVLink TX and RX totals differ from the baseline by a few KiB on about 13.5 GiB per GPU (1.3); the data plane, C1 and C3 are unchanged (3.2). E8 shows that foreign link traffic would double the data plane and inflate C1; nothing of the kind is here.</li>
<li><b>Busy GPU before the launch (a preceding or concurrent kernel on rank {late_rank}).</b> This would make rank {late_rank}'s host call on time and its call → entry long (E6 GPU mode). The opposite is observed: the call is {min(case_call_lag):.0f}–{max(case_call_lag):.0f} µs late and call → entry is {min(case_ce_late):.0f}–{max(case_ce_late):.0f} µs, the shortest of all ranks. The 16 blocks enter within {max(x["entry_spread_us"] for x in case_rows):.1f} µs of each other, so the cooperative launch did not wait for SMs either.</li>
<li><b>Local memory contention on a GPU (HBM neighbour).</b> C2 (load and atomic) is unchanged on every rank (3.2).</li>
<li><b>Placement / per-TPC tail.</b> The per-block finish levels are the same as the baseline on every GPU (Figure 4); the closing barrier order and the tails are unchanged (3.3).</li>
<li><b>Slow count exchange (phase B).</b> B is {med(base_rows, "B_us"):.0f} → {med(case_rows, "B_us"):.0f} µs, unchanged.</li>
<li><b>Epilogue or host return path (phase F).</b> F under 1 µs and kernel end → host sync {med(base_rows, "end_sync_us"):.0f} → {med(case_rows, "end_sync_us"):.0f} µs, unchanged.</li>
<li><b>Clock error.</b> The cross-GPU offsets drift by at most {drift_max_us:.2f} µs between the two calibrations bracketing a dispatch, and the result does not depend on them: rank {late_rank}'s opening wait ({np.median(late_wait):.1f} µs) against the others' ({min(others_wait):.0f}–{max(others_wait):.0f} µs) is a within-GPU measurement that already identifies the late rank.</li>
<li><b>"Not degraded" (baseline noise).</b> The largest baseline opening wait is {max(base_wait):.0f} µs (one repeat, rank 3 late). The case's wait on ranks 0, 1 and 3 is {min(others_wait):.0f}–{max(others_wait):.0f} µs in every repeat, always on the same rank. This is not jitter.</li>
</ul>
'''
meta = f'blind case {CASE} · diagnoser: Claude (Fable 5.1) · data: cases/{CASE}/run.pt, nvlink.json vs baseline/ · script: cases/{CASE}/diagnose.py · generated {time.strftime("%Y-%m-%d %H:%M")}'
out = os.path.join(HERE, 'diagnosis.html')
open(out, 'w').write(report.page(f'Diagnosis of blind case {CASE}', 'A recorded DeepEP dispatch compared with its quiet baseline, following the written method: which phase, which location, which cause.', meta, body))
print('wrote', out)
