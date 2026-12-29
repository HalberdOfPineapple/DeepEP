"""Build report.html for E1 from results/e1_results.json.

E1 is six separate tests. The report presents each test on its own (question, steps, what one number means,
results, conclusion) and never uses a number from one test inside another test's section. Only the final
section combines them, and it restates every number with the test it comes from.
"""
import json, os, sys, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report
from viz import PALETTE, MUTED

R = json.load(open(os.path.join(HERE, 'results', 'e1_results.json')))
HOST = [int(x) for x in R['meta']['cuda_visible'].split(',')]          # process GPU index -> host GPU number
G = lambda i: f'GPU {HOST[i]}'
lat = [r for r in R['latency'] if r['blocks'] == 1 and r['warps'] == 1]
conc = [r for r in R['latency'] if not (r['blocks'] == 1 and r['warps'] == 1)]
SIZES = sorted({r['bytes'] for r in lat})


def p50(mode, dst, b, key='p50'):
    xs = [r[key] for r in lat if r['mode'] == mode and r['dst'] == dst and r['bytes'] == b]
    return xs[0] if xs else float('nan')


def kb(b):
    return f'{b} B' if b < 1024 else (f'{b // 1024} KB' if b % 1024 == 0 else f'{b:,} B')


# =====================================================================================================
# Test 1: wait_group, destination in own memory vs in a peer GPU's memory
# =====================================================================================================
t1_rows = []
for b in SIZES:
    loc, rem = p50(0, 0, b), p50(0, 1, b)
    others = [p50(0, d, b) for d in (2, 3)]
    t1_rows.append([kb(b), f'{loc:.0f}', f'{p50(0, 0, b, "p99"):.0f}', f'{rem:.0f}', f'{p50(0, 1, b, "p99"):.0f}',
                    ' / '.join(f'{x:.0f}' for x in others), f'{rem - loc:+.0f}'])
f, axs = viz.fig(9.4, 3.6, ncols=2)
ax = axs[0]
for dst, color, lab in [(0, PALETTE[2], f'to {G(0)} memory (local)'), (1, PALETTE[0], f'to {G(1)} memory (remote)')]:
    ys = [p50(0, dst, b) for b in SIZES]
    ax.plot(SIZES, ys, marker='o', color=color, label=lab)
ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(SIZES); ax.set_xticklabels([kb(s) for s in SIZES], rotation=45, fontsize=8)
ax.set_xlabel('bytes in the copy'); ax.set_ylabel('median time (ns)')
ax.set_title('(a) Time for one copy + wait_group 0'); ax.legend(fontsize=8, loc='upper left')
ax = axs[1]
gap = [p50(0, 1, b) - p50(0, 0, b) for b in SIZES]
ax.bar(range(len(SIZES)), gap, color=PALETTE[0], width=0.6)
for i, g in enumerate(gap):
    ax.annotate(f'{abs(round(g)):.0f}', (i, g), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
ax.set_xticks(range(len(SIZES))); ax.set_xticklabels([kb(s) for s in SIZES], rotation=45, fontsize=8)
ax.set_xlabel('bytes in the copy'); ax.set_ylabel('remote − local (ns)'); ax.set_title('(b) Extra time when the destination is the other GPU')
fig_t1 = viz.to_svg(f)

# =====================================================================================================
# Test 3: fences after the copy
# =====================================================================================================
FENCE_MODES = [(0, 'wait_group 0'), (5, 'wait_group 0 + fence.acq_rel.gpu'), (2, 'wait_group 0 + fence.acq_rel.sys')]
t3_rows = []
for b in (16, 14464, 65536):
    for m, name in FENCE_MODES:
        loc, rem = p50(m, 0, b), p50(m, 1, b)
        t3_rows.append([kb(b), f'<code>{name}</code>', f'{loc:.0f}', f'{rem:.0f}', f'{rem - loc:+.0f}'])
fence_add = {(b, d): p50(2, d, b) - p50(0, d, b) for b in (16, 14464, 65536) for d in (0, 1)}
f, axs = viz.fig(9.4, 3.4, ncols=2, sharey=True)
for ax, b in zip(axs, (16, 65536)):
    x = np.arange(len(FENCE_MODES)); w = 0.36
    for k, (dst, color, lab) in enumerate([(0, PALETTE[2], f'to {G(0)} memory (local)'), (1, PALETTE[0], f'to {G(1)} memory (remote)')]):
        ys = [p50(m, dst, b) for m, _ in FENCE_MODES]
        ax.bar(x + (k - 0.5) * w, ys, width=w, color=color, label=lab)
        for xi, y in zip(x, ys):
            ax.annotate(f'{y:.0f}', (xi + (k - 0.5) * w, y), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(['wait_group 0', '+ fence .gpu', '+ fence .sys'], fontsize=9)
    ax.set_title(f'({"a" if b == 16 else "b"}) copy of {kb(b)}')
axs[0].set_ylabel('median time (ns)'); viz.legend_below(axs[0], ncol=1)
fig_t3 = viz.to_svg(f)

# =====================================================================================================
# Test 4: burst of copies with no wait
# =====================================================================================================
def burst(dst, b):
    reps = sorted([r for r in R['issue'] if r['dst'] == dst and r['bytes'] == b], key=lambda r: r['done_ns'])
    r = reps[len(reps) // 2]                                   # median repeat by total time
    t = np.array(r['issue_ns']); g = np.diff(np.concatenate([[0.0], t]))
    base = float(np.median(g[1:5])); steady = float(np.median(g[20:]))
    stall = next((i for i in range(5, len(g)) if g[i] > 1.6 * base), None)   # 0-based index of first stalled issue
    out = None
    if stall is not None:
        out = stall - t[stall - 1] / steady                    # copies started before the stall minus copies already sent (estimate)
    return dict(gaps=g, t=t, base=base, steady=steady, stall=stall, outstanding=out, done=r['done_ns'], b=b)
B = {(d, b): burst(d, b) for d in (0, 1) for b in (1024, 14464, 65536)}
t4_rows = []
for b in (1024, 14464, 65536):
    for d in (0, 1):
        x = B[(d, b)]
        t4_rows.append([kb(b), f'{G(d)} ({"local" if d == 0 else "remote"})', f'{x["base"]:.0f}',
                        (str(x['stall'] + 1) if x['stall'] is not None else 'never (512 copies)'),
                        (f'{x["steady"]:.0f}' if x['stall'] is not None else '—'), (f'{b / x["steady"]:.1f}' if x['stall'] is not None else '— (never full)'), f'{x["done"] / 1e3:.1f}'])
f, axs = viz.fig(9.4, 3.4, ncols=2, sharey=False)
for ax, b in zip(axs, (14464, 65536)):
    for d, color in [(0, PALETTE[2]), (1, PALETTE[0])]:
        g = B[(d, b)]['gaps'][:30]
        ax.plot(np.arange(1, len(g) + 1), g, marker='o', ms=3, color=color, label=f'to {G(d)} memory ({"local" if d == 0 else "remote"})')
    ax.set_xlabel('copy number in the burst'); ax.set_ylim(0, None)
    ax.set_title(f'({"a" if b == 14464 else "b"}) copies of {kb(b)}')
axs[0].set_ylabel('time between this copy instruction\nand the previous one (ns)'); viz.legend_below(axs[0], ncol=1)
fig_t4 = viz.to_svg(f)

# =====================================================================================================
# Test 5: many warps, many SMs
# =====================================================================================================
c_warps = sorted([r for r in conc if r['blocks'] == 1 and r['mode'] == 0 and r['dst'] == 1], key=lambda r: r['warps'])
seen = set(); c_warps = [r for r in c_warps if not (r['warps'] in seen or seen.add(r['warps']))]
c_sms = {k: sorted([r for r in conc if r['warps'] == 15 and r['mode'] == m and r['dst'] == d], key=lambda r: r['blocks'])
         for k, (m, d) in {'remote': (0, 1), 'remote_fence': (2, 1), 'local': (0, 0)}.items()}
for k in c_sms:
    seen = set(); c_sms[k] = [r for r in c_sms[k] if not (r['blocks'] in seen or seen.add(r['blocks']))]
f, axs = viz.fig(9.4, 3.4, ncols=2)
ax = axs[0]
ax.plot([r['warps'] for r in c_warps], [r['delivered_gbs'] for r in c_warps], marker='o', color=PALETTE[0])
for r in c_warps:
    ax.annotate(f'{r["delivered_gbs"]:.0f}', (r['warps'], r['delivered_gbs']), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=8)
ax.set_ylim(0, 80); ax.set_xticks([r['warps'] for r in c_warps]); ax.set_xlabel('warps on one SM'); ax.set_ylabel('GB/s sent to the destination')
ax.set_title(f'(a) One SM, destination {G(1)}')
ax = axs[1]
for k, color, lab in [('local', PALETTE[2], f'to {G(0)} memory (local), wait_group 0'), ('remote', PALETTE[0], f'to {G(1)} memory, wait_group 0'),
                      ('remote_fence', PALETTE[1], f'to {G(1)} memory, wait_group 0 + fence.sys')]:
    s = c_sms[k]
    ax.plot([r['blocks'] for r in s], [r['delivered_gbs'] for r in s], marker='o', color=color, label=lab)
ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xlabel('SMs (15 warps each)'); ax.set_ylabel('GB/s'); ax.set_title('(b) Many SMs')
viz.legend_below(ax, ncol=1)
fig_t5 = viz.to_svg(f)
t5_rows = [[f'1 SM × {r["warps"]} warps', f'{G(1)}', 'wait_group 0', f'{r["delivered_gbs"]:.1f}', f'{r["p50"]:.0f}', f'{r["p99"]:.0f}'] for r in c_warps]
for k, dn, wn in [('remote', G(1), 'wait_group 0'), ('remote_fence', G(1), 'wait_group 0 + fence.acq_rel.sys'), ('local', G(0) + ' (local)', 'wait_group 0')]:
    for r in c_sms[k]:
        if r['blocks'] == 1 and k == 'remote': continue
        t5_rows.append([f'{r["blocks"]} SMs × 15 warps', dn, wn, f'{r["delivered_gbs"]:.1f}', f'{r["p50"]:.0f}', f'{r["p99"]:.0f}'])
one_sm = statistics.median([r['delivered_gbs'] for r in c_warps])
sat = max(r['delivered_gbs'] for r in c_sms['remote'])

# =====================================================================================================
# Test 6: ping-pong
# =====================================================================================================
pp = R['pingpong']; nd = R['meta']['num_devices']
off = {(p['a'], p['b']): p['offset_b_minus_a_median'] for p in pp}
tri = [abs(off[(a, b)] + off[(b, c)] - off[(a, c)]) for a in range(nd) for b in range(nd) for c in range(nd)
       if len({a, b, c}) == 3 and (a, b) in off and (b, c) in off and (a, c) in off]
pp_rows = [[f'{G(p["a"])} → {G(p["b"])} → {G(p["a"])}', f'{p["rtt_p10"]:.0f}', f'{p["rtt_p50"]:.0f}', f'{p["rtt_p99"]:.0f}',
            f'{p["offset_b_minus_a_median"] / 1e6:+.3f} ms', f'{p["offset_std"]:.0f}'] for p in pp if p['a'] < p['b']]
rtt_lo = min(p['rtt_p50'] for p in pp); rtt_hi = max(p['rtt_p50'] for p in pp)

# =====================================================================================================
# Test 2: visibility
# =====================================================================================================
VNAME = {0: 'wait_group 0', 1: 'wait_group.read 0', 2: 'wait_group 0 + fence.acq_rel.sys'}
vis_rows = [[f'<code>{VNAME[v["mode"]]}</code>', kb(v['bytes']), f'{v["rounds_with_stale"]} / {v["rounds"]}', f'{v["max_stale_chunks"]} / {v["chunks"]}'] for v in R['visibility']]
stale_wait = sum(v['rounds_with_stale'] for v in R['visibility'] if v['mode'] == 0)
rounds_wait = sum(v['rounds'] for v in R['visibility'] if v['mode'] == 0)
stale_fence = sum(v['rounds_with_stale'] for v in R['visibility'] if v['mode'] == 2)
rounds_fence = sum(v['rounds'] for v in R['visibility'] if v['mode'] == 2)
stale_read = sum(v['rounds_with_stale'] for v in R['visibility'] if v['mode'] == 1)

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
bg_svg = f'''<svg viewBox="0 0 880 330" role="img" aria-label="Where a bulk copy goes: from shared memory through the SM's TMA unit either into the same GPU's memory or over NVLink into another GPU's memory. Point A: the last byte has left the TMA unit. Point B: the last byte is in the other GPU's memory.">
<defs><marker id="bga" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-acc"/></marker></defs>
<rect x="15" y="15" width="470" height="250" rx="10" class="ln-mut"/><text x="30" y="38" class="head">{G(0)} (sender)</text>
<rect x="35" y="55" width="270" height="150" rx="8" class="box"/><text x="45" y="75" class="head">one SM</text>
<rect x="50" y="88" width="110" height="44" rx="6" class="box-acc"/><text x="105" y="106" text-anchor="middle">thread</text><text x="105" y="122" text-anchor="middle" class="small">runs the instructions</text>
<rect x="50" y="146" width="110" height="44" rx="6" class="box"/><text x="105" y="164" text-anchor="middle">shared memory</text><text x="105" y="180" text-anchor="middle" class="small">the bytes to copy</text>
<rect x="185" y="118" width="105" height="56" rx="6" class="box-type"/><text x="237" y="140" text-anchor="middle">TMA unit</text><text x="237" y="156" text-anchor="middle" class="small">does the copy</text><text x="237" y="168" text-anchor="middle" class="small">in the background</text>
<path d="M160 168 L183 158" class="ln-acc" marker-end="url(#bga)"/>
<rect x="335" y="200" width="135" height="50" rx="6" class="box"/><text x="402" y="221" text-anchor="middle">{G(0)} memory</text><text x="402" y="238" text-anchor="middle" class="small">"local" destination</text>
<path d="M290 160 C330 175 360 185 380 198" class="ln-acc" marker-end="url(#bga)"/>
<path d="M290 140 L520 140" class="ln-acc" marker-end="url(#bga)"/>
<circle cx="318" cy="140" r="7" class="fill-ok"/><text x="318" y="122" text-anchor="middle" class="head">A</text>
<rect x="520" y="115" width="130" height="50" rx="6" class="box-warn"/><text x="585" y="136" text-anchor="middle">NVLink + switch</text><text x="585" y="152" text-anchor="middle" class="small">between GPUs</text>
<path d="M650 140 L700 140" class="ln-acc" marker-end="url(#bga)"/>
<rect x="700" y="15" width="165" height="250" rx="10" class="ln-mut"/><text x="715" y="38" class="head">{G(1)} (receiver)</text>
<rect x="710" y="115" width="145" height="50" rx="6" class="box"/><text x="782" y="136" text-anchor="middle">{G(1)} memory</text><text x="782" y="152" text-anchor="middle" class="small">"remote" destination</text>
<circle cx="782" cy="185" r="7" class="fill-bad"/><text x="800" y="190" class="head">B</text>
<text x="30" y="292" class="small">A = the last byte has left {G(0)}'s TMA unit.   B = the last byte is in {G(1)}'s memory, where threads on {G(1)} can read it.</text>
<text x="30" y="312" class="small">The thread on {G(0)} cannot look into {G(1)}'s memory. To know that B has happened, a reply must travel back from {G(1)}.</text>
</svg>'''

t1_steps_svg = f'''<svg viewBox="0 0 880 210" role="img" aria-label="Test 1 steps: read clock, start the copy, commit, wait_group 0, read clock; the result is the difference of the two clock readings">
<defs><marker id="t1a" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="26" class="head">What one thread on {G(0)} does, 2,000 times in a row</text>
<g>
<rect x="20" y="44" width="130" height="54" rx="6" class="box-ok"/><text x="85" y="66" text-anchor="middle">1. read clock</text><text x="85" y="84" text-anchor="middle" class="mono">t0</text>
<rect x="170" y="44" width="170" height="54" rx="6" class="box-acc"/><text x="255" y="66" text-anchor="middle">2. start the copy</text><text x="255" y="84" text-anchor="middle" class="mono">cp.async.bulk N bytes</text>
<rect x="360" y="44" width="140" height="54" rx="6" class="box"/><text x="430" y="66" text-anchor="middle">3. close the batch</text><text x="430" y="84" text-anchor="middle" class="mono">commit_group</text>
<rect x="520" y="44" width="170" height="54" rx="6" class="box-warn"/><text x="605" y="66" text-anchor="middle">4. wait until "complete"</text><text x="605" y="84" text-anchor="middle" class="mono">wait_group 0</text>
<rect x="710" y="44" width="150" height="54" rx="6" class="box-ok"/><text x="785" y="66" text-anchor="middle">5. read clock</text><text x="785" y="84" text-anchor="middle" class="mono">t1</text>
</g>
<path d="M150 71 L168 71 M340 71 L358 71 M500 71 L518 71 M690 71 L708 71" class="ln-mut" marker-end="url(#t1a)"/>
<path d="M85 112 L785 112" class="ln"/><path d="M85 106 L85 118 M785 106 L785 118" class="ln"/>
<text x="435" y="132" text-anchor="middle">one result = t1 − t0</text>
<text x="20" y="162" class="small">Each repeat copies to a new address (the destination moves forward by N bytes each time inside a 256 MB buffer).</text>
<text x="20" y="180" class="small">The first 200 repeats are dropped (warm-up). From the other 1,800 results we report the median (p50) and the 99th percentile (p99).</text>
<text x="20" y="198" class="small">The whole run is done twice, changing only the destination buffer: once in {G(0)}'s own memory, once in {G(1)}'s memory.</text>
</svg>'''

predict_svg = '''<svg viewBox="0 0 880 260" role="img" aria-label="Two predictions for the remote minus local time as a function of copy size: if wait_group waited for a reply from the other GPU, the gap would be at least the reply time even for the smallest copy; if wait_group returns when the bytes have left the sender, the gap is zero for small copies and grows only for large ones">
<text x="20" y="20" class="head">Prediction 1: wait_group waits for B</text><text x="20" y="36" class="small">(it needs a reply from the other GPU)</text>
<text x="460" y="20" class="head">Prediction 2: wait_group waits only for A</text><text x="460" y="36" class="small">(the bytes have left the sender)</text>
<g transform="translate(40,50)">
<path d="M0 0 L0 150 L380 150" class="ln"/><text x="-8" y="10" class="small" text-anchor="end">gap</text><text x="380" y="168" class="small" text-anchor="end">copy size →</text>
<path d="M0 90 L230 90 C300 90 330 60 370 20" class="ln-warn"/>
<path d="M10 150 L10 90" class="ln-mut"/><text x="16" y="124" class="small">reply time: &gt; 0</text><text x="16" y="138" class="small">even for 16 B</text>
<text x="40" y="80" class="small">the gap never goes down to 0</text>
</g>
<g transform="translate(480,50)">
<path d="M0 0 L0 150 L380 150" class="ln"/><text x="-8" y="10" class="small" text-anchor="end">gap</text><text x="380" y="168" class="small" text-anchor="end">copy size →</text>
<path d="M0 150 L220 150 C290 150 320 110 370 50" class="ln-acc"/>
<text x="20" y="140" class="small">0 for small copies</text>
<text x="20" y="40" class="small">grows for large copies only if the path</text><text x="20" y="54" class="small">to the other GPU takes bytes more slowly</text>
</g>
<text x="20" y="250" class="small">"gap" = (time to the other GPU) − (time to own memory), for the same copy size. The measured gap is in Figure 3(b).</text>
</svg>'''

vis_svg = f'''<svg viewBox="0 0 880 330" role="img" aria-label="Test 2: the sender copies data then writes a flag; the receiver waits for the flag then reads the data and counts pieces that are still old">
<defs><marker id="pa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="28" class="head">Sender: one thread on {G(0)}</text><text x="20" y="196" class="head">Receiver: one warp on {G(1)}</text>
<line x1="20" y1="60" x2="860" y2="60" class="ln-mut"/><line x1="20" y1="228" x2="860" y2="228" class="ln-mut"/>
<rect x="20" y="40" width="190" height="40" rx="6" class="box-acc"/><text x="115" y="58" text-anchor="middle">1. copy the data</text><text x="115" y="74" text-anchor="middle" class="small">every byte = round number i</text>
<rect x="225" y="40" width="160" height="40" rx="6" class="box-warn"/><text x="305" y="58" text-anchor="middle">2. one wait variant</text><text x="305" y="74" text-anchor="middle" class="small">(three are compared)</text>
<rect x="400" y="40" width="160" height="40" rx="6" class="box-acc"/><text x="480" y="58" text-anchor="middle">3. write the flag = i</text><text x="480" y="74" text-anchor="middle" class="small">4 bytes in {G(1)} memory</text>
<rect x="690" y="40" width="170" height="40" rx="6" class="box"/><text x="775" y="58" text-anchor="middle">7. wait for the reply</text><text x="775" y="74" text-anchor="middle" class="small">then next round i+1</text>
<rect x="400" y="208" width="160" height="40" rx="6" class="box"/><text x="480" y="226" text-anchor="middle">4. wait until flag = i</text><text x="480" y="242" text-anchor="middle" class="small">read it in a loop</text>
<rect x="575" y="208" width="150" height="40" rx="6" class="box-bad"/><text x="650" y="226" text-anchor="middle">5. read the data</text><text x="650" y="242" text-anchor="middle" class="small">count pieces ≠ i</text>
<rect x="740" y="208" width="120" height="40" rx="6" class="box"/><text x="800" y="226" text-anchor="middle">6. send reply</text><text x="800" y="242" text-anchor="middle" class="small">"round i done"</text>
<path d="M480 80 L480 206" class="ln-mut" marker-end="url(#pa)"/><text x="488" y="140" class="small">flag travels to {G(1)}</text>
<path d="M115 80 C115 170 600 150 640 206" class="ln-bad" marker-end="url(#pa)"/><text x="260" y="166" class="small">data travels to {G(1)}:</text><text x="260" y="180" class="small">does it always arrive before the flag?</text>
<path d="M800 208 L790 82" class="ln-mut" marker-end="url(#pa)"/>
<text x="20" y="280" class="small">A "piece" is 16 bytes. The receiver checks the first 4 bytes of each piece. A piece that does not hold i is "stale": it still holds the previous round's data.</text>
<text x="20" y="298" class="small">If the wait in step 2 really means "the data is in {G(1)}'s memory", step 5 can never find a stale piece.</text>
<text x="20" y="316" class="small">2,000 rounds for each wait variant and each data size (4 KB, 14,464 B, 64 KB).</text>
</svg>'''

pp_svg = f'''<svg viewBox="0 0 880 230" role="img" aria-label="Ping-pong: GPU a writes a counter into GPU b's memory, B sees it and writes back into A's memory, A sees it; A's two clock readings give the round trip">
<defs><marker id="ppa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<path d="M220 22 L650 22" class="ln"/><path d="M220 16 L220 28 M650 16 L650 28" class="ln"/><text x="435" y="16" text-anchor="middle" class="small">one round trip (measured on a's clock)</text>
<text x="20" y="64" class="head">GPU a (one thread)</text><text x="20" y="174" class="head">GPU b (one thread)</text>
<line x1="170" y1="60" x2="860" y2="60" class="ln-mut"/><line x1="170" y1="170" x2="860" y2="170" class="ln-mut"/>
<circle cx="220" cy="60" r="6" class="fill-ok"/><text x="232" y="48" class="small">read clock, write k into b</text>
<path d="M226 64 L420 164" class="ln-acc" marker-end="url(#ppa)"/>
<circle cx="430" cy="170" r="6" class="fill-warn"/><text x="430" y="194" text-anchor="middle" class="small">b's loop sees k (read clock)</text>
<path d="M440 164 L640 66" class="ln-acc" marker-end="url(#ppa)"/><text x="560" y="128" class="small">b writes k into a</text>
<circle cx="650" cy="60" r="6" class="fill-ok"/><text x="662" y="48" class="small">a's loop sees k, read clock</text>
<text x="20" y="220" class="small">Each side waits by reading its own memory word again and again until the new value appears. 10,000 rounds per pair; the first 200 are dropped.</text>
</svg>'''


# ---------- source-code pointers (line numbers resolved when the report is built) ----------
E1D = 'experiments/observability-exploration/h100x4/E1-bulk-store-completion/'
S = lambda f, pat, lab='': report.src(E1D + f, pat, lab)
DE = 'deep_ep/include/deep_ep/'
SRC = {
 'setup': report.source_box([
    ('build the kernels', S('e1_run.py', 'ext = load(')),
    ('enable peer access between every pair', S('e1_run.py', 'ext.enable_peer(a, b)')),
    ('convert cycles to ns, compute p50/p99 (first 200 repeats dropped)', S('e1_run.py', 'def summarize(')),
    ('write all results', S('e1_run.py', 'json.dump(results')),
    ('build this page', S('e1_analyze.py', 'html = report.page(')),
 ]),
 't1': report.source_box([
    ('the kernel (one warp per slot; lane 0 copies)', S('e1_bulk.cu', 'bulk_latency_kernel(')),
    ('first clock reading', S('e1_bulk.cu', 'const uint64_t t0 = cyc(), g0 = gtimer();')),
    ('the copy and the wait', S('e1_bulk.cu', 'bulk_store(dst, src, bytes);') + ', ' + S('e1_bulk.cu', 'if (mode == 1 || mode == 3) bulk_wait_read(); else bulk_wait_all();')),
    ('second clock reading and result', S('e1_bulk.cu', 'const uint64_t t1 = cyc(), g1 = gtimer();')),
    ('host wrapper that launches it', S('e1_bulk.cu', 'std::vector<torch::Tensor> bulk_latency(')),
    ('loop over destinations, variants and sizes', S('e1_run.py', '# ---- A. single-warp latency')),
    ('table and Figure 3', S('e1_analyze.py', '# Test 1: wait_group')),
 ]),
 't2': report.source_box([
    ('sender: copy, wait variant, flag, wait for reply', S('e1_bulk.cu', 'void visibility_sender(')),
    ('receiver: wait for flag, count old pieces, reply', S('e1_bulk.cu', 'void visibility_receiver(') + ', count at ' + S('e1_bulk.cu', 'stale += (vx != i)')),
    ('host wrapper', S('e1_bulk.cu', 'torch::Tensor visibility(')),
    ('loop over variants and sizes', S('e1_run.py', '# ---- E. visibility')),
    ('table', S('e1_analyze.py', '# Test 2: visibility')),
 ]),
 't3': report.source_box([
    ('the fences after the wait (same kernel as Test 1)', S('e1_bulk.cu', 'if (mode == 2 || mode == 3) fence_sys();') + ', ' + S('e1_bulk.cu', 'if (mode == 5) fence_gpu();')),
    ('the plain-store variant (32 lanes + system fence)', S('e1_bulk.cu', 'if (mode == 4) {')),
    ('the fence instructions', S('e1_bulk.cu', 'void fence_sys()') + ', ' + S('e1_bulk.cu', 'void fence_gpu()')),
    ('loop (same as Test 1)', S('e1_run.py', '# ---- A. single-warp latency')),
    ('table and Figure 6', S('e1_analyze.py', '# Test 3: fences')),
 ]),
 't4': report.source_box([
    ('the kernel: 512 copies, clock after each', S('e1_bulk.cu', 'issue_rate_kernel(') + ', clock at ' + S('e1_bulk.cu', 'issue_cyc[i] = cyc() - t0;')),
    ('loop over sizes, destinations, repeats', S('e1_run.py', '# ---- C. issue without waiting')),
    ('blocking point, gap once blocked, estimate of unsent copies', S('e1_analyze.py', 'def burst(')),
 ]),
 't5': report.source_box([
    ('kernel (same as Test 1, more warps and blocks)', S('e1_bulk.cu', 'bulk_latency_kernel(')),
    ('part (a) and (b) loops', S('e1_run.py', '# ---- B. concurrency') + ', ' + S('e1_run.py', 'for (dst_, mode_) in')),
    ('sending rate = bytes / elapsed', S('e1_run.py', "delivered = warps * iters * 14464 / s['elapsed_ns']")),
    ('table and Figure 8', S('e1_analyze.py', '# Test 5: many warps')),
 ]),
 't6': report.source_box([
    ('the kernel (one thread per side)', S('e1_bulk.cu', 'void pingpong_kernel(')),
    ('loop over pairs; round trip and clock offset', S('e1_run.py', '# ---- D. ping-pong') + ', offset at ' + S('e1_run.py', 'off = (((rb[:, 0]')),
    ('table and triangle check', S('e1_analyze.py', '# Test 6: ping-pong')),
 ]),
 'deepep': report.source_box([
    ('dispatch: bulk copy of a token, then wait', report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_1d(dst_ptr') + ', ' + report.src(DE + 'impls/ep/dispatch.cuh', 'ptx::tma_store_wait<1>();')),
    ('wait_group wrappers', report.src(DE + 'common/ptx.cuh', 'void tma_store_wait()') + ', ' + report.src(DE + 'common/ptx.cuh', 'void tma_store_wait_read()')),
    ('closing barrier: flush copies, then release write', report.src(DE + 'comm/barrier.cuh', 'ptx::tma_store_wait();') + ', ' + report.src(DE + 'comm/barrier.cuh', 'ptx::red_add_rel_sys(dst_ptr')),
 ]),
}
# =====================================================================================================
# Text
# =====================================================================================================
b14 = 14464
fa = fence_add
x14l, x14r, x64l, x64r = B[(0, 14464)], B[(1, 14464)], B[(0, 65536)], B[(1, 65536)]
body = f'''
<div class="callout"><b>How to read this report.</b> E1 is not one experiment. It is <b>six small, separate tests</b>. Each test has its own section with the same five parts: the question, the exact steps, what one number means, the results, and the conclusion. A test's section uses only that test's numbers. Section 9 is the only place where results from different tests are put together, and there every number is repeated with the name of the test it comes from.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · copy time, local vs remote</td><td>Does <code>wait_group</code> wait until the data has arrived at the other GPU?</td><td>No. It returns when the bytes have left the sender.</td></tr>
<tr><td>2 · flag before data</td><td>If the sender writes a flag right after <code>wait_group</code>, can the receiver see the flag but still read old data?</td><td>Yes, in {stale_wait} of {rounds_wait:,} rounds. With a system fence before the flag: {stale_fence} of {rounds_fence:,}.</td></tr>
<tr><td>3 · cost of a fence</td><td>How long does a fence after the copy take, and does it depend on where the data went?</td><td>A system fence adds about 1.6 µs, the same for own memory and for the other GPU.</td></tr>
<tr><td>4 · burst without waiting</td><td>How fast does one SM send, and when does the copy instruction itself start to block?</td><td>About {14464 / x14r['steady']:.0f} GB/s to another GPU, {14464 / x14l['steady']:.0f} GB/s to own memory. The instruction blocks after a few copies are in flight.</td></tr>
<tr><td>5 · many warps, many SMs</td><td>How does the sending rate grow with more warps and more SMs?</td><td>More warps on one SM: no gain ({one_sm:.0f} GB/s). More SMs: linear up to about {sat:.0f} GB/s into one other GPU.</td></tr>
<tr><td>6 · ping-pong</td><td>How long does a flag take to go to another GPU and back, through software? How far apart are the GPUs' clocks?</td><td>{rtt_lo:.0f}–{rtt_hi:.0f} ns round trip. Clock offsets are large but stable; they can be corrected.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>SM.</b> A GPU has 132 SMs ("streaming multiprocessors"). Each SM runs groups of 32 threads called <b>warps</b>. Each SM has a small fast memory called <b>shared memory</b>.</p>
<p><b>Bulk copy.</b> The instruction <code>cp.async.bulk</code> copies a block of bytes from shared memory to an address in GPU memory. The address can be in the same GPU's memory ("local") or, through a peer pointer, in another GPU's memory ("remote"); remote bytes travel over NVLink. The instruction does not do the copy itself. It hands the job to the SM's <b>TMA unit</b> (Tensor Memory Accelerator; PTX calls it the "async proxy") and returns at once. The thread can go on with other work while the copy runs.</p>
<p><b>TMA is not the copy engine.</b> A GPU has three ways to move bytes to another GPU. (1) <b>Thread stores</b>: each thread writes its own few bytes with an ordinary store instruction (<code>st</code>); DeepEP uses these for the token counts. (2) <b>TMA</b>: one thread starts a bulk copy that a unit inside its SM carries out; DeepEP uses this for the tokens. (3) <b>Copy engines</b>: DMA engines outside the SMs, used by <code>cudaMemcpy</code>; they need no SM at all. E1 measures only (2) and, in Test 3, a little of (1). Its results do not describe (3).</p>
<p><b><code>wait_group</code>.</b> Because the copy runs in the background, the thread needs a way to wait for it. <code>cp.async.bulk.commit_group</code> closes a batch of copies. <code>cp.async.bulk.wait_group 0</code> blocks the thread until every batch is "complete". The variant <code>wait_group.read 0</code> only waits until the TMA unit has finished <i>reading</i> shared memory, so that the thread can overwrite it.</p>
<p><b>Flag.</b> A small word (4 bytes here) that the sender writes into the receiver's memory <i>after</i> the data. It means "the data is ready, you can read it". The receiver reads the flag in a loop until it changes, then reads the data.</p>
<p><b>Fence.</b> An instruction that puts an order on one thread's memory writes. <code>fence.acq_rel.gpu</code>: every write this thread made before the fence becomes visible to all threads on the same GPU before any write after the fence. <code>fence.acq_rel.sys</code>: the same, but for all threads in the whole system (other GPUs and the CPU). A fence does not wait for other threads. It only holds back this thread's later writes.</p>
<p><b>The question of E1.</b> DeepEP sends every token with a bulk copy and then calls <code>wait_group</code> (source pointers in section 10). Later experiments measure how long these waits take. To understand those measurements we must first know what "complete" means when the destination is another GPU. There are two candidates, A and B in Figure 1.</p>
{report.figure(bg_svg, f'Figure 1. The path of a bulk copy. Point A: the last byte has left the sender’s TMA unit. Point B: the last byte is in {G(1)}’s memory. If wait_group returned at B, the sender would know that the data has arrived. If it returns at A, the data may still be on its way.')}

<h2>2. Setup shared by all six tests</h2>
{SRC['setup']}
<ul>
<li><b>Hardware.</b> {nd} × {R['meta']['device']}, host GPUs {R['meta']['cuda_visible']}, connected by NVLink through NVSwitch. In this report the GPUs are named by their host numbers ({', '.join(G(i) for i in range(nd))}). The sender is always {G(0)}.</li>
<li><b>Code.</b> All tests are small CUDA kernels in <code>e1_bulk.cu</code>, not DeepEP itself. One Python process (<code>e1_run.py</code>) builds them with <code>torch.utils.cpp_extension</code> and launches them on all four GPUs. Peer access is switched on between every pair, so a kernel on one GPU can write into another GPU's memory through a plain pointer, as DeepEP does.</li>
<li><b>Clocks.</b> Tests 1, 3, 4 and 5 read the SM's cycle counter (<code>%clock64</code>) and convert cycles to ns with the clock rate measured in the same run (about 1.98 GHz). Tests 2 and 6 read the GPU's nanosecond timer (<code>%globaltimer</code>), which moves in steps of 32 ns.</li>
<li><b>Results file.</b> Everything goes to <code>results/e1_results.json</code>. This page is generated from it by <code>e1_analyze.py</code>. The run took place at {R['meta']['time']}.</li>
</ul>

<h2>3. Test 1 · Does <code>wait_group</code> wait until the data has arrived at the other GPU?</h2>
{SRC['t1']}
<h3>Steps</h3>
{report.figure(t1_steps_svg, 'Figure 2. Test 1. One thread repeats five steps 2,000 times. The time between the two clock readings includes the copy and the wait.')}
<ol>
<li>Choose a copy size N: 16 B, 64 B, 256 B, 1 KB, 4 KB, 14,464 B (one DeepEP token), 32 KB or 64 KB.</li>
<li>Run Figure 2 with the destination in {G(0)}'s own memory. Record the median and the 99th percentile.</li>
<li>Run Figure 2 again with the destination in {G(1)}'s memory, then in {G(2)}'s and {G(3)}'s.</li>
<li>Compute <b>gap = (median to the other GPU) − (median to own memory)</b> for each size.</li>
</ol>
<h3>What one number means</h3>
<p>"144 ns" means: from the moment the thread started the copy until <code>wait_group 0</code> let the thread continue, 144 ns passed (median of 1,800 repeats).</p>
<h3>Results</h3>
{report.table(['copy size', f'local p50 (ns)', 'local p99', f'{G(1)} p50 (ns)', f'{G(1)} p99', f'{G(2)} / {G(3)} p50', 'gap (ns)'], t1_rows, num_cols=(1, 2, 3, 4, 5, 6))}
{report.figure(fig_t1, f'Figure 3. (a) Median time for one copy plus wait_group 0, against the copy size. The two lines lie on top of each other up to 14 KB. (b) The gap: the extra time when the destination is {G(1)} instead of {G(0)}’s own memory.')}
<p><b>Is the gap just noise?</b> No. In every row the median and the 99th percentile are equal, or nearly equal. The 1,800 repeats hardly vary at all, so even a 5 ns gap is real. It is simply very small.</p>
<h3>Reasoning</h3>
<p>Two different things could make the remote copy slower. They give different shapes in Figure 3(b), as Figure 4 shows.</p>
<ol>
<li><b>Waiting for a reply (Prediction 1).</b> If <code>wait_group</code> returned only at point B, {G(0)} would have to receive a message back from {G(1)}. That message needs time to travel back over NVLink, and this time does not shrink for a small copy. So the gap would be above zero for <i>every</i> size, including 16 B.</li>
<li><b>Sending more slowly (Prediction 2).</b> If <code>wait_group</code> returns at point A, the remote case is slower only when the path toward {G(1)} accepts bytes more slowly than the path to own memory. A 16-byte copy leaves almost at once on either path, so the gap is zero. A 64 KB copy takes long to push out, so a small difference in speed adds up.</li>
</ol>
{report.figure(predict_svg, 'Figure 4. The two predictions, drawn as shapes. Prediction 1 never reaches zero. Prediction 2 is zero for small copies.')}
<p>The measured gap is <b>0 ns for 16 B, 64 B, 256 B, 1 KB and 4 KB</b>, then {gap[SIZES.index(14464)]:.0f} ns at 14,464 B, {gap[SIZES.index(32768)]:.0f} ns at 32 KB and {gap[SIZES.index(65536)]:.0f} ns at 64 KB. That is the shape of Prediction 2. The 64 KB gap does not contradict this: it is the "sending more slowly" part, which appears only for large copies. {G(2)} and {G(3)} give exactly the same times as {G(1)}.</p>
<div class="finding"><b>Conclusion of Test 1.</b> <code>wait_group 0</code> returns when the bytes have left the sender (point A). It does not wait for any reply from the receiving GPU (point B). For large copies its duration depends on how fast the path toward the destination takes bytes.</div>
<div class="warnbox"><b>What Test 1 alone cannot show.</b> The argument needs the reply time in Prediction 1 to be clearly larger than 0–5 ns. A message across two NVLink links and a switch cannot plausibly take 0 ns, but Test 1 does not measure that time. The ping-pong of Test 6 is not a proper measure of it either, because it includes software loops on both sides. A planned follow-up times a single read from {G(1)}'s memory, a pure hardware round trip, to give a measured minimum.</div>

<h2>4. Test 2 · Can the receiver see the flag but still read old data?</h2>
{SRC['t2']}
<p>Test 1 used timing. Test 2 checks behaviour directly: it tests whether the data is really there when the receiver is told it is.</p>
<h3>Steps</h3>
{report.figure(vis_svg, 'Figure 5. Test 2. One round of the flag-after-data pattern. The receiver counts how many 16-byte pieces of the data are still from the previous round when it has already seen the new flag.')}
<ol>
<li>Before each round, the sender fills its shared memory with the round number i.</li>
<li>The sender copies it to {G(1)}'s memory with <code>cp.async.bulk</code>, then runs one wait variant:
<ul><li><code>wait_group 0</code>;</li><li><code>wait_group.read 0</code>;</li><li><code>wait_group 0</code> followed by <code>fence.acq_rel.sys</code>.</li></ul></li>
<li>The sender writes the flag = i into {G(1)}'s memory.</li>
<li>The receiver reads the flag in a loop until it equals i.</li>
<li>It then reads every 16-byte piece of the data and counts the pieces that do not hold i.</li>
<li>The receiver replies, and the sender waits for the reply before starting round i+1. So two rounds never overlap.</li>
</ol>
<h3>What one number means</h3>
<p>"{R['visibility'][0]['rounds_with_stale']} / 2000" means: in that many of the 2,000 rounds, at least one piece was still old when the flag was already new. "Max stale pieces 240 / 256" means: in the worst round, 240 of the 256 pieces were old.</p>
<h3>Results</h3>
{report.table(['wait variant before the flag', 'data size', 'rounds with old data', 'max old pieces in one round'], vis_rows, num_cols=(1, 2, 3))}
<h3>Reasoning</h3>
<ol>
<li>If <code>wait_group 0</code> meant "the data is in {G(1)}'s memory", the flag, written after it, could never arrive before the data. Then no round could show old data.</li>
<li>With <code>wait_group 0</code>, {stale_wait} of {rounds_wait:,} rounds showed old data. So <code>wait_group 0</code> does not mean that.</li>
<li>With <code>fence.acq_rel.sys</code> between the wait and the flag, 0 of {rounds_fence:,} rounds showed old data. This agrees with the rules of the PTX memory model: after a system fence, the earlier writes are visible to any thread that sees a later write.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> The pattern "copy, <code>wait_group 0</code>, write flag" is not safe between GPUs: the flag can arrive first. A system fence (or a flag write with "release" meaning, which DeepEP uses in its barrier) is needed between the data and the flag.</div>
<div class="warnbox"><b>A one-way test, and one result we cannot explain.</b> Finding old data proves that a variant is <i>not</i> safe. Finding no old data proves nothing, because whether the race shows up depends on timing. Two rows show this. <code>wait_group 0</code> with 64 KB had 0 bad rounds. <code>wait_group.read 0</code> had {stale_read} bad rounds at every size, although it is a <i>weaker</i> wait than <code>wait_group 0</code> and cannot be safer. We do not know why these rows show no old data. The safety of the fence variant comes from the memory-model rules, not from its zero count.</div>

<h2>5. Test 3 · How long does a fence after the copy take?</h2>
{SRC['t3']}
<h3>Steps</h3>
<p>The same as Test 1 (Figure 2), with one change: step 4 is followed by a fence before the second clock reading. Three variants are timed: no fence, <code>fence.acq_rel.gpu</code>, and <code>fence.acq_rel.sys</code>. As in Test 1, the destination is either {G(0)}'s own memory or {G(1)}'s memory.</p>
<h3>What one number means</h3>
<p>"1777 ns" means: from the start of the copy until the fence let the thread continue, 1,777 ns passed (median of 1,800 repeats).</p>
<h3>Results</h3>
{report.table(['copy size', 'instructions after the copy', f'to own memory (ns)', f'to {G(1)} (ns)', 'remote − local'], t3_rows, num_cols=(2, 3, 4))}
{report.figure(fig_t3, 'Figure 6. Median time for a copy followed by each variant. (a) A 16-byte copy. (b) A 64 KB copy. Green: destination in own memory. Blue: destination in the other GPU.')}
<h3>Reasoning</h3>
<ol>
<li>Look at the system fence with a 16-byte copy. It takes {p50(2, 0, 16):.0f} ns to own memory and {p50(2, 1, 16):.0f} ns to {G(1)}. The two are equal, so the system fence does not take longer because data went to another GPU.</li>
<li>What the system fence adds on top of <code>wait_group 0</code>: {fa[(16, 0)]:.0f} ns (16 B, own memory), {fa[(16, 1)]:.0f} ns (16 B, {G(1)}), {fa[(65536, 0)]:.0f} ns (64 KB, own memory), {fa[(65536, 1)]:.0f} ns (64 KB, {G(1)}). It is about the same fixed amount in all four cases.</li>
<li>The GPU-scope fence adds about 340 ns for own memory and about 400 ns for {G(1)}.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> A system fence costs about 1.6 µs. It costs this even when the data stayed in the GPU's own memory. So the fence's duration is a fixed price for making writes visible system-wide. It is <i>not</i> a measurement of the trip to the other GPU, and comparing it with <code>wait_group</code> says nothing about where <code>wait_group</code> returns. (The earlier version of this report made that comparison; it was wrong.) We do not know what the hardware does during these 1.6 µs.</div>
<p class="small">Also measured, for reference: 32 lanes each writing 16-byte words with ordinary store instructions (<code>st.relaxed.sys</code>, the way DeepEP writes its token counts) followed by a system fence: {p50(4, 1, 16):.0f} ns for 16 B, {p50(4, 1, b14):.0f} ns for 14,464 B, {p50(4, 1, 65536):.0f} ns for 64 KB to {G(1)}.</p>

<h2>6. Test 4 · How fast does one SM send, and when does the copy instruction block?</h2>
{SRC['t4']}
<h3>Steps</h3>
<ol>
<li>One thread on {G(0)} starts 512 copies of the same size, one after the other, with <b>no wait between them</b>.</li>
<li>After each <code>cp.async.bulk</code> instruction it reads the clock. This gives the time each copy instruction <i>returned</i>.</li>
<li>After the 512th copy it runs <code>wait_group 0</code> and reads the clock again ("all done").</li>
<li>Sizes: 1 KB, 14,464 B, 64 KB. Destinations: own memory, {G(1)}'s memory. Each case is repeated 3 times (the repeats agree; the median repeat is shown).</li>
</ol>
<h3>What one number means</h3>
<p>The "time between copy instructions" for copy k is the clock after copy k minus the clock after copy k−1. If the TMA unit has room, the instruction returns quickly, about 110 ns. If the TMA unit is full, the instruction itself <b>blocks</b> until an earlier copy has been sent out. Then the gap equals the time the engine needs to send one copy.</p>
<h3>Results</h3>
{report.table(['copy size', 'destination', 'gap while not blocked (ns)', 'first copy that blocks', 'gap once blocked (ns)', 'sending rate = size / gap (GB/s)', 'all 512 done (µs)'], t4_rows, num_cols=(2, 4, 5, 6))}
{report.figure(fig_t4, 'Figure 7. Time between consecutive copy instructions in a burst, first 30 copies. (a) 14,464-byte copies. (b) 64 KB copies. The first few return fast. Then each instruction waits until the engine has sent an earlier copy.')}
<h3>Reasoning</h3>
<ol>
<li>For 1 KB copies the instruction never blocks: the engine sends 1 KB faster than the thread can start new copies.</li>
<li>For 14,464 B the instruction starts blocking at copy {x14l['stall'] + 1} (own memory) or {x14r['stall'] + 1} ({G(1)}). For 64 KB it starts at copy {x64l['stall'] + 1}. When the first block happens, an estimated {x14r['outstanding']:.0f}–{x64r['outstanding']:.0f} copies are still unsent (copies started minus copies the engine could have sent by then). So the engine holds only a few copies.</li>
<li>Once blocked, the gap is the time to send one copy: {x14r['steady']:.0f} ns per 14,464 B to {G(1)} ({14464 / x14r['steady']:.1f} GB/s) and {x14l['steady']:.0f} ns to own memory ({14464 / x14l['steady']:.1f} GB/s). The 64 KB copies give the same two rates ({65536 / x64r['steady']:.1f} and {65536 / x64l['steady']:.1f} GB/s).</li>
</ol>
<div class="finding"><b>Conclusion of Test 4.</b> One SM sends about {14464 / x14r['steady']:.0f} GB/s to another GPU and about {14464 / x14l['steady']:.0f} GB/s to its own memory. It can hold only a few copies at a time. When it is full, the <code>cp.async.bulk</code> instruction itself blocks. So a thread that sends faster than the SM can push bytes out is slowed down at the copy instruction, not only at <code>wait_group</code>.</div>

<h2>7. Test 5 · What happens with more warps and more SMs?</h2>
{SRC['t5']}
<h3>Steps</h3>
<ol>
<li>The kernel of Test 1 (copy 14,464 B, <code>wait_group 0</code>, repeat 2,000 times) runs in many warps at once. Every warp has its own shared-memory buffer and its own destination area in {G(1)}'s memory.</li>
<li>Part (a): 4, 8 and 15 warps on one SM.</li>
<li>Part (b): 15 warps on each of 1, 2, 4, 8 and 16 SMs. This is done three times: to {G(1)} with <code>wait_group 0</code>; to {G(1)} with <code>wait_group 0</code> + <code>fence.acq_rel.sys</code> after every copy; and to own memory with <code>wait_group 0</code>.</li>
</ol>
<h3>What one number means</h3>
<p><b>Sending rate (GB/s)</b> = all bytes copied by all warps ÷ time from the first warp's start to the last warp's final <code>wait_group</code>. The p50 and p99 columns are the time of one copy plus its wait, as in Test 1, over all warps.</p>
<h3>Results</h3>
{report.table(['warps and SMs', 'destination', 'after each copy', 'sending rate (GB/s)', 'p50 per copy (ns)', 'p99 per copy (ns)'], t5_rows, num_cols=(3, 4, 5))}
{report.figure(fig_t5, f'Figure 8. (a) One SM sends the same {one_sm:.0f} GB/s with 4, 8 or 15 warps. (b) The rate grows with the number of SMs until about {sat:.0f} GB/s into one other GPU. To the GPU’s own memory it keeps growing (blue vs green).')}
<h3>Reasoning</h3>
<ol>
<li>Part (a): with 4, 8 and 15 warps the rate is the same, {one_sm:.0f} GB/s. Each copy simply waits longer (p50 grows from about 1 µs to 4.4 µs). So the limit is the SM's TMA unit, not the number of warps.</li>
<li>Part (b): to {G(1)}, the rate doubles from 1 to 2 SMs and from 2 to 4 SMs, then stops at about {sat:.0f} GB/s at 8 and 16 SMs. To own memory, 16 SMs reach {c_sms['local'][-1]['delivered_gbs']:.0f} GB/s. So the stop at about {sat:.0f} GB/s is a limit of the path from {G(0)} to {G(1)}, not of the SMs.</li>
<li>When the path is full (16 SMs), the p99 time of one copy jumps from about 6 µs to {c_sms['remote'][-1]['p99'] / 1e3:.0f} µs. The extra time is waiting inside the sending GPU.</li>
<li>Adding a system fence after every copy lowers the rate a little at 1 and 4 SMs (−8 % and −18 %), and the rate reaches the same limit at 16 SMs.</li>
</ol>
<div class="finding"><b>Conclusion of Test 5.</b> One SM sends at most about {one_sm:.0f} GB/s, whatever the number of warps. One GPU sends at most about {sat:.0f} GB/s into one other GPU, reached with 8 SMs. When that limit is hit, the per-copy waits on the sending side grow long.</div>

<h2>8. Test 6 · Ping-pong: a flag to another GPU and back, through software</h2>
{SRC['t6']}
<h3>Steps</h3>
{report.figure(pp_svg, 'Figure 9. Test 6. GPU a writes a counter into GPU b’s memory; GPU b notices it and writes it back into GPU a’s memory; GPU a notices it. Both sides read their clocks.')}
<ol>
<li>For every pair of GPUs (a, b), one thread runs on each GPU.</li>
<li>a reads its clock and writes the round number k into b's memory (<code>st.relaxed.sys</code>).</li>
<li>b reads its own memory in a loop (<code>ld.acquire.sys</code>) until it sees k, reads its clock, and writes k into a's memory.</li>
<li>a reads its own memory in a loop until it sees k and reads its clock.</li>
<li>10,000 rounds per pair; the first 200 are dropped.</li>
</ol>
<h3>What the numbers mean</h3>
<ul>
<li><b>Round trip</b> = a's clock at step 4 − a's clock at step 2. It includes the time for each loop to notice the new value, so it is longer than the bare hardware trip.</li>
<li><b>Clock offset</b>: each GPU's nanosecond timer counts from a different starting point. Using the four clock readings of one round, the offset of b's timer relative to a's is ((b's reading − a's first reading) − (a's second reading − b's reading)) ÷ 2. We report the median over all rounds and its standard deviation.</li>
<li><b>Triangle check</b>: for three GPUs a, b, c, offset(a→b) + offset(b→c) should equal offset(a→c). The difference shows how accurate the offsets are.</li>
</ul>
<h3>Results</h3>
{report.table(['pair', 'round trip p10 (ns)', 'p50 (ns)', 'p99 (ns)', 'clock offset b − a', 'offset std (ns)'], pp_rows, num_cols=(1, 2, 3, 4, 5))}
<p>Triangle check over all triples: median error {statistics.median(tri):.0f} ns, largest {max(tri):.0f} ns.</p>
<div class="finding"><b>Conclusion of Test 6.</b> A flag goes to another GPU and back, including the two software loops, in {rtt_lo:.0f}–{rtt_hi:.0f} ns (median). The GPUs' nanosecond timers differ by up to seconds, but the difference is stable to within tens of ns during a run. So timestamps from different GPUs can be put on one time axis after one measurement like this. Later experiments do exactly that. Because the round trip includes software loops, it is an upper limit for the hardware trip, not a lower limit.</div>

<h2>9. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b><code>wait_group</code> means "the bytes have left the sender", not "the bytes have arrived".</b> A copy plus <code>wait_group 0</code> takes the same time to own memory and to another GPU for copies up to 4 KB (Test 1: gap 0 ns). After <code>wait_group 0</code> and a flag, the receiver still read old data in {stale_wait} of {rounds_wait:,} rounds (Test 2).</li>
<li><b>Knowing that data has arrived needs an ordering instruction, and that costs time.</b> A system fence before the flag gave 0 bad rounds (Test 2). The fence costs about 1.6 µs wherever the data went (Test 3). DeepEP therefore uses such an instruction only once, in the barrier at the end of the kernel, not after every token.</li>
<li><b>The 64 KB gap in Test 1 matches the sending rates of Test 4.</b> Test 4 measured {65536 / x64r['steady']:.1f} GB/s toward {G(1)} and {65536 / x64l['steady']:.1f} GB/s toward own memory. At those rates, pushing out 64 KB takes {65536 / (65536 / x64r['steady']):.0f} ns versus {65536 / (65536 / x64l['steady']):.0f} ns, a difference of {x64r['steady'] - x64l['steady']:.0f} ns. Test 1 measured a gap of {gap[SIZES.index(65536)]:.0f} ns. The two are close, as expected if the gap comes from slower sending and not from a reply.</li>
<li><b>Where back-pressure appears.</b> One SM sends about {14464 / x14r['steady']:.0f} GB/s to another GPU and holds only a few copies (Test 4; Test 5 gives {one_sm:.0f} GB/s per SM with any number of warps). One GPU reaches about {sat:.0f} GB/s into one other GPU with 8 SMs (Test 5). Beyond that, the copy instruction blocks and the waits grow, all on the sending side.</li>
<li><b>Open point.</b> No test measured the bare hardware time for a message to go to another GPU and back. Test 6's {rtt_lo:.0f}–{rtt_hi:.0f} ns includes software loops. The planned follow-up is to time single reads from another GPU's memory.</li>
</ol>

<h2>10. What this means for DeepEP and for observing it</h2>
{SRC['deepep']}
<ul>
<li>In DeepEP's dispatch, each warp starts a bulk copy per token and later calls <code>wait_group</code>. How long that wait takes tells us about the <b>sending side</b>: how full the SM's TMA unit is and how fast the path accepts bytes. It does not tell us when the token arrived at the other GPU.</li>
<li>The kernel's only "data has arrived" guarantee is its closing barrier (<code>gpu_barrier</code> in <code>barrier.cuh</code>): first <code>tma_store_wait()</code>, then a release write to the other GPUs (<code>red.release.sys</code>, via <code>ptx::red_add_rel_sys</code>). That happens once per kernel. So there is no per-token arrival time that the sender can read for free.</li>
<li>When the link is full, the slowdown shows up on the sender as a blocked <code>cp.async.bulk</code> instruction and longer waits (Tests 4 and 5). A sender-side trace can therefore see that the path is congested, but not which receiver is slow.</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li>The earlier report argued "wait_group is fast and the system fence is slow, so wait_group is local". That argument was wrong: the system fence is just as slow when the data stays in the same GPU (Test 3). The argument is now based on Test 1's own-memory vs other-GPU comparison and on Test 2.</li>
<li>The earlier report compared the fence time with "the ping-pong round trip" before explaining the ping-pong. The tests are now kept apart and combined only in section 9.</li>
<li>The earlier report said the copy instruction blocks "after about seven copies". The number depends on the copy size (Test 4). What stays about the same is the number of copies held unsent when blocking starts: only a few.</li>
<li>The earlier methods list gave wrong sizes ("1 KB to 64 KB", "64 MB buffer"). The correct values are 16 B to 64 KB and a 256 MB buffer per GPU.</li>
<li>The earlier report did not mention that <code>wait_group.read 0</code> showed no old data, which cannot be explained by its meaning (Test 2).</li>
</ol></div>
'''
meta = f"experiment E1 · {R['meta']['time']} · {nd} × {R['meta']['device']} on host GPUs {R['meta']['cuda_visible']} · scripts: e1_bulk.cu, e1_run.py, e1_analyze.py"
html = report.page('E1 · What "complete" means for a bulk copy to another GPU',
                   'Six small tests on what cp.async.bulk.wait_group waits for when the destination is another GPU, what a fence costs, and how fast one SM and one GPU can send.',
                   meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
