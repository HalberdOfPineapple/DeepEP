"""Build report.html for E3 from results/*.pt (and results/sass_check.json, written by e3_sass_check.py).

E3 ran one sweep: two builds of the dispatch kernel (slot counters in one cache line, as DeepEP has them, and each
counter in its own line) x four configurations. From each run the report takes three different measurements and
treats each as its own test: (1) the kernel time, (2) the per-token intervals around the slot atomic, (3) the two
barrier intervals. A test's section uses only that test's numbers; section 7 is the only place where they meet.
"""
import glob, html, json, os, re, statistics, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import viz, report, trace_layout as TL
from viz import PALETTE, MUTED, INK

C_BASE, C_PAD = PALETTE[0], PALETTE[1]
LAYOUT_NAME = {'base': 'shared line', 'padded': 'own lines'}

# =====================================================================================================
# Load every run. One sample per token for the per-token intervals (all lanes of a warp read the
# timer at the same instruction, so the per-lane "atomic end" stamps of one token are identical).
# =====================================================================================================
runs = {}
for f in sorted(glob.glob(os.path.join(HERE, 'results', '*.pt'))):
    m = re.match(r'(\w+)_sms(\d+)_tok(\d+)\.pt', os.path.basename(f))
    d = torch.load(f, weights_only=False); a = d['args']; T = a['num_tokens']; K = a['topk']; S = a['num_sms']
    probe, to_load, iters, issuers, distinct_end = [], [], [], [], []
    open_w = np.zeros((len(d['ranks'][0]['traces']), len(d['ranks'])))          # [repeat, GPU]
    close_old = np.zeros_like(open_w); close_new = np.zeros_like(open_w)
    for g in d['ranks']:
        r = g['rank']
        for i, tr in enumerate(g['traces']):
            rec = tr[TL.TOK:TL.TOK + TL.TOK_STRIDE * T].view(T, TL.TOK_STRIDE); rec = rec[rec[:, TL.T_ISSUE] > 0]
            ae = rec[:, TL.T_LANE_ATOMIC_END:TL.T_LANE_ATOMIC_END + K]; am = ae > 0
            issuers += am.sum(1).tolist()
            end = torch.where(am, ae, torch.zeros_like(ae)).max(1).values               # the token's "atomic end" stamp
            distinct_end += [len(set(x[x > 0].tolist())) for x in ae]
            probe += (end - rec[:, TL.T_ATOMIC_START]).tolist()
            to_load += (rec[:, TL.T_LOAD_DONE] - rec[:, TL.T_ATOMIC_START]).tolist()
            iters += (rec[:, TL.T_ISSUE] - rec[:, TL.T_SLOTWAIT_START]).tolist()
            sm = lambda e, s=0: int(tr[TL.SM + s * 32 + e])
            open_w[i, r] = (sm(2) - sm(1)) / 1e3
            close_old[i, r] = (sm(10) - sm(9)) / 1e3
            warp = tr[TL.WARP:TL.WARP + 4 * S * 15].view(-1, 4)
            close_new[i, r] = (sm(10) - int(warp[:, 1].max())) / 1e3
    runs[(m.group(1), int(m.group(2)), int(m.group(3)))] = dict(
        t_off=[g['t_untraced_s'] * 1e6 for g in d['ranks']], t_on=[g['t_traced_s'] * 1e6 for g in d['ranks']],
        probe=np.array(probe, float), to_load=np.array(to_load, float), iters=np.array(iters, float),
        atomics_per_dispatch=sum(issuers) / (len(d['ranks']) * len(d['ranks'][0]['traces'])), tokens=len(probe),
        k_mean=float(np.mean(issuers)), distinct_end=max(distinct_end), open=open_w, close_old=close_old, close_new=close_new,
        time=d['time'], args=a, dst_counts=[g['dst_counts'].tolist() for g in d['ranks']], repeats=len(d['ranks'][0]['traces']))
CONFIGS = [(16, 4096), (32, 4096), (16, 256), (32, 256)]
assert all((v, s, t) in runs for v in ('base', 'padded') for s, t in CONFIGS), sorted(runs)
NREP = runs[('base', 16, 4096)]['repeats']; NGPU = 4
TIMES = sorted(r['time'] for r in runs.values())
SASS = json.load(open(os.path.join(HERE, 'results', 'sass_check.json')))
B = SASS['builds']


def cfg(s, t):
    return f'{s} SMs, {t:,} tokens'


def cfg2(s, t):
    return f'{s} SMs\n{t:,} tok'


def q(x, p):
    return float(np.percentile(x, p))


mean = statistics.mean
same_routing = all(runs[('base', s, t)]['dst_counts'] == runs[('padded', s, t)]['dst_counts'] for s, t in CONFIGS)
assert all(r['distinct_end'] == 1 for r in runs.values())

# =====================================================================================================
# Test 1: kernel time
# =====================================================================================================
t1 = {}
for s, t in CONFIGS:
    b, p = runs[('base', s, t)], runs[('padded', s, t)]
    t1[(s, t)] = dict(b_off=mean(b['t_off']), p_off=mean(p['t_off']), b_on=mean(b['t_on']), p_on=mean(p['t_on']),
                      sd=max(statistics.pstdev(x[k]) for x in (b, p) for k in ('t_off', 't_on')))
    v = t1[(s, t)]; v['d_off'] = v['p_off'] - v['b_off']; v['d_on'] = v['p_on'] - v['b_on']
t1_rows = [[cfg(s, t), f"{v['b_off']:.1f}", f"{v['p_off']:.1f}", f"{v['d_off']:+.2f} ({v['d_off'] / v['b_off'] * 100:+.2f} %)",
            f"{v['b_on']:.1f}", f"{v['p_on']:.1f}", f"{v['d_on']:+.2f} ({v['d_on'] / v['b_on'] * 100:+.2f} %)", f"{v['sd']:.1f}"]
           for (s, t), v in t1.items()]
max_abs_d = max(max(abs(v['d_off']), abs(v['d_on'])) for v in t1.values())
max_d_4096 = max(max(abs(t1[c]['d_off']), abs(t1[c]['d_on'])) for c in [(16, 4096), (32, 4096)])
max_d_256 = max(max(abs(t1[c]['d_off']), abs(t1[c]['d_on'])) for c in [(16, 256), (32, 256)])
max_abs_pct = max(max(abs(v['d_off'] / v['b_off']), abs(v['d_on'] / v['b_on'])) for v in t1.values()) * 100
d_big = {k: t1[k] for k in [(16, 4096), (32, 4096)]}

f, ax = viz.fig(8.6, 3.4)
x = np.arange(len(CONFIGS))
ax.axhline(0, color=INK, lw=1)
for k, (key, color, mk, lab) in enumerate([('d_off', PALETTE[0], 'o', 'probes off (first Kineto measurement)'), ('d_on', PALETTE[3], 's', 'probes on (second Kineto measurement)')]):
    ys = [t1[c][key] for c in CONFIGS]; xs = x + (k - 0.5) * 0.18
    ax.scatter(xs, ys, color=color, marker=mk, s=42, label=lab, zorder=3)
    for xi, y in zip(xs, ys):
        ax.annotate(f'{y:+.2f}', (xi, y), xytext=(0, 7 if y >= 0 else -13), textcoords='offset points', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([cfg2(s, t) for s, t in CONFIGS], fontsize=9)
ax.set_xlim(-0.6, len(CONFIGS) - 0.4); ax.set_ylim(-2.2, 2.2)
ax.set_ylabel('own lines − shared line (µs)')
ax.text(-0.55, 1.95, 'above 0: own lines slower', fontsize=8, color=MUTED, va='top')
ax.text(-0.55, -1.95, 'below 0: own lines faster', fontsize=8, color=MUTED, va='bottom')
ax.legend(fontsize=8, loc='upper right', frameon=False)
ax.set_title('Kernel time difference between the two layouts')
fig_t1 = viz.to_svg(f)

# =====================================================================================================
# Test 2: per-token intervals around the slot atomic
# =====================================================================================================
LEVELS = (64, 96, 128)
t2_rows = []
for s, t in CONFIGS:
    for v in ('base', 'padded'):
        r = runs[(v, s, t)]; pr = r['probe']
        shares = [np.mean(pr == L) * 100 for L in LEVELS]
        t2_rows.append([cfg(s, t), LAYOUT_NAME[v], f"{r['tokens']:,}", ' / '.join(f'{x:.0f}' for x in shares), f'{pr.mean():.1f}', f'{pr.max():.0f}',
                        f"{r['to_load'].min():.0f}", f"{q(r['to_load'], 50):.0f}", f"{q(r['to_load'], 99):.0f}", f"{q(r['iters'], 50) / 1e3:.1f}"])
probe_levels_ok = all(set(np.unique(r['probe']).tolist()) <= set(LEVELS) for r in runs.values())
probe_max = max(r['probe'].max() for r in runs.values())
load_min = min(r['to_load'].min() for r in runs.values()); load_min_max = max(r['to_load'].min() for r in runs.values())
mean_shift = {c: runs[('padded',) + c]['probe'].mean() - runs[('base',) + c]['probe'].mean() for c in CONFIGS}
it_rel = {c: (q(runs[('padded',) + c]['iters'], 50) / q(runs[('base',) + c]['iters'], 50) - 1) * 100 for c in CONFIGS}
ld_rel = {c: (q(runs[('padded',) + c]['to_load'], 50) / q(runs[('base',) + c]['to_load'], 50) - 1) * 100 for c in CONFIGS}
atom_per_disp = {c: runs[('base',) + c]['atomics_per_dispatch'] for c in CONFIGS}
k_mean = runs[('base', 16, 4096)]['k_mean']

# (a) stacked shares of the three timer-step values, one bar per run
f, ax = viz.fig(8.6, 3.4)
labels, xs = [], []
for i, (s, t) in enumerate(CONFIGS):
    for j, v in enumerate(('base', 'padded')):
        xpos = i * 2.6 + j * 1.05; xs.append(xpos); labels.append(LAYOUT_NAME[v].replace(' ', '\n'))
        pr = runs[(v, s, t)]['probe']; bottom = 0
        for L, col in zip(LEVELS, (PALETTE[2], PALETTE[0], PALETTE[7])):
            sh = np.mean(pr == L) * 100
            ax.bar(xpos, sh, bottom=bottom, width=0.9, color=col, label=f'{L} ns' if (i, j) == (0, 0) else None)
            if sh >= 7: ax.text(xpos, bottom + sh / 2, f'{sh:.0f}', ha='center', va='center', fontsize=8, color='white')
            bottom += sh
    ax.text(i * 2.6 + 0.52, 104, cfg(s, t).replace(', ', '\n'), ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 122); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel('% of tokens'); ax.set_xlim(-0.8, xs[-1] + 2.4)
ax.legend(fontsize=8, loc='center right', frameon=False, title='probe interval', title_fontsize=8)
ax.grid(axis='x', visible=False)
fig_t2a = viz.to_svg(f)

# (b) CDF of atomic start -> token load done
f, axs = viz.fig(9.2, 5.4, ncols=2, nrows=2, sharex=True, sharey=True)
for ax, (s, t) in zip(axs.flat, CONFIGS):
    for v, color, ls in (('base', C_BASE, '-'), ('padded', C_PAD, '--')):
        xs_ = np.sort(runs[(v, s, t)]['to_load']); ys = np.arange(1, len(xs_) + 1) / len(xs_) * 100
        ax.plot(xs_, ys, color=color, ls=ls, lw=1.8, label=LAYOUT_NAME[v])
    ax.set_xscale('log'); ax.set_xlim(250, 30000); ax.set_title(cfg(s, t))
    ax.legend(fontsize=8, loc='lower right', frameon=False)
for ax in axs[1]: ax.set_xlabel('atomic start → token load done (ns)')
for ax in axs[:, 0]: ax.set_ylabel('% of tokens')
f.tight_layout()
fig_t2b = viz.to_svg(f)

# SASS listing (one base build and one padded build, 16 SMs) from e3_sass_check.py
import datetime
E3_END = datetime.datetime.strptime(TIMES[-1], '%Y-%m-%d %H:%M:%S').timestamp()


def pick(sms, padded):
    # the build of this kind compiled last before the end of the E3 sweep (the one E3 most likely loaded)
    cands = [b for b in B if b['num_sms'] == sms and b['padded'] == padded and b['compiled'] <= E3_END]
    return max(cands, key=lambda b: b['compiled'])
sb_base, sb_pad = pick(16, False), pick(16, True)
n_builds = len(B); n_wait = sum(b['end_stamp_waits_for_atomic'] for b in B)
n_pad_builds = sum(b['padded'] for b in B)


def listing(b):
    rows = []
    sb = b['scoreboard']
    for e in b['excerpt']:
        note = ''
        t = html.escape(e['text'])
        if 'GLOBALTIMER' in e['text'] and e['addr'] != b['end_stamp_addr']: note = '← stamp [3] "atomic start" (all lanes)'
        if 'MATCH.ANY' in e['text']: note = '← deduplicate: lanes with the same destination'
        if 'ATOMG' in e['text']: note = f'← the slot atomic; its result arrives later and clears scoreboard {sb}'
        if 'SHL' in e['text']: note = '← padded build only: index × 32'
        if e['addr'] == b['end_stamp_addr']: note = f'← stamp [40+lane] "atomic end": wait mask has no bit {sb}'
        if e['waits_on_atomic']: note = f'← first instruction that waits for scoreboard {sb} (uses the returned slot)'
        line = f"{e['addr']}  {t:<62s} wait={e['wait']}  {html.escape(note)}"
        if note.startswith('← stamp') or e['waits_on_atomic'] or 'ATOMG' in e['text']: line = f'<b>{line}</b>'
        rows.append(line)
    return '<pre>' + '\n'.join(rows) + '</pre>'

# =====================================================================================================
# Test 3: the two barriers
# =====================================================================================================
t3_rows = []
floors_open, floors_close = [], []
for s, t in CONFIGS:
    for v in ('base', 'padded'):
        r = runs[(v, s, t)]
        fo = r['open'].min(axis=1); fc = r['close_new'].min(axis=1)
        floors_open += list(fo); floors_close += list(fc)
        t3_rows.append([cfg(s, t), LAYOUT_NAME[v], f"{np.median(r['open']):.1f}", f"{r['open'].max():,.0f}", ' / '.join(f'{x:.1f}' for x in fo),
                        f"{np.median(r['close_old']):.0f}", f"{np.median(r['close_new']):.1f}", ' / '.join(f'{x:.1f}' for x in fc)])
floor_o = float(np.median(floors_open)); floor_c = float(np.median(floors_close))
n_floor_ok = sum(1 for x in floors_open if x < 5); n_floor_all = len(floors_open)
odd = [(v, s, t, i + 1, runs[(v, s, t)]['open'].min(axis=1)[i]) for v in ('base', 'padded') for s, t in CONFIGS
       for i in range(NREP) if runs[(v, s, t)]['open'].min(axis=1)[i] >= 5]
nc_floor_ok = sum(1 for x in floors_close if x < 5)
open_max = max(r['open'].max() for r in runs.values())
med_open = {c: (np.median(runs[('base',) + c]['open']), np.median(runs[('padded',) + c]['open'])) for c in CONFIGS}
med_close_old = {c: np.median(runs[('base',) + c]['close_old']) for c in CONFIGS}

f, axs = viz.fig(9.2, 6.2, nrows=2)
rng = np.random.default_rng(0)
for ax, key, ttl in ((axs[0], 'open', '(a) Opening barrier: wait of SM 0 (stamp 1 → stamp 2)'),
                     (axs[1], 'close_new', '(b) Closing barrier: last sending warp done → stamp 10')):
    pos = []
    for i, (s, t) in enumerate(CONFIGS):
        for j, v in enumerate(('base', 'padded')):
            xp = i * 2.4 + j; pos.append((xp, f'{LAYOUT_NAME[v]}'))
            vals = runs[(v, s, t)][key]
            ax.scatter(xp + rng.uniform(-0.25, 0.25, vals.size), vals.flatten(), s=12, color=C_BASE if v == 'base' else C_PAD, alpha=0.75, lw=0)
            mins = vals.min(axis=1)
            ax.scatter(np.full(mins.size, xp + 0.36), mins, marker='_', s=60, color=INK, lw=1.3)
        ax.text(i * 2.4 + 0.5, 1.0, cfg(s, t), transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8.5)
    ax.set_yscale('log'); ax.set_ylim(1, 2e4)
    ax.set_xticks([p for p, _ in pos]); ax.set_xticklabels([l.replace(' ', '\n') for _, l in pos], fontsize=8)
    ax.set_ylabel('wait (µs)'); ax.set_title(ttl, pad=18)
    ax.axhline(floor_o if key == 'open' else floor_c, color=MUTED, lw=0.8, ls=':')
    ax.grid(axis='x', visible=False)
axs[0].text(9.15, floor_o * 0.62, f'{floor_o:.1f} µs', fontsize=8, color=MUTED, ha='right')
axs[1].text(9.15, floor_c * 0.62, f'{floor_c:.1f} µs', fontsize=8, color=MUTED, ha='right')
f.tight_layout(h_pad=2.2)
fig_t3 = viz.to_svg(f)

# =====================================================================================================
# Hand-drawn figures
# =====================================================================================================
OFF = int(sb_base['atomic_text'].split('+')[-1].split(']')[0], 16)       # byte offset of the counters in the workspace
LINE_OFF = OFF % 128
layout_svg = f'''<svg viewBox="0 0 880 300" role="img" aria-label="Two layouts of the four slot counters. Shared line: the four 4-byte counters sit next to each other at bytes 64 to 79 of one 128-byte cache line. Own lines: each counter is the first int of its own 128-byte range, so each sits in a different cache line.">
<text x="20" y="24" class="head">Shared line (DeepEP as written): int scaleup_atomic_sender_count[...], one int per destination GPU</text>
<rect x="20" y="40" width="768" height="40" rx="4" class="box"/>
<rect x="404" y="40" width="96" height="40" class="box-bad"/>
<g class="mono"><text x="416" y="65" text-anchor="middle">4</text><text x="440" y="65" text-anchor="middle">5</text><text x="464" y="65" text-anchor="middle">6</text><text x="488" y="65" text-anchor="middle">7</text></g>
<path d="M428 40 L428 80 M452 40 L452 80 M476 40 L476 80" class="ln-mut"/>
<text x="20" y="98" class="small">byte 0 of the line</text><text x="404" y="98" class="small">byte {LINE_OFF}</text><text x="788" y="98" class="small" text-anchor="end">byte 127</text>
<text x="20" y="118" class="small">One 128-byte cache line. The four counters (for destinations GPU 4, 5, 6, 7) use 16 bytes; they share one 32-byte sector.</text>
<text x="20" y="134" class="small">The other bytes of the line are not used by this kernel with 4 GPUs. The counters start {OFF:,} bytes into the workspace, which is 2 MB aligned.</text>
<text x="20" y="170" class="head">Own lines (build with --pad-counters): counter for destination i at index 32·i</text>
<g class="mono">
<rect x="20" y="186" width="190" height="40" rx="4" class="box"/><rect x="20" y="186" width="24" height="40" class="box-warn"/><text x="32" y="211" text-anchor="middle">4</text><text x="120" y="211" text-anchor="middle" class="small">+124 unused bytes</text>
<rect x="216" y="186" width="190" height="40" rx="4" class="box"/><rect x="216" y="186" width="24" height="40" class="box-warn"/><text x="228" y="211" text-anchor="middle">5</text><text x="316" y="211" text-anchor="middle" class="small">+124 unused bytes</text>
<rect x="412" y="186" width="190" height="40" rx="4" class="box"/><rect x="412" y="186" width="24" height="40" class="box-warn"/><text x="424" y="211" text-anchor="middle">6</text><text x="512" y="211" text-anchor="middle" class="small">+124 unused bytes</text>
<rect x="608" y="186" width="190" height="40" rx="4" class="box"/><rect x="608" y="186" width="24" height="40" class="box-warn"/><text x="620" y="211" text-anchor="middle">7</text><text x="708" y="211" text-anchor="middle" class="small">+124 unused bytes</text>
</g>
<text x="20" y="250" class="small">Each counter is 128 bytes after the previous one, so each is in a different cache line. The array has room for 1,024 ints, so indices 0, 32, 64, 96 fit.</text>
<text x="20" y="266" class="small">The same stride is used where the kernel resets the counters to 0 at its end. Nothing else in the kernel reads these counters.</text>
<text x="20" y="286" class="small">Every sending GPU has its own copy of these counters in its own memory. The atomics never cross NVLink.</text>
</svg>'''

loop_svg = '''<svg viewBox="0 0 880 330" role="img" aria-label="One iteration of a sending warp's loop with the timestamps the probes record: 1 loop top, 2 previous store done, 3 atomic start, end stamp after the atomic is issued, the atomic's value arrives later, 5 token load done, 6 stores issued. Intervals a, b and c are marked.">
<defs><marker id="la" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One iteration of a sending warp (one token), left to right in time</text>
<path d="M30 100 L860 100" class="ln" marker-end="url(#la)"/><text x="860" y="118" class="small" text-anchor="end">time</text>
<rect x="40" y="60" width="120" height="34" rx="5" class="box"/><text x="100" y="76" text-anchor="middle" class="small">wait until previous</text><text x="100" y="88" text-anchor="middle" class="small">store is sent</text>
<rect x="170" y="60" width="140" height="34" rx="5" class="box"/><text x="240" y="76" text-anchor="middle" class="small">start token load,</text><text x="240" y="88" text-anchor="middle" class="small">read top-8 experts</text>
<rect x="320" y="60" width="130" height="34" rx="5" class="box-bad"/><text x="385" y="76" text-anchor="middle" class="small">deduplicate +</text><text x="385" y="88" text-anchor="middle" class="small">issue atomicAdd</text>
<rect x="460" y="60" width="200" height="34" rx="5" class="box-warn"/><text x="560" y="76" text-anchor="middle" class="small">wait: atomic value back,</text><text x="560" y="88" text-anchor="middle" class="small">then wait: token load done</text>
<rect x="670" y="60" width="150" height="34" rx="5" class="box-acc"/><text x="745" y="76" text-anchor="middle" class="small">issue bulk copies</text><text x="745" y="88" text-anchor="middle" class="small">to destination GPUs</text>
<g class="small">
<path d="M40 100 L40 112" class="ln"/><text x="40" y="126" text-anchor="middle">[1]</text>
<path d="M160 100 L160 112" class="ln"/><text x="160" y="126" text-anchor="middle">[2]</text>
<path d="M320 100 L320 112" class="ln"/><text x="320" y="126" text-anchor="middle">[3]</text>
<path d="M455 100 L455 112" class="ln"/><text x="455" y="126" text-anchor="middle">[40+lane]</text>
<path d="M660 100 L660 112" class="ln"/><text x="660" y="126" text-anchor="middle">[5]</text>
<path d="M820 100 L820 112" class="ln"/><text x="820" y="126" text-anchor="middle">[6]</text>
</g>
<circle cx="530" cy="100" r="5" class="fill-bad"/><text x="530" y="38" text-anchor="middle" class="small">red dot: the atomic's value arrives</text><text x="530" y="51" text-anchor="middle" class="small">somewhere here (not stamped)</text>
<path d="M320 150 L455 150" class="ln-bad"/><path d="M320 144 L320 156 M455 144 L455 156" class="ln"/><text x="388" y="168" text-anchor="middle">(a) probe interval</text>
<path d="M320 190 L660 190" class="ln-warn"/><path d="M320 184 L320 196 M660 184 L660 196" class="ln"/><text x="490" y="208" text-anchor="middle">(b) atomic start → token load done</text>
<path d="M40 230 L820 230" class="ln-acc"/><path d="M40 224 L40 236 M820 224 L820 236" class="ln"/><text x="430" y="248" text-anchor="middle">(c) one loop iteration</text>
<text x="20" y="280" class="small">[n] = position n of the token's 64-entry trace record; the warp reads the GPU's nanosecond clock (%globaltimer) there and writes the value.</text>
<text x="20" y="296" class="small">[40+lane]: one entry per lane that issued an atomic. All lanes read the clock at the same instruction, so these entries are equal within a token.</text>
<text x="20" y="312" class="small">The question of Test 2 is whether interval (a) ends after the red dot (then it is the atomic's round trip) or before it (then it is not).</text>
</svg>'''

sweep_svg = f'''<svg viewBox="0 0 880 250" role="img" aria-label="The E3 sweep: two kernel builds, each run at four configurations; each run measures the kernel time with Kineto twice and records five traced dispatches.">
<defs><marker id="sa" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<rect x="15" y="20" width="200" height="70" rx="8" class="box-type"/><text x="115" y="44" text-anchor="middle" class="head">1 · build the kernel</text><text x="115" y="62" text-anchor="middle" class="small">shared line (default patch)</text><text x="115" y="78" text-anchor="middle" class="small">or own lines (--pad-counters)</text>
<rect x="240" y="20" width="200" height="70" rx="8" class="box"/><text x="340" y="44" text-anchor="middle" class="head">2 · four configurations</text><text x="340" y="62" text-anchor="middle" class="small">16 or 32 SMs ×</text><text x="340" y="78" text-anchor="middle" class="small">4,096 or 256 tokens per GPU</text>
<rect x="465" y="20" width="400" height="70" rx="8" class="box-acc"/><text x="665" y="44" text-anchor="middle" class="head">3 · one run = one process per GPU 4, 5, 6, 7</text><text x="665" y="62" text-anchor="middle" class="small">same random tokens and routing in every run (seed 0)</text><text x="665" y="78" text-anchor="middle" class="small">result: one file results/&lt;build&gt;_sms&lt;S&gt;_tok&lt;T&gt;.pt</text>
<path d="M215 55 L240 55" class="ln-mut" marker-end="url(#sa)"/><path d="M440 55 L465 55" class="ln-mut" marker-end="url(#sa)"/>
<path d="M665 90 L665 110" class="ln-mut" marker-end="url(#sa)"/>
<rect x="15" y="110" width="850" height="100" rx="8" class="box"/><text x="25" y="130" class="head">inside one run</text>
<rect x="30" y="142" width="150" height="56" rx="6" class="box"/><text x="105" y="164" text-anchor="middle" class="small">3 warm-up dispatches</text><text x="105" y="180" text-anchor="middle" class="small">(compile, first touch)</text>
<rect x="200" y="142" width="200" height="56" rx="6" class="box-ok"/><text x="300" y="162" text-anchor="middle" class="small">Kineto: 30 dispatches, probes off</text><text x="300" y="178" text-anchor="middle" class="small">then 30 dispatches, probes on</text><text x="300" y="192" text-anchor="middle" class="small">→ Test 1</text>
<rect x="420" y="142" width="250" height="56" rx="6" class="box-warn"/><text x="545" y="162" text-anchor="middle" class="small">5 traced dispatches: zero trace, barrier,</text><text x="545" y="178" text-anchor="middle" class="small">dispatch with probes on, copy trace</text><text x="545" y="192" text-anchor="middle" class="small">→ Tests 2 and 3</text>
<rect x="690" y="142" width="160" height="56" rx="6" class="box"/><text x="770" y="164" text-anchor="middle" class="small">save kernel times and</text><text x="770" y="180" text-anchor="middle" class="small">all four GPUs' traces</text>
<path d="M180 170 L200 170" class="ln-mut" marker-end="url(#sa)"/><path d="M400 170 L420 170" class="ln-mut" marker-end="url(#sa)"/><path d="M670 170 L690 170" class="ln-mut" marker-end="url(#sa)"/>
<text x="20" y="236" class="small">2 builds × 4 configurations = 8 runs, all on {TIMES[0][:10]} between {TIMES[0][11:16]} and {TIMES[-1][11:16]}.</text>
</svg>'''

barrier_svg = '''<svg viewBox="0 0 880 300" role="img" aria-label="Timeline of SM 0 on one GPU. Thread 0 belongs to a notify warp. It stamps 1 before the opening barrier and 2 after it, does the count exchange, then stamps 9 and waits in the closing barrier while the sending warps still work. Stamp 10 is after the closing barrier. The new closing measure starts when the last sending warp on the GPU is done.">
<defs><marker id="ba" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One GPU, SM 0, one dispatch (not to scale)</text>
<text x="20" y="62" class="small">thread 0</text><text x="20" y="74" class="small">(notify warp 0)</text>
<text x="20" y="132" class="small">sending warps</text><text x="20" y="144" class="small">(all SMs)</text>
<path d="M110 66 L860 66" class="ln-mut"/><path d="M110 136 L860 136" class="ln-mut"/>
<rect x="120" y="52" width="110" height="28" rx="4" class="box-warn"/><text x="175" y="70" text-anchor="middle" class="small">opening barrier</text>
<rect x="235" y="52" width="150" height="28" rx="4" class="box"/><text x="310" y="70" text-anchor="middle" class="small">count exchange</text>
<rect x="390" y="52" width="400" height="28" rx="4" class="box-warn"/><text x="590" y="64" text-anchor="middle" class="small">closing barrier: grid sync (waits for all sending</text><text x="590" y="76" text-anchor="middle" class="small">warps of this GPU), then the GPU-to-GPU barrier</text>
<rect x="240" y="122" width="440" height="28" rx="4" class="box-acc"/><text x="460" y="140" text-anchor="middle" class="small">send loop: one iteration per token</text>
<g class="small"><path d="M120 44 L120 88" class="ln"/><text x="120" y="40" text-anchor="middle">1</text>
<path d="M230 44 L230 88" class="ln"/><text x="230" y="40" text-anchor="middle">2</text>
<path d="M390 44 L390 88" class="ln"/><text x="390" y="40" text-anchor="middle">9</text>
<path d="M790 44 L790 88" class="ln"/><text x="790" y="40" text-anchor="middle">10</text>
<path d="M680 114 L680 158" class="ln"/><text x="680" y="172" text-anchor="middle">last sending warp done (warp record)</text></g>
<path d="M120 200 L230 200" class="ln-warn"/><path d="M120 194 L120 206 M230 194 L230 206" class="ln"/><text x="175" y="220" text-anchor="middle" class="small">opening wait</text>
<path d="M390 200 L790 200" class="ln-bad"/><path d="M390 194 L390 206 M790 194 L790 206" class="ln"/><text x="590" y="194" text-anchor="middle" class="small">old "closing barrier" = 9 → 10: contains most of the send loop</text>
<path d="M680 240 L790 240" class="ln-warn"/><path d="M680 234 L680 246 M790 234 L790 246" class="ln"/><text x="735" y="260" text-anchor="middle" class="small">new closing wait</text>
<text x="20" y="288" class="small">Each GPU adds 1 to a barrier word on every GPU (including itself) and then waits until its own word reaches 4. So only 4 atomic adds hit each word per barrier.</text>
</svg>'''

# ---------- source-code pointers ----------
E3D = 'experiments/observability-exploration/h100x4/E3-address-hotspots/'
CM = 'experiments/observability-exploration/h100x4/common/'
S3 = lambda f, pat: report.src(E3D + f, pat)
SC = lambda f, pat: report.src(CM + f, pat)
DE = 'deep_ep/include/deep_ep/'
SD = lambda f, pat: report.src(DE + f, pat)
SRC = {
 'setup': report.source_box([
    ('the sweep: two builds × four configurations', S3('e3_sweep.py', "for vname, vflags in [('base', [])") + ', ' + S3('e3_sweep.py', 'configs = [(16, 4096)')),
    ('one run: command line (5 traced repeats, 30 Kineto dispatches)', S3('e3_sweep.py', "'--repeats', '5', '--num-tests', '30'")),
    ('build the kernel: the patch and its counter-stride switch', SC('apply_trace_patch.py', 'constexpr int kCounterStride = EP_TRACE_PAD_COUNTERS ? 32 : 1;')),
    ('one process per GPU; random tokens and routing', SC('run_dispatch.py', 'def worker(') + ', ' + SC('run_dispatch.py', 'scores = get_unbalanced_scores(')),
    ('warm-up, Kineto, traced repeats, save', SC('run_dispatch.py', '# warm-up (JIT compile + first-touch)') + ', ' + SC('run_dispatch.py', 't_off = bench_kineto(') + ', ' + SC('run_dispatch.py', 'for r in range(args.repeats):') + ', ' + SC('run_dispatch.py', 'torch.save(out, args.out)')),
    ('trace record layout (positions [1]…[40+lane])', SC('trace_layout.py', 'T_ID, T_SLOTWAIT_START')),
    ('load all runs into one table', S3('e3_analyze.py', '# Load every run.')),
 ]),
 't1': report.source_box([
    ('Kineto measurement, probes off then on', SC('run_dispatch.py', 't_off = bench_kineto(') + ', ' + SC('run_dispatch.py', 't_on = bench_kineto(')),
    ('what Kineto does before each dispatch (L2 flush, ~10 ms GPU sleep, all-reduce)', report.src('deep_ep/utils/testing.py', 'torch.cuda._sleep(int(2e7))')),
    ('how probes are switched off (no magic word in the trace header)', SC('run_dispatch.py', 'trace_off[TL.HDR] = 0') + ', ' + SC('apply_trace_patch.py', "const bool tr_on = TR != nullptr and TR[trace::kHdr] == 0x4550545243ll;")),
    ('the only kernel change between the builds', SC('apply_trace_patch.py', 'stored_dst_rank_idx * trace::kCounterStride, 1);') + ', ' + SC('apply_trace_patch.py', '[thread_idx * trace::kCounterStride] = 0;')),
    ('table and Figure 4', S3('e3_analyze.py', '# Test 1: kernel time')),
 ]),
 't2': report.source_box([
    ('stamp [1] loop top and [2] previous store done', SC('apply_trace_patch.py', 'if (tr_on) t_slot_wait_start = trace::now();') + ', ' + SC('apply_trace_patch.py', 'const int64_t t_done = trace::now();')),
    ('stamp [3] "atomic start", the atomic, stamp [40+lane] "atomic end"', SC('apply_trace_patch.py', 'const int64_t t_atomic_start = tr_on ? trace::now() : 0;') + ', ' + SC('apply_trace_patch.py', 'stored_dst_rank_idx * trace::kCounterStride, 1);') + ', ' + SC('apply_trace_patch.py', 'const int64_t t_atomic_end = trace::now();')),
    ('stamp [5] token load done, stamp [6] stores issued', SC('apply_trace_patch.py', 'TOKREC(token_idx)[5] = trace::now();') + ', ' + SC('apply_trace_patch.py', 'const int64_t t_issue = trace::now();')),
    ('where the kernel first uses the atomic\'s value (then __syncwarp, then the load wait)', SD('impls/ep/dispatch.cuh', 'const auto value = stored_dst_slot_idx >= 0 ?') + ', ' + SD('impls/ep/dispatch.cuh', 'ptx::mbarrier_wait_and_flip_phase(mbarrier_ptr, phase);')),
    ('machine-code check of what the end stamp waits for', S3('e3_sass_check.py', 'def check(cubin):') + ', ' + S3('e3_sass_check.py', 'end = next(j for j in range(k + 1')),
    ('intervals (a), (b), (c) per token; table, Figures 5 and 6', S3('e3_analyze.py', '# Test 2: per-token intervals')),
 ]),
 't3': report.source_box([
    ('stamps 1 and 2 around the opening barrier (thread 0 of each SM)', SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 1] = trace::now();') + ', ' + SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now();')),
    ('stamps 9 and 10 around the closing barrier', SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 9] = trace::now();') + ', ' + SC('apply_trace_patch.py', 'TR[trace::kSM + sm_idx * 32 + 10] = trace::now();')),
    ('"last sending warp done" (warp record, after the warp\'s final store wait)', SC('apply_trace_patch.py', 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done;')),
    ('thread 0 is in a notify warp, not a sending warp', SD('impls/ep/dispatch.cuh', 'if (warp_idx < kNumNotifyWarps) {') + ', ' + SD('impls/ep/dispatch.cuh', 'const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;')),
    ('the barrier: one add into each GPU\'s word, wait until it reaches 4, grid sync', SD('comm/barrier.cuh', 'ptx::red_add_rel_sys(dst_ptr, sign ? -1 : 1);') + ', ' + SD('comm/barrier.cuh', 'const auto signal = ptx::ld_acquire_sys<int>(signal_ptr);') + ', ' + SD('comm/barrier.cuh', 'cooperative_groups::this_grid().sync();') + ' (closing), ' + SD('comm/barrier.cuh', 'if constexpr (kSyncAtEnd)') + ' (opening)'),
    ('table and Figure 8', S3('e3_analyze.py', '# Test 3: the two barriers')),
 ]),
 'deepep': report.source_box([
    ('the counter array, one int per destination GPU', SD('layout/ep/workspace.cuh', 'int scaleup_atomic_sender_count[kNumMaxRanks];')),
    ('the workspace is 2 MB aligned', report.src('csrc/buffers/ep.hpp', 'Workspace is aligned to 2 MB')),
    ('deduplicate destinations, then one returning atomicAdd per destination', SD('common/ptx.cuh', 'bool deduplicate(') + ', ' + SD('impls/ep/dispatch.cuh', 'stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);')),
    ('reset of the counters at the end of the kernel', SD('impls/ep/dispatch.cuh', 'workspace_layout.get_scaleup_atomic_sender_counter()[thread_idx] = 0;')),
    ('the NVLink barrier word', SD('comm/barrier.cuh', 'ptx::red_add_rel_sys(dst_ptr, sign ? -1 : 1);')),
 ]),
}

# =====================================================================================================
# Text
# =====================================================================================================
c16, c32 = (16, 4096), (32, 4096)
body = f'''
<div class="callout"><b>How to read this report.</b> E3 ran <b>one sweep of 8 runs</b>: two versions of the dispatch kernel, each at four configurations. From every run we take <b>three different measurements</b>. This report treats each measurement as its own test. Each test has the same parts: the question, the source code, the steps, what one number means, the results, the reasoning, the conclusion and the limits. A test's section uses only that test's numbers. Section 6 is the only place where results from different tests are put together.</div>

<table><thead><tr><th>test</th><th>question</th><th>short answer</th></tr></thead><tbody>
<tr><td>1 · kernel time</td><td>Does the dispatch kernel get faster when each slot counter has its own cache line?</td><td>No measurable change. The difference is at most {max_abs_d:.2f} µs and at most {max_abs_pct:.2f} % of the kernel time, and its sign changes between two measurements.</td></tr>
<tr><td>2 · per-token timings</td><td>What does the per-token "atomic" probe measure, and does the layout change the time a warp spends around the atomic?</td><td>The probe stops the clock <i>before</i> the atomic's value returns, so it does not measure the atomic's round trip. The return takes at most about {load_min_max:.0f} ns for the fastest tokens of each run. No per-token interval changes with the layout.</td></tr>
<tr><td>3 · barriers</td><td>What do the two barrier times recorded on SM 0 contain, and does the layout change them?</td><td>Mostly waiting for the other GPUs. The smallest wait is about {floor_o:.1f} µs for both barriers and both layouts.</td></tr>
</tbody></table>

<h2>1. Background: the words this report uses</h2>
<p><b>GPUs and ranks.</b> Four H100 GPUs, host numbers 4, 5, 6 and 7, run one process each. DeepEP calls them ranks 0–3; rank r is GPU 4+r. Each GPU sends tokens to all four GPUs, including itself.</p>
<p><b>Dispatch kernel.</b> The GPU program that sends each token to the GPUs that hold its experts. With 16 SMs it has 16 × 15 = 240 <b>sending warps</b> (with 32 SMs, 480). One warp handles one token at a time. Each SM also has 4 <b>notify warps</b> that exchange token counts with the other GPUs.</p>
<p><b>Slot and slot counter.</b> A token goes into a <b>slot</b> of the receiving GPU's buffer. To get a free slot number for destination GPU d, the sending warp runs <code>atomicAdd(&amp;counter[d], 1)</code>. This instruction adds 1 to the counter and <i>returns the old value</i>, which is the slot number. The warp needs that value before it can start the copy. The counters live in the <b>sending GPU's own memory</b>; there is one counter per destination GPU. A token that goes to 3 different GPUs needs 3 atomics; a token with several experts on the same GPU needs only one atomic for that GPU (the warp first removes duplicates). In these runs a token went to {k_mean:.2f} different GPUs on average, so each GPU runs about {atom_per_disp[c16]:,.0f} atomics per dispatch with 4,096 tokens and {atom_per_disp[(16, 256)]:,.0f} with 256 tokens.</p>
<p><b>Cache line and sector.</b> The GPU's L2 cache stores memory in 128-byte <b>lines</b>, each made of four 32-byte <b>sectors</b>. Atomics on global memory are carried out in the L2 cache. In DeepEP the four counters are next to each other (Figure 1, top), so all of them are in the same sector of one line.</p>
<p><b>Hot spot (the concern).</b> If thousands of atomics go to one line, the L2 might have to handle them one after another. Then each atomic would wait for the ones in front of it, the warps would wait for their slot numbers, and the dispatch would slow down. Moving each counter to its own line (Figure 1, bottom) would spread the atomics over four lines. If the concern is real, that change should make the kernel faster.</p>
{report.figure(layout_svg, 'Figure 1. The two layouts of the slot counters that E3 compares. Top: the layout in DeepEP ("shared line"). Bottom: the layout of the second build ("own lines").')}
<p><b>Probes and stamps.</b> The kernel used here has <b>probes</b>: at chosen points a thread reads the GPU's nanosecond clock (<code>%globaltimer</code>) and writes the value, a <b>stamp</b>, into a trace buffer. The clock moves in steps of 32 ns, so every stamp difference is a multiple of 32 ns. Figure 2 shows where the stamps are in one loop iteration of a sending warp.</p>
{report.figure(loop_svg, 'Figure 2. One iteration of the send loop and its stamps. Interval (a) is what the earlier version of this report called "atomic latency". Test 2 checks where it really ends.')}
<p><b>The question of E3.</b> Do the slot atomics on the shared line wait for each other long enough to slow down the dispatch? This matters for two reasons. If yes, the counter line is a hidden point where all warps of a GPU line up, and it would get worse with more GPUs and more warps. And if we want to watch it in a trace, we need a probe that really measures the atomic's round trip.</p>

<h2>2. Setup shared by all three tests</h2>
{SRC['setup']}
{report.figure(sweep_svg, 'Figure 3. The E3 sweep and what happens inside one run.')}
<ol>
<li><b>Build the kernel.</b> <code>e3_sweep.py</code> runs <code>common/apply_trace_patch.py</code>. It copies DeepEP's unmodified dispatch kernel and inserts the probes. For the second build it adds <code>--pad-counters</code>, which changes one constant: the index of counter d becomes 32·d instead of d, both in the atomic and in the reset at the end of the kernel. Nothing else differs between the two builds. DeepEP compiles the kernel when it is first used.</li>
<li><b>Start one process per GPU</b> (GPUs 4–7, CPU cores 52–103). Each process creates a DeepEP buffer and makes 4,096 or 256 random tokens of 7,168 BF16 values, each routed to 8 of 256 experts (64 experts per GPU). The random seed is 0 in every run, so both builds send exactly the same tokens to the same GPUs{' (checked: the per-destination token counts are identical)' if same_routing else ''}.</li>
<li><b>Warm up</b> with 3 dispatches.</li>
<li><b>Measure the kernel time</b> with the Kineto profiler, first 30 dispatches with the probes switched off, then 30 with the probes on. This is Test 1.</li>
<li><b>Record {NREP} traced dispatches.</b> For each: zero the trace buffer, wait for all four processes (<code>dist.barrier</code>), run one dispatch with the probes on, copy the trace to the host. These traces are used in Tests 2 and 3.</li>
<li><b>Save</b> the kernel times and all four GPUs' traces to one file per run.</li>
</ol>
<p><b>Configurations.</b> Each build runs with 16 or 32 SMs and with 4,096 or 256 tokens per GPU. More SMs means more sending warps issue atomics at the same time; more tokens means more atomics in total. Routing is balanced: with 4,096 tokens, each sender sends about {runs[('base',) + c16]['dst_counts'][0][0]:,} tokens to each of the four GPUs.</p>
<p><b>Version note.</b> The result files were written on {TIMES[0][:10]} ({TIMES[0][11:16]}–{TIMES[-1][11:16]}) by an earlier version of <code>run_dispatch.py</code>. The files have no clock-offset fields, so the step that measures clock offsets between GPUs (present in the current script) did not exist yet. All numbers in this report therefore compare stamps taken on the <i>same</i> GPU.</p>

<h2>3. Test 1 · Does the kernel get faster when each counter has its own line?</h2>
{SRC['t1']}
<h3>Steps</h3>
<ol>
<li>In each run (Setup, step 4), the profiler times 30 dispatches with the probes off. Before each dispatch it empties the L2 cache, lets the GPU sleep for about 10 ms, and waits for all four GPUs (an all-reduce), so that the four GPUs start the kernel at nearly the same time.</li>
<li>The profiler reports the average kernel duration on each GPU. We average the four GPUs.</li>
<li>Steps 1–2 are repeated with the probes on. The probes add the same work in both builds, so this gives a <b>second, independent comparison</b> of the two builds.</li>
<li>For each configuration we compute <b>difference = (own lines) − (shared line)</b>, once with probes off and once with probes on.</li>
</ol>
<h3>What one number means</h3>
<p>"{t1[c16]['b_off']:.1f} µs" means: one dispatch kernel took {t1[c16]['b_off']:.1f} µs on average (30 dispatches, averaged over the four GPUs). A difference of "{t1[c16]['d_off']:+.2f} µs" means the own-lines build was {abs(t1[c16]['d_off']):.2f} µs {'slower' if t1[c16]['d_off'] > 0 else 'faster'}. The last column is the largest standard deviation of the four GPUs' averages within one measurement.</p>
<h3>Results</h3>
{report.table(['configuration', 'shared line, probes off (µs)', 'own lines, probes off (µs)', 'difference, probes off', 'shared line, probes on (µs)', 'own lines, probes on (µs)', 'difference, probes on', 'sd over GPUs (µs)'], t1_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
{report.figure(fig_t1, 'Figure 4. Kernel time of the own-lines build minus the shared-line build, for each configuration. Circles: the comparison with probes off. Squares: the comparison with probes on. If the shared line slowed the kernel, all points would be below 0.')}
<h3>Reasoning</h3>
<ol>
<li><b>Prediction if the hot spot matters.</b> The shared-line build would be slower. Both differences would be <i>negative</i> in every configuration. The effect would be largest with 4,096 tokens and 32 SMs, where the most atomics are issued and the most warps issue them at the same time.</li>
<li><b>Prediction if it does not matter.</b> The differences scatter around 0, with signs that change from one measurement to the next.</li>
<li><b>Measured.</b> With 4,096 tokens, the probes-off comparison says the own-lines build is <i>slower</i> ({d_big[c16]['d_off']:+.2f} µs at 16 SMs, {d_big[c32]['d_off']:+.2f} µs at 32 SMs). The probes-on comparison says it is faster ({d_big[c16]['d_on']:+.2f} and {d_big[c32]['d_on']:+.2f} µs). With 256 tokens the differences are below 0.2 µs and also change sign. This is the second prediction.</li>
<li><b>Size of the noise.</b> No configuration was run twice with the same build, so the run-to-run noise was not measured directly. The two comparisons give a rough idea: they disagree by up to {max(abs(v['d_off'] - v['d_on']) for v in t1.values()):.1f} µs. Any real effect of the layout is therefore smaller than about {max_d_4096:.2f} µs with 4,096 tokens and {max_d_256:.2f} µs with 256 tokens; that is at most about {max_abs_pct:.1f} % of the kernel time. The spread over the four GPUs within one measurement (last column) is smaller, because the GPUs wait for each other in the kernel's barriers and so end at nearly the same time.</li>
</ol>
<div class="finding"><b>Conclusion of Test 1.</b> With four GPUs, giving each slot counter its own cache line does not change the dispatch kernel time by more than about {max_abs_d:.2f} µs (at most {max_abs_pct:.1f} % of the kernel time). The sign of the difference is not even stable. So at this scale the shared counter line does not slow down the kernel in a way we can see. The change also costs nothing we can see.</div>
<div class="warnbox"><b>Limits of Test 1.</b> One run per build and configuration, so the noise is estimated only from two comparisons. Four GPUs only: with eight GPUs, each token needs more atomics, and the result may differ. Balanced routing only. An effect smaller than about {max_abs_pct:.1f} % cannot be seen with this data.</div>

<h2>4. Test 2 · What does the per-token probe measure, and does the layout change it?</h2>
{SRC['t2']}
<h3>Steps</h3>
<ol>
<li>In each of the {NREP} traced dispatches (Setup, step 5), every sending warp writes stamps [1], [2], [3], [40+lane], [5] and [6] for each token it handles (Figure 2).</li>
<li>For every token we compute three intervals from the stamps:
<ul><li>(a) <b>probe interval</b> = [40+lane] − [3];</li>
<li>(b) <b>atomic start → token load done</b> = [5] − [3];</li>
<li>(c) <b>loop iteration</b> = [6] − [1].</li></ul>
All issuing lanes of one token have the same [40+lane] value (checked for every token), so each token gives <b>one sample</b>. Samples are pooled over the four GPUs and the {NREP} dispatches.</li>
<li>To find out where interval (a) ends, <code>e3_sass_check.py</code> reads the machine code (SASS) of every compiled build of this kernel that is still in DeepEP's compile cache ({n_builds} builds, {n_pad_builds} of them own-lines builds). For each build it finds the slot atomic and the clock read after it. Each instruction carries <b>scheduling bits</b>. A load or an atomic sets a numbered <b>scoreboard</b> that is cleared when its result arrives in its register. An instruction that needs that result has the scoreboard's bit in its <b>wait mask</b>, and the GPU holds it until the result is there. The script checks whether the clock read has that bit.</li>
</ol>
<h3>What one number means</h3>
<p>"(a) = 96 ns" means: for one token, 96 ns passed between stamp [3] and stamp [40+lane], measured in 32-ns clock steps. "(b) median = {q(runs[('base',) + c16]['to_load'], 50):,.0f} ns" means: for half of the tokens, at most {q(runs[('base',) + c16]['to_load'], 50):,.0f} ns passed from stamp [3] until the token's data had been loaded into the SM (stamp [5]). "(b) minimum = {runs[('base',) + c16]['to_load'].min():.0f} ns" is the fastest token of the run.</p>
<h3>Results: the machine code</h3>
<p>The listing below is the code between stamp [3] and the first instruction that uses the atomic's value, for the shared-line build with 16 SMs (<code>{sb_base['build'][:22]}…</code>, compiled {datetime.datetime.fromtimestamp(sb_base['compiled']).strftime('%Y-%m-%d %H:%M')}, the last such build compiled before the sweep ended). Instruction addresses on the left; <code>wait=</code> shows the six wait-mask bits, highest bit first.</p>
{listing(sb_base)}
<p>The own-lines build (<code>{sb_pad['build'][:22]}…</code>) is the same except for one extra instruction (<code>{html.escape(next(e['text'] for e in sb_pad['excerpt'] if 'SHL' in e['text']))}</code>, the multiplication of the index by 32) before the atomic. In all {n_builds} builds the clock read after the atomic waits for the atomic's scoreboard in {n_wait} cases.</p>
<h3>Results: the intervals</h3>
{report.table(['configuration', 'layout', 'tokens', '(a): % at 64 / 96 / 128 ns', '(a) mean (ns)', '(a) max (ns)', '(b) min (ns)', '(b) p50 (ns)', '(b) p99 (ns)', '(c) p50 (µs)'], t2_rows, num_cols=(2, 4, 5, 6, 7, 8, 9))}
{report.figure(fig_t2a, 'Figure 5. Interval (a), the probe interval. Each bar is one run; the colours show the share of tokens whose interval was 64, 96 or 128 ns. No token had any other value.')}
{report.figure(fig_t2b, 'Figure 6. Interval (b), from atomic start to token load done, as a cumulative distribution: a point (x, y) means y % of tokens took at most x ns. Solid: shared line. Dashed: own lines. One panel per configuration.')}
<h3>Reasoning</h3>
<ol>
<li><b>Where interval (a) ends.</b> The atomic sets scoreboard {sb_base['scoreboard']}. The clock read that makes stamp [40+lane] does not wait for that scoreboard. The first instruction that waits for it comes after the clock read; it is the comparison that uses the slot number. So the GPU reads the clock as soon as the atomic has been <i>sent</i> to the memory system, without waiting for the old value to come back. Interval (a) ends before the red dot in Figure 2. It contains the removal of duplicate destinations, the address computation, sending the atomic, and re-joining the warp's lanes. It does not contain the trip to the L2 cache and back. This holds in all {n_builds} compiled builds.</li>
<li><b>The data agree.</b> Interval (a) takes only the values 64, 96 and 128 ns in all 8 runs{'' if probe_levels_ok else ' (other values present!)'}. It never exceeds {probe_max:.0f} ns, even with 32 SMs and 4,096 tokens, where a loop iteration takes {q(runs[('base',) + c32]['iters'], 50) / 1e3:.0f} µs (median) and the memory system is very busy. If the interval contained the trip to the L2 cache and back, we would expect it to grow or spread out when the memory system is busy. It does not. A fixed sequence of instructions explains three neighbouring clock steps.</li>
<li><b>An upper limit on the round trip.</b> The kernel must have the atomic's value before stamp [5]: each lane that issued an atomic uses the value, then all lanes meet (<code>__syncwarp</code>), then one lane waits for the token's load, then stamp [5] is taken. So interval (b) always contains the round trip. The fastest token in every run had (b) = {load_min:.0f}–{load_min_max:.0f} ns. So, at least for those tokens, the atomic's round trip took at most about {load_min_max:.0f} ns. For a typical token interval (b) is 1–4 µs. Most of that is waiting for the token's 14 KB load, so it says little about the atomic.</li>
<li><b>Layout comparison.</b> The median of (b) differs between the builds by {', '.join(f'{ld_rel[c]:+.1f} %' for c in CONFIGS)} and the median of (c) by {', '.join(f'{it_rel[c]:+.1f} %' for c in CONFIGS)} (configurations in table order). The differences are small and have both signs. If the round trip were much longer with the shared line, interval (b) of the fastest tokens would be longer in that build; it is not ({', '.join(f"{runs[('base',) + c]['to_load'].min():.0f} vs {runs[('padded',) + c]['to_load'].min():.0f}" for c in CONFIGS)} ns, shared vs own lines).</li>
<li><b>A small difference in (a), explained by the code.</b> The mean of (a) is {', '.join(f'{mean_shift[c]:+.1f}' for c in CONFIGS)} ns higher for the own-lines build. The own-lines build has one more instruction inside interval (a) (the multiplication by 32). That is the opposite direction from a hot-spot effect, which would make the <i>shared-line</i> build slower.</li>
</ol>
<div class="finding"><b>Conclusion of Test 2.</b> The per-token probe interval (a), {q(runs[('base',) + c16]['probe'], 50):.0f} ns at the median, is the time to <i>issue</i> the slot atomic, not its round trip: the machine code reads the clock before the atomic's value comes back. The round trip itself is not measured. It is at most about {load_min_max:.0f} ns for the fastest tokens in every run. None of the per-token intervals changes with the counter layout, except a 2–3 ns shift in (a) that comes from one extra instruction in the own-lines build.</div>
<div class="warnbox"><b>Limits of Test 2.</b> The round-trip time of the atomic, and how it grows under load, is still unknown. Measuring it needs a new GPU run with a probe whose clock read depends on the returned value (for example, reading the clock only after an instruction that uses the slot number). The machine-code check uses the builds that are in the compile cache now; the cache keeps every build of the patched kernel by content, and all {n_builds} builds show the same order, but we cannot prove which cache entry each 12 Oct run loaded.</div>

<h2>5. Test 3 · What do the barrier times recorded on SM 0 contain?</h2>
{SRC['t3']}
<p>The dispatch kernel has two barriers between the GPUs: one at the start and one at the end. In each barrier, every GPU adds 1 (every other time: −1) to a <b>barrier word</b> on every GPU, then waits until its own word has reached 4, and then all SMs of the GPU wait for each other (a <b>grid sync</b>). The barrier word is a second place where several atomics hit one address. With four GPUs it receives only 4 adds per barrier. The sweep script planned a variant with one word per sender but did not implement it, because the barrier protocol would have to change on both sides. So Test 3 cannot test the barrier word for contention. It asks what the recorded barrier times contain.</p>
{report.figure(barrier_svg, 'Figure 7. What the barrier stamps on SM 0 enclose. Stamps 1, 2, 9 and 10 are written by thread 0, which belongs to a notify warp. The notify warp reaches stamp 9 long before the sending warps finish.')}
<h3>Steps</h3>
<ol>
<li>In each traced dispatch, thread 0 of every SM writes stamp 1 just before the opening barrier and stamp 2 just after it. It writes stamp 9 just before the closing barrier and stamp 10 just after it. We use SM 0.</li>
<li>Each sending warp writes, after its final store wait, the time it finished. The latest of these on a GPU is <b>"last sending warp done"</b>.</li>
<li>For each GPU and each dispatch we compute: <b>opening wait</b> = stamp 2 − stamp 1; <b>old closing interval</b> = stamp 10 − stamp 9; <b>new closing wait</b> = stamp 10 − last sending warp done.</li>
<li>For each dispatch we also take the <b>smallest wait among the four GPUs</b>. The GPU that reaches the barrier last does not have to wait for any other GPU. Its wait is only the cost of the barrier itself. So the smallest wait is an upper limit on that cost.</li>
</ol>
<h3>What one number means</h3>
<p>"Opening wait = {np.median(runs[('base',) + c16]['open']):.1f} µs" means: on SM 0 of one GPU, {np.median(runs[('base',) + c16]['open']):.1f} µs passed between arriving at the opening barrier and leaving it (median over 4 GPUs × {NREP} dispatches = {NGPU * NREP} values). "Smallest wait {floor_o:.1f} µs" means: in that dispatch, the GPU that waited least waited {floor_o:.1f} µs.</p>
<h3>Results</h3>
{report.table(['configuration', 'layout', 'opening wait, median (µs)', 'opening wait, max (µs)', 'opening: smallest wait among GPUs, per dispatch (µs)', 'old closing interval 9→10, median (µs)', 'new closing wait, median (µs)', 'closing: smallest wait among GPUs, per dispatch (µs)'], t3_rows, num_cols=(2, 3, 5, 6))}
{report.figure(fig_t3, f'Figure 8. Barrier waits on SM 0, one dot per GPU and dispatch (4 GPUs × {NREP} dispatches per run), log scale. Blue: shared line; orange: own lines. Black ticks: the smallest wait among the four GPUs in each dispatch. Dotted line: the median of these smallest waits.')}
<h3>Reasoning</h3>
<ol>
<li><b>The opening wait is mostly waiting for the other GPUs.</b> It ranges from {min(floors_open):.1f} µs to {open_max:,.0f} µs. A GPU that starts the kernel early waits until the last GPU arrives. The traced dispatches have no 10 ms sleep before them (unlike the Kineto measurement of Test 1), so the GPUs can start the kernel far apart. We do not know why the gap sometimes reaches milliseconds; this version of the run script recorded no host timestamps.</li>
<li><b>The layout cannot change the opening wait, yet the medians differ.</b> The opening barrier comes before any slot atomic. Still, the medians are {med_open[c16][0]:.0f} vs {med_open[c16][1]:.0f} µs (16 SMs, 4,096 tokens) and {med_open[c32][0]:.0f} vs {med_open[c32][1]:.0f} µs (32 SMs, 4,096 tokens) for the shared-line and own-lines builds. These differences are pure run-to-run variation. They show that a median over 20 values of this quantity is not a stable number.</li>
<li><b>The cost of the barrier itself.</b> The smallest wait among the four GPUs is below 5 µs in {n_floor_ok} of {n_floor_all} dispatches; its median is {floor_o:.1f} µs, the same in all configurations and both builds. The exceptions are {'; '.join(f"{LAYOUT_NAME[v]}, {cfg(s, t)}, dispatch {i}: {x:.0f} µs" for v, s, t, i, x in odd) or 'none'}. In those dispatches even the GPU that waited least waited much longer. We cannot explain this.</li>
<li><b>The old closing interval is not a barrier time.</b> Thread 0 is in a notify warp. It finishes its count exchange early and writes stamp 9 while the sending warps are still working. Stamp 9 → 10 therefore includes most of the send loop: median {med_close_old[c16]:.0f} µs with 4,096 tokens and 16 SMs. The new closing wait starts when the last sending warp of the GPU is done. Its smallest value among the GPUs has a median of {floor_c:.1f} µs ({nc_floor_ok} of {n_floor_all} dispatches below 5 µs), the same as the opening barrier. Larger values are again waiting for slower GPUs.</li>
</ol>
<div class="finding"><b>Conclusion of Test 3.</b> The barrier times recorded on SM 0 are mostly time spent waiting for other GPUs: for the start of their kernels (opening barrier) or for the end of their send loops (closing barrier). When a GPU does not have to wait for anyone, a barrier costs at most about {floor_o:.1f} µs, for both barriers, both layouts and all configurations. This cost includes the adds to the barrier words, the polling and the grid sync; the test cannot split it further.</div>
<div class="warnbox"><b>Limits of Test 3.</b> Without clock offsets between the GPUs we cannot say which GPU arrived last, only which waited least. The barrier word was not varied, so its contention was not tested. The two dispatches where even the smallest wait was 30–60 µs are unexplained. Only SM 0 was used.</div>

<h2>6. Putting the tests together</h2>
<p>Every number below is repeated from the test named in brackets.</p>
<ol>
<li><b>At four GPUs the slot-counter line is not a hot spot we can measure.</b> The kernel time does not change when each counter gets its own line (Test 1: at most {max_abs_d:.2f} µs and {max_abs_pct:.1f} %, with changing sign). The per-token time from the atomic to the token's load does not change either (Test 2: medians within a few percent, both signs).</li>
<li><b>The earlier "96 ns atomic latency" was the issue time, not the round trip.</b> The probe stops the clock before the value returns (Test 2, machine code). The round trip is at most about {load_min_max:.0f} ns for the fastest tokens (Test 2). Whatever its exact value, it does not depend on the layout enough to change the kernel time (Test 1).</li>
<li><b>The barriers matter more than the counters, mainly through waiting.</b> One barrier costs at most about {floor_o:.1f} µs when nobody has to be waited for (Test 3). With 256 tokens the kernel takes about {t1[(16, 256)]['b_off']:.0f} µs (Test 1), so the two barriers' own cost could be up to about {2 * floor_o / t1[(16, 256)]['b_off'] * 100:.0f} % of it. This is an upper limit, because the {floor_o:.1f} µs includes the grid sync. In the traced dispatches, the waits for other GPUs were much larger than this cost (Test 3).</li>
</ol>

<h2>7. What this means for DeepEP</h2>
{SRC['deepep']}
<ul>
<li><b>The slot counters.</b> DeepEP keeps one counter per destination GPU, next to each other, in the sending GPU's own memory. Every sending warp runs one returning <code>atomicAdd</code> per distinct destination of its token, after removing duplicates. With four GPUs, putting the counters in separate cache lines neither helps nor hurts (Test 1). The question should be asked again with eight or more GPUs, where a token reaches more GPUs and so needs more atomics.</li>
<li><b>Tracing an atomic.</b> To time a returning atomic, the second clock read must come after an instruction that uses the returned value. Otherwise the compiled code reads the clock as soon as the atomic is sent (Test 2). This applies to any probe placed right after an <code>atomicAdd</code> or a load.</li>
<li><b>The barriers.</b> The NVLink barrier gives each GPU's barrier word only one add from each GPU, so with four GPUs it is not an address hot spot. The time that SM 0 spends in a barrier is mostly waiting for other GPUs, and the opening-barrier wait in a single dispatch can be milliseconds when the processes launch the kernel at different times (Test 3).</li>
</ul>

<div class="warnbox"><b>Changes from the earlier version of this report.</b>
<ol>
<li><b>Wrong: "Atomic latency is 96 ns p50 / 96 ns p99 … the returning atomics complete in about 100 ns regardless of layout."</b> The probe's second clock read does not wait for the atomic's value (machine code, Test 2). The 96 ns is the time to issue the atomic. The round trip was not measured; the data only give an upper limit of about {load_min_max:.0f} ns for the fastest tokens.</li>
<li><b>Wrong: "The L2 atomic unit absorbs this rate … without queueing."</b> This was based on the misread probe. Queueing at the L2 was not measured. What the data show is that the layout does not change the kernel time (Test 1) or the per-token intervals (Test 2).</li>
<li><b>Wrong: "Method note: the per-lane atomic timing … is the right way to watch this funnel grow."</b> As built, the probe cannot see the round trip. A probe whose clock read depends on the returned value is needed (Test 2, limits).</li>
<li><b>Wrong: "close barrier µs" (≈ 480–520 µs with 4,096 tokens) was presented as the closing barrier's arrive-to-release time.</b> Stamp 9 is written by a notify warp that finishes early, so the interval contains most of the send loop. It is replaced by "last sending warp done → stamp 10" (Test 3).</li>
<li><b>Misleading: the opening-barrier bars of the two layouts (58 vs 30 µs, 124 vs 66 µs) were shown side by side without comment.</b> The opening barrier comes before any slot atomic, so these differences are run-to-run variation in kernel start times (Test 3).</li>
<li><b>Imprecise: "Kernel time changes by +0.2 % … inside run-to-run noise."</b> The noise had not been measured. Now the probes-on measurement is used as a second comparison; it gives the opposite sign (Test 1). No configuration was repeated, which is listed as a limit.</li>
<li><b>Imprecise: "atomics sampled: 295,595".</b> All lanes of a token share one clock read, so the number of independent samples is the number of tokens ({runs[('base',) + c16]['tokens']:,} for 4,096 tokens), not the number of lanes.</li>
<li><b>Imprecise: "Both stamps are taken by the lane that issued the atomic."</b> The start stamp is lane 0's clock read; the end stamp is read by all lanes at one instruction. In practice the values are the same for all lanes.</li>
<li><b>Removed: the methodology described a clock-offset measurement around each traced dispatch.</b> The E3 result files contain no clock offsets; that step was added to the run script after E3 ran.</li>
<li><b>Removed: speculation without data</b> ("all of them serialise at one L2 slice", "hashed to (probably) four slices", "72 ranks would put nine lines' worth of counters in one", "free insurance"), and references to other experiments' results without their numbers.</li>
<li><b>Changed:</b> the report is now organised as three tests (kernel time, per-token intervals, barriers), each with steps, the meaning of its numbers, reasoning and limits.</li>
</ol></div>
'''
meta = f"experiment E3 · {len(runs)} runs on {TIMES[0][:10]} · 4 × H100 on host GPUs 4–7 · scripts: e3_sweep.py, common/apply_trace_patch.py (--pad-counters), common/run_dispatch.py, e3_sass_check.py, e3_analyze.py"
html_out = report.page('E3 · Does sharing one cache line between the slot counters slow down dispatch?',
                       'DeepEP gives each sending warp a slot number with a returning atomicAdd on one of four counters that sit in one cache line. E3 moves each counter to its own line and compares kernel time, per-token timings and barrier times.',
                       meta, body)
open(os.path.join(HERE, 'report.html'), 'w').write(html_out)
print('wrote', os.path.join(HERE, 'report.html'), 'with', len(runs), 'runs')
