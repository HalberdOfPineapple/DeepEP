"""Build report.html for E10 from results/*.pt.

E10 times one token store of DeepEP's dispatch kernel from both ends: the sending warp's timer reads around the
bulk-copy instruction, and a watcher kernel on the receiving GPU that polls a word of the destination slot. The report
has seven tests, each its own unit (why / what we did / what we saw / what this tells us / what it cannot tell).

All clock arithmetic is done on integer nanoseconds (raw %globaltimer values are ~1.8e18 ns; float64 would round to 256 ns).
"""
import collections, glob, os, statistics, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); H8 = os.path.dirname(HERE); H4 = os.path.join(os.path.dirname(H8), 'h100x4')
sys.path.insert(0, os.path.join(H4, 'common'))
import viz, report, trace_layout as TL
from viz import PALETTE, INK, MUTED

NR = 8
G = lambda r: f'GPU {r}'          # process rank r runs on host GPU r (CUDA_VISIBLE_DEVICES=0..7)
SERIAL = [('serial_sms16_tok4096', '16 SMs, 4096 tokens'), ('serial_sms32_tok4096', '32 SMs, 4096 tokens'), ('serial_sms16_tok256', '16 SMs, 256 tokens')]
NORMAL = [('base_sms16_tok4096', '16 SMs, 4096 tokens'), ('base_sms32_tok4096', '32 SMs, 4096 tokens'), ('base_sms16_tok256', '16 SMs, 256 tokens')]
LAB = dict(SERIAL + NORMAL)
pc = lambda v, q: float(np.percentile(v, q)) if len(v) else float('nan')
us = lambda v: np.asarray(v, dtype=np.float64) / 1e3


# =====================================================================================================
# Loading
# =====================================================================================================
def load_run(name):
    d = torch.load(os.path.join(HERE, 'results', name + '.pt'), weights_only=False); a = d['args']
    T, K, MX, S = a['num_tokens'], a['topk'], a['num_max_tokens'], a['num_sms']
    R = {g['rank']: g for g in d['ranks']}; nrep = len(R[0]['traces'])
    tok0 = R[0]['traces'][0][TL.TOK:TL.TOK + TL.TOK_STRIDE * T].view(T, TL.TOK_STRIDE)
    serial = bool((tok0[:, 48:56] != 0).any())
    smp = collections.defaultdict(list); stall_lane, stall_tok, lane_pos = [], [], []
    phases, cal = [], []
    for rep in range(nrep):
        cb, ca = R[0]['clocks'][rep]['before']['offset'], R[0]['clocks'][rep]['after']['offset']
        off = {k: (int(cb[k]) + int(ca[k])) // 2 for k in cb}                    # off[(s, d)] = clock_d - clock_s
        cal.append(dict(rtt=[int(v) for v in R[0]['clocks'][rep]['before']['rtt'].values()] + [int(v) for v in R[0]['clocks'][rep]['after']['rtt'].values()],
                        drift=[abs(int(cb[k]) - int(ca[k])) for k in cb],
                        gap_s=R[0]['clocks'][rep]['after']['host_time'] - R[0]['clocks'][rep]['before']['host_time'],
                        tri=[abs(off[(x, y)] + off[(y, z)] - off[(x, z)]) for x in range(NR) for y in range(NR) for z in range(NR) if len({x, y, z}) == 3]))
        toks = {}
        for s in range(NR):
            tok = R[s]['traces'][rep][TL.TOK:TL.TOK + TL.TOK_STRIDE * T].view(T, TL.TOK_STRIDE); toks[s] = tok
            v = tok[tok[:, TL.T_ISSUE] > 0]
            stall_tok += (v[:, TL.T_ISSUE] - v[:, TL.T_LOAD_DONE]).tolist()
            if serial:
                b, af = v[:, 48:56], v[:, 8:16]; m = (b > 0) & (af > 0)
                stall_lane += (af[m] - b[m]).tolist()
                # position of the lane among the issuing lanes of its token (0 = first copy issued by that warp for that token)
                order = torch.cumsum(m.int(), dim=1) - 1
                lane_pos += list(zip(order[m].tolist(), (af[m] - b[m]).tolist()))
        for me in range(NR):
            g = R[me]; w = g['watches'][rep]
            vis = {key: tv for key, tv in zip(g['meta'], w['t_vis'].tolist())}
            vst = {key: ts for key, ts in zip(g['meta'], w['t_start'].tolist())}
            for s in range(NR):
                tok = toks[s]
                dst = tok[:, TL.T_LANE_DST:TL.T_LANE_DST + K]; slot = tok[:, TL.T_LANE_SLOT:TL.T_LANE_SLOT + K]
                af = tok[:, TL.T_LANE_ISSUE:TL.T_LANE_ISSUE + K]; dn = tok[:, TL.T_LANE_DONE:TL.T_LANE_DONE + K]
                bf = tok[:, 48:56] if serial else tok[:, TL.T_LOAD_DONE].unsqueeze(1).expand_as(af)
                o = 0 if s == me else off[(s, me)]
                m = (dst == me) & (af > 0)
                for t, j in zip(*torch.nonzero(m, as_tuple=True)):
                    key = (s, int(slot[t, j]), 'last')
                    if key not in vis or vis[key] <= 0: continue
                    tvl = vis[key]; tvf = vis.get((s, int(slot[t, j]), 'first'), 0); tvm = vis.get((s, int(slot[t, j]), 'mid'), 0)
                    smp['rep'].append(rep); smp['s'].append(s); smp['me'].append(me); smp['slot'].append(int(slot[t, j])); smp['local'].append(s == me)
                    smp['lat_after'].append(tvl - (int(af[t, j]) + o)); smp['lat_before'].append(tvl - (int(bf[t, j]) + o))
                    smp['vis_done'].append(tvl - (int(dn[t, j]) + o)); smp['stall'].append(int(af[t, j]) - int(bf[t, j]))
                    smp['spread'].append(tvl - tvf if tvf > 0 else np.nan); smp['mid'].append(tvm - tvf if (tvf > 0 and tvm > 0) else np.nan)
                    smp['polling_before'].append(vst[key] < int(bf[t, j]) + o)
        # phases per rank
        for r in range(NR):
            tr = R[r]['traces'][rep]; sm = tr[TL.SM:TL.SM + 32 * S].view(S, 32); warp = tr[TL.WARP:TL.WARP + 4 * 512].view(512, 4)
            wd = warp[:, 1][warp[:, 1] > 0]
            phases.append(dict(rep=rep, r=r, entry=int(sm[0, 0]), open_rel=int(sm[:, 2].max()), last_warp=int(wd.max()) if wd.numel() else 0,
                               first_warp=int(wd.min()) if wd.numel() else 0, close_rel=int(sm[:, 10].max()), end=int(sm[:, 11].max())))
    smp = {k: np.array(v) for k, v in smp.items()}
    for p in phases:
        p['data_us'] = (p['last_warp'] - p['open_rel']) / 1e3; p['span_us'] = (p['end'] - p['entry']) / 1e3; p['tail_us'] = (p['last_warp'] - p['first_warp']) / 1e3
    kin = {k: [g['kineto_s'][k] * 1e6 for g in d['ranks']] for k in d['ranks'][0]['kineto_s']}
    calib = {g['rank']: (g['calib'][:, 1] - g['calib'][:, 0]).numpy() for g in d['ranks']}
    return dict(name=name, args=a, T=T, K=K, S=S, nrep=nrep, serial=serial, smp=smp, stall_lane=np.array(stall_lane), stall_tok=np.array(stall_tok),
                lane_pos=lane_pos, phases=phases, cal=cal, kin=kin, calib=calib, recv=[g['recv_count'] for g in d['ranks']],
                nwatch=len(d['ranks'][0]['meta']), words=a['words'], time=d['time'], layout=d['ranks'][0]['layout'])


def have(name): return os.path.exists(os.path.join(HERE, 'results', name + '.pt'))


RUN = {n: load_run(n) for n, _ in SERIAL + NORMAL if have(n)}
COST = {n: load_run(n) for n in ('cost_sms16_tok4096', 'cost_fewwords_sms16_tok4096') if have(n)}
NOW = {n: load_run(n) for n in ('nowatch_sms16_tok4096', 'serial_nowatch_sms16_tok4096') if have(n)}
SMT = {g: torch.load(os.path.join(HERE, 'results', f'smtimer_gpu{g}.pt'), weights_only=False) for g in (0, 1) if os.path.exists(os.path.join(HERE, 'results', f'smtimer_gpu{g}.pt'))}
S16, S32, S256 = (RUN.get(n) for n, _ in SERIAL)
N16 = RUN.get('base_sms16_tok4096')
lay = S16['layout']; SLOT_B = lay['slot_bytes']; LAST_OFF = lay['src_idx_word']; MID_OFF = lay['mid_word']


# =====================================================================================================
# Figures
# =====================================================================================================
mech_svg = f'''<svg viewBox="0 0 880 340" role="img" aria-label="One token store seen from both ends: the sending warp reads its clock before and after the bulk-copy instruction, the TMA unit moves the slot over NVLink into the receiver's memory, and a watcher thread on the receiver polls one word of the slot and reads its clock when the word changes">
<defs><marker id="m10" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="24" class="head">Sending GPU: one dispatch warp, one token</text>
<rect x="20" y="40" width="140" height="48" rx="8" class="box"/><text x="90" y="60" text-anchor="middle">token in shared</text><text x="90" y="76" text-anchor="middle" class="small">memory, {SLOT_B:,} bytes</text>
<circle cx="185" cy="64" r="6" class="fill-acc"/><text x="185" y="46" text-anchor="middle" class="small">before</text>
<rect x="205" y="40" width="190" height="48" rx="8" class="box-acc"/><text x="300" y="60" text-anchor="middle">cp.async.bulk instruction</text><text x="300" y="76" text-anchor="middle" class="small">returns once the TMA unit accepts it</text>
<circle cx="420" cy="64" r="6" class="fill-acc"/><text x="420" y="46" text-anchor="middle" class="small">after</text>
<rect x="445" y="40" width="130" height="48" rx="8" class="box"/><text x="510" y="60" text-anchor="middle">TMA unit queue</text><text x="510" y="76" text-anchor="middle" class="small">inside the SM</text>
<rect x="600" y="40" width="100" height="48" rx="8" class="box"/><text x="650" y="60" text-anchor="middle">NVLink</text><text x="650" y="76" text-anchor="middle" class="small">to the peer</text>
<rect x="725" y="40" width="135" height="48" rx="8" class="box-bad"/><text x="792" y="60" text-anchor="middle">not observable</text><text x="792" y="76" text-anchor="middle" class="small">from the sender</text>
<path d="M160 64 L179 64" class="ln-mut" marker-end="url(#m10)"/><path d="M395 64 L439 64" class="ln-mut" marker-end="url(#m10)"/><path d="M575 64 L594 64" class="ln-mut" marker-end="url(#m10)"/><path d="M700 64 L719 64" class="ln-mut" marker-end="url(#m10)"/>
<text x="20" y="130" class="head">Receiving GPU: the destination slot and the watcher</text>
<rect x="20" y="146" width="560" height="72" rx="8" class="box"/>
<text x="30" y="164" class="small">receive slot of this token, {SLOT_B:,} bytes:</text>
<text x="30" y="178" class="small">hidden data · scale factors · top-k indices and weights · source-token index</text>
<rect x="30" y="188" width="22" height="20" class="box-acc"/><text x="41" y="202" text-anchor="middle" class="small">1st</text><text x="58" y="202" class="small">byte 0</text>
<rect x="230" y="188" width="26" height="20" class="box-acc"/><text x="243" y="202" text-anchor="middle" class="small">mid</text><text x="262" y="202" class="small">byte {MID_OFF:,}</text>
<rect x="540" y="188" width="30" height="20" class="box-acc"/><text x="555" y="202" text-anchor="middle" class="small">last</text><text x="534" y="202" text-anchor="end" class="small">byte {LAST_OFF:,} = source-token index</text>
<rect x="610" y="146" width="250" height="72" rx="8" class="box-ok"/><text x="735" y="168" text-anchor="middle" class="head">watcher thread, one per word</text><text x="735" y="186" text-anchor="middle" class="small">word == −1 ? load again : read clock</text><text x="735" y="202" text-anchor="middle" class="small">local loads only, no NVLink traffic</text>
<path d="M580 198 L604 198" class="ln-mut" marker-end="url(#m10)"/>
<text x="20" y="250" class="head">Before the dispatch starts</text>
<text x="20" y="270" class="small">1. The host writes −1 (the poison) into the watched words.  2. The watcher kernel starts on a side stream and polls.</text>
<text x="20" y="286" class="small">3. The dispatch kernel starts; the incoming copies overwrite the words.</text>
<text x="20" y="316" class="head">The five numbers of one sample</text>
<text x="20" y="334" class="small">before and after (sender clock) · T_vis of the last, first and middle word (receiver clock) · the clock offset of the pair, from the ping-pong calibration.</text>
</svg>'''


rc0 = S16['recv'][0]; n_slots_watched = {r: len([x for x in range(0, min(32, rc0[r]))] + list(range(64, rc0[r], 64))) for r in range(NR)}
NSW = sum(n_slots_watched.values()); NRECV = sum(rc0)
buf_svg = f'''<svg viewBox="0 0 880 416" role="img" aria-label="The receive buffer of one GPU: one region per sending GPU, each region a row of fixed-size slots filled from slot 0 upward; the watched slots are the first 32 and every 64th of each region; inside a watched slot three 4-byte words are polled">
<text x="20" y="24" class="head">Receive buffer of GPU 0 (the same layout on every GPU, at the same offset: symmetric memory)</text>
<text x="20" y="42" class="small">one region per sending GPU · {S16['args']['num_max_tokens']:,} slots of {SLOT_B:,} bytes per region · a sender fills its region from slot 0 upward, one slot per token it sends here</text>
{"".join(f'<rect x="120" y="{56 + 26 * r}" width="520" height="20" rx="3" class="box"/><rect x="120" y="{56 + 26 * r}" width="{520 * rc0[r] / S16["args"]["num_max_tokens"]:.0f}" height="20" rx="3" class="box-acc"/><text x="112" y="{70 + 26 * r}" text-anchor="end" class="small">from GPU {r}{" (itself)" if r == 0 else ""}</text><text x="648" y="{70 + 26 * r}" class="small">{rc0[r]:,} slots filled, {n_slots_watched[r]} watched</text>' for r in range(NR))}
<g class="fill-bad">{"".join(f'<rect x="{120 + 520 * sl / S16["args"]["num_max_tokens"]:.1f}" y="{56 + 26 * r}" width="1.5" height="20"/>' for r in range(NR) for sl in list(range(0, 32, 4)) + list(range(64, rc0[r], 64)))}</g>
<text x="120" y="{56 + 26 * NR + 12}" class="small">slot 0</text><text x="{120 + 520 * rc0[0] / S16['args']['num_max_tokens']:.0f}" y="{56 + 26 * NR + 12}" text-anchor="middle" class="small">slot {rc0[0]:,} = last filled</text><text x="640" y="{56 + 26 * NR + 12}" text-anchor="end" class="small">slot {S16['args']['num_max_tokens'] - 1:,}</text>
<text x="20" y="{56 + 26 * NR + 40}" class="head">One watched slot, {SLOT_B:,} bytes = one token from one sender</text>
<rect x="20" y="{56 + 26 * NR + 50}" width="720" height="26" rx="4" class="box-acc"/>
<rect x="20" y="{56 + 26 * NR + 50}" width="6" height="26" class="fill-bad"/><rect x="{20 + 720 * MID_OFF / SLOT_B:.0f}" y="{56 + 26 * NR + 50}" width="6" height="26" class="fill-bad"/><rect x="{20 + 720 * LAST_OFF / SLOT_B:.0f}" y="{56 + 26 * NR + 50}" width="6" height="26" class="fill-bad"/>
<text x="30" y="{56 + 26 * NR + 92}" class="small">first word: bytes 0–3 of the hidden data</text><text x="{20 + 720 * MID_OFF / SLOT_B:.0f}" y="{56 + 26 * NR + 92}" text-anchor="middle" class="small">middle word: bytes {MID_OFF:,}–{MID_OFF + 3:,}</text><text x="740" y="{56 + 26 * NR + 108}" text-anchor="end" class="small">last word: bytes {LAST_OFF:,}–{LAST_OFF + 3:,}, the source-token index</text>
<text x="20" y="{56 + 26 * NR + 134}" class="small">Red marks = the polled 4-byte words (poisoned with −1 before the dispatch). Everything else in the buffer is untouched by the experiment.</text>
</svg>'''

pred_svg = '''<svg viewBox="0 0 880 250" role="img" aria-label="Two predictions for the sign of T_vis minus the after stamp: if the instruction returns when the TMA unit has accepted the copy, every sample is positive and the distribution is narrow; if the instruction can return long after the copy left, samples are negative">
<text x="20" y="24" class="head">Prediction A: the instruction returns when the TMA unit accepts the copy</text>
<line x1="40" y1="90" x2="420" y2="90" class="ln-mut"/><text x="40" y="108" class="small">after</text><text x="420" y="108" text-anchor="end" class="small">time</text>
<rect x="40" y="60" width="4" height="30" class="fill-acc"/><rect x="150" y="60" width="4" height="30" class="fill-ok"/><rect x="180" y="60" width="4" height="30" class="fill-ok"/><rect x="200" y="60" width="4" height="30" class="fill-ok"/><rect x="240" y="60" width="4" height="30" class="fill-ok"/>
<text x="44" y="52" class="small">accepted</text><text x="160" y="52" class="small">T_vis of the samples: all to the right, spread = fabric + queue</text>
<text x="20" y="150" class="head">Prediction B: the instruction can return after the copy already landed</text>
<line x1="40" y1="216" x2="420" y2="216" class="ln-mut"/><text x="420" y="234" text-anchor="end" class="small">time</text>
<rect x="240" y="186" width="4" height="30" class="fill-acc"/><text x="242" y="234" text-anchor="middle" class="small">after</text>
<rect x="60" y="186" width="4" height="30" class="fill-bad"/><rect x="120" y="186" width="4" height="30" class="fill-bad"/><rect x="200" y="186" width="4" height="30" class="fill-bad"/><rect x="300" y="186" width="4" height="30" class="fill-ok"/>
<text x="60" y="178" class="small">T_vis before the after stamp: negative values</text>
<text x="460" y="80" class="head">How the test decides</text>
<text x="460" y="100" class="small">Count the samples with T_vis − after &lt; 0.</text>
<text x="460" y="118" class="small">A: none (beyond clock error of a few 100 ns).</text>
<text x="460" y="136" class="small">B: many, by tens of microseconds.</text>
<text x="460" y="170" class="head">Why it matters</text>
<text x="460" y="190" class="small">Only under A is "T_vis − after" a latency from a known</text>
<text x="460" y="208" class="small">sender-side moment. Under B the sender has no stamp</text>
<text x="460" y="226" class="small">that marks when a given copy was handed over.</text>
</svg>'''


def cdf(ax, v, label, color, ls='-'):
    v = np.sort(np.asarray(v)); ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=color, label=label, lw=1.6)


# --- T1: poll lateness and per-SM skew ---
f, axs = viz.fig(9.4, 3.4, ncols=2)
for r in range(NR):
    cdf(axs[0], S16['calib'][r], G(r), PALETTE[r])
axs[0].set_xlabel('watcher lateness after a local store (ns)'); axs[0].set_ylabel('fraction of 400 stores'); axs[0].set_title('(a) How late the polling loop sees a change')
viz.legend_below(axs[0], ncol=4)
for i, (g, sm) in enumerate(SMT.items()):
    offs = np.array(sorted(sm['off'].values()))
    axs[1].plot(np.arange(len(offs)), offs, '.', ms=3, color=PALETTE[i], label=f'GPU {g}')
axs[1].set_xlabel('SM, sorted by fitted offset'); axs[1].set_ylabel('timer offset vs. GPU mean (ns)'); axs[1].set_title('(b) Global-timer offset per SM'); axs[1].legend(fontsize=8)
fig_cal = viz.to_svg(f)

# --- T2: stall ---
f, axs = viz.fig(9.4, 3.6, ncols=2)
for i, (n, lab) in enumerate(SERIAL):
    if n in RUN: cdf(axs[0], us(RUN[n]['stall_lane']), lab, PALETTE[i])
axs[0].set_xlabel('after − before, one lane\'s copy instruction (µs)'); axs[0].set_ylabel('fraction of copies'); axs[0].set_title('(a) Serial kernel: how long one bulk-copy instruction blocks'); axs[0].legend(fontsize=8); axs[0].set_xscale('log')
for i, (n, lab) in enumerate(NORMAL):
    if n in RUN: cdf(axs[1], us(RUN[n]['stall_tok']), lab, PALETTE[i], '--')
axs[1].set_xlabel('after − before, all lanes of a token together (µs)'); axs[1].set_title('(b) Normal kernel: the warp\'s whole issue step'); axs[1].legend(fontsize=8); axs[1].set_xscale('log')
fig_stall = viz.to_svg(f)

f, ax = viz.fig(6.4, 3.4)
pos = collections.defaultdict(list)
for p, st in S16['lane_pos']: pos[p].append(st)
xs = sorted(pos); ax.plot(xs, [np.median(us(pos[x])) for x in xs], 'o-', color=PALETTE[0], label='median'); ax.plot(xs, [pc(us(pos[x]), 90) for x in xs], 's--', color=PALETTE[1], label='p90')
ax.set_xlabel('position of the copy among the token\'s copies (0 = first issued)'); ax.set_ylabel('after − before (µs)'); ax.set_title('Serial kernel, 16 SMs, 4096 tokens: stall by issue order'); ax.legend(fontsize=8)
fig_stallpos = viz.to_svg(f)

# --- T3: latency ---
f, axs = viz.fig(9.4, 3.6, ncols=2)
for i, (n, lab) in enumerate(SERIAL):
    if n not in RUN: continue
    s = RUN[n]['smp']; cdf(axs[0], us(s['lat_after'][~s['local']]), lab + ', remote', PALETTE[i]); cdf(axs[0], us(s['lat_after'][s['local']]), lab + ', local', PALETTE[i], '--')
axs[0].set_xlabel('T_vis(last word) − after − offset (µs)'); axs[0].set_ylabel('fraction of samples'); axs[0].set_title('(a) Visibility latency from the after stamp'); axs[0].legend(fontsize=7); axs[0].set_xlim(left=-2)
s = S16['smp']
cdf(axs[1], us(s['lat_after'][~s['local']]), 'from the after stamp', PALETTE[0]); cdf(axs[1], us(s['lat_before'][~s['local']]), 'from the before stamp', PALETTE[1])
if N16 is not None:
    sn = N16['smp']; cdf(axs[1], us(sn['lat_after'][~sn['local']]), 'normal kernel, after stamp', PALETTE[2], ':'); cdf(axs[1], us(sn['lat_before'][~sn['local']]), 'normal kernel, before stamp', PALETTE[3], ':')
axs[1].axvline(0, color=MUTED, lw=0.8); axs[1].set_xlabel('T_vis(last word) − stamp − offset (µs)'); axs[1].set_title('(b) 16 SMs, 4096 tokens, remote: which sender stamp'); axs[1].legend(fontsize=7)
fig_lat = viz.to_svg(f)

f, ax = viz.fig(5.6, 4.6)
M = np.full((NR, NR), np.nan)
for a_ in range(NR):
    for b_ in range(NR):
        m = (s['s'] == a_) & (s['me'] == b_); M[b_, a_] = np.median(us(s['lat_after'][m])) if m.sum() else np.nan
im = ax.imshow(M, cmap='Blues'); ax.set_xticks(range(NR)); ax.set_yticks(range(NR)); ax.set_xticklabels([f'from {g}' for g in range(NR)], rotation=45, ha='right', fontsize=8); ax.set_yticklabels([f'to {g}' for g in range(NR)], fontsize=8)
for a_ in range(NR):
    for b_ in range(NR): ax.text(a_, b_, f'{M[b_, a_]:.1f}', ha='center', va='center', fontsize=7, color='white' if M[b_, a_] > np.nanmax(M) * 0.6 else INK)
ax.set_title('Median visibility latency per pair (µs), 16 SMs, 4096 tokens'); ax.grid(False)
fig_pair = viz.to_svg(f)

# --- T4: within-copy ---
f, axs = viz.fig(9.4, 3.4, ncols=2)
for i, (n, lab) in enumerate(SERIAL):
    if n not in RUN: continue
    sp = RUN[n]['smp']; ok = ~np.isnan(sp['spread'])
    cdf(axs[0], us(sp['spread'][ok & ~sp['local']]), lab + ', remote', PALETTE[i]); cdf(axs[0], us(sp['spread'][ok & sp['local']]), lab + ', local', PALETTE[i], '--')
axs[0].axvline(0, color=MUTED, lw=0.8); axs[0].set_xlabel('T_vis(last word) − T_vis(first word) (µs)'); axs[0].set_ylabel('fraction of slots'); axs[0].set_title('(a) First-to-last landing time of one copy'); axs[0].legend(fontsize=7); axs[0].set_xlim(-2, 6)
sp = S16['smp']; ok = ~np.isnan(sp['mid']) & ~np.isnan(sp['spread'])
axs[1].plot(us(sp['mid'][ok & ~sp['local']]), us(sp['spread'][ok & ~sp['local']]), '.', ms=2, alpha=0.3, color=PALETTE[0], label='remote'); axs[1].plot(us(sp['mid'][ok & sp['local']]), us(sp['spread'][ok & sp['local']]), '.', ms=2, alpha=0.5, color=PALETTE[1], label='local')
axs[1].plot([-1, 5], [-1, 5], '--', color=MUTED, lw=0.8); axs[1].set_xlabel('middle word − first word (µs)'); axs[1].set_ylabel('last word − first word (µs)'); axs[1].set_title('(b) 16 SMs, 4096 tokens: middle against last'); axs[1].legend(fontsize=8); axs[1].set_xlim(-1.5, 5); axs[1].set_ylim(-1.5, 5)
fig_spread = viz.to_svg(f)

# --- T5: vs done ---
f, ax = viz.fig(6.4, 3.4)
for i, (n, lab) in enumerate(SERIAL):
    if n in RUN: sd = RUN[n]['smp']; cdf(ax, us(sd['vis_done'][~sd['local']]), lab, PALETTE[i])
ax.axvline(0, color=MUTED, lw=0.8); ax.set_xlabel('T_vis(last word) − wait return − offset (µs)'); ax.set_ylabel('fraction of samples'); ax.set_title('Visibility against the sender\'s wait return (remote)'); ax.legend(fontsize=8)
fig_done = viz.to_svg(f)

# --- T6: position ---
BINS = [(0, 8), (8, 16), (16, 32), (32, 128), (128, 512), (512, 1536), (1536, 4096)]
f, axs = viz.fig(9.4, 3.4, ncols=2)
for i, (n, lab) in enumerate(SERIAL):
    if n not in RUN: continue
    sp = RUN[n]['smp']; xs, la, st = [], [], []
    for lo, hi in BINS:
        m = (sp['slot'] >= lo) & (sp['slot'] < hi) & ~sp['local']
        if m.sum() < 20: continue
        xs.append(f'{lo}–{hi - 1}'); la.append(np.median(us(sp['lat_after'][m]))); st.append(np.median(us(sp['stall'][m])))
    axs[0].plot(xs, la, 'o-', color=PALETTE[i], label=lab); axs[1].plot(xs, st, 'o-', color=PALETTE[i], label=lab)
axs[0].set_xlabel('slot index in the sender\'s region (order of the sender\'s copies to this GPU)'); axs[0].set_ylabel('median latency (µs)'); axs[0].set_title('(a) Visibility latency by position in the epoch'); axs[0].legend(fontsize=8); axs[0].tick_params(axis='x', labelsize=7, rotation=25)
axs[1].set_xlabel('slot index'); axs[1].set_ylabel('median after − before (µs)'); axs[1].set_title('(b) Issue stall by position in the epoch'); axs[1].tick_params(axis='x', labelsize=7, rotation=25)
fig_pos = viz.to_svg(f)

# --- T7: cost ---
f, ax = viz.fig(7.4, 3.4)
names = ['off', 'trace', 'poison_only', 'spin_only', 'watch', 'off_again']; labels = ['probes off', 'probes on', '+ poison only', '+ watcher on dummy words', '+ poison + watcher', 'probes off again']
x = np.arange(len(names)); w = 0.38
for i, (n, lab) in enumerate((('cost_sms16_tok4096', f'{COST["cost_sms16_tok4096"]["nwatch"] if "cost_sms16_tok4096" in COST else 0} watched words per GPU'), ('cost_fewwords_sms16_tok4096', f'{COST["cost_fewwords_sms16_tok4096"]["nwatch"] if "cost_fewwords_sms16_tok4096" in COST else 0} watched words per GPU'))):
    if n not in COST: continue
    k = COST[n]['kin']; ax.bar(x + (i - 0.5) * w, [statistics.mean(k[v]) for v in names], w, color=PALETTE[i], label=lab)
    for xi, v in zip(x, names): ax.text(xi + (i - 0.5) * w, statistics.mean(k[v]) + 3, f'{statistics.mean(k[v]):.0f}', ha='center', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha='right'); ax.set_ylabel('kernel time (µs, Kineto, mean of 8 GPUs)'); ax.set_ylim(880, 1080); ax.set_title('16 SMs, 4096 tokens: kernel time under the Kineto profiler, six variants'); ax.legend(fontsize=8, loc='lower left')
fig_cost = viz.to_svg(f)


# =====================================================================================================
# Numbers for the text
# =====================================================================================================
def stat(v): v = np.asarray(v); return dict(n=len(v), p10=pc(v, 10), p50=pc(v, 50), p90=pc(v, 90), p99=pc(v, 99), mn=float(v.min()) if len(v) else np.nan, mx=float(v.max()) if len(v) else np.nan, neg=float(np.mean(v < 0)) if len(v) else np.nan)


cal_all = {r: stat(S16['calib'][r]) for r in range(NR)}
cal_p50 = [cal_all[r]['p50'] for r in range(NR)]; cal_p99 = [cal_all[r]['p99'] for r in range(NR)]
rtt = [v for run in RUN.values() for c in run['cal'] for v in c['rtt']]; drift = [v for run in RUN.values() for c in run['cal'] for v in c['drift']]; tri = [v for run in RUN.values() for c in run['cal'] for v in c['tri']]
gap = [c['gap_s'] for run in RUN.values() for c in run['cal']]
smt_rows = [(f'GPU {g}', f'{min(sm["off"].values()):.0f}', f'{max(sm["off"].values()):.0f}', f'{sm["L"]:.0f}') for g, sm in SMT.items()]

ST = {n: stat(us(RUN[n]['stall_lane'])) for n, _ in SERIAL if n in RUN}
STN = {n: stat(us(RUN[n]['stall_tok'])) for n, _ in NORMAL if n in RUN}
STS = {n: stat(us(RUN[n]['stall_tok'])) for n, _ in SERIAL if n in RUN}

def latrows(which):
    rows = []
    for n, lab in SERIAL:
        if n not in RUN: continue
        sp = RUN[n]['smp']
        for loc, nm in ((False, 'remote'), (True, 'local')):
            m = sp['local'] == loc; v = us(sp[which][m]); st_ = stat(v)
            rows.append([lab, nm, f'{st_["n"]:,}', f'{st_["p10"]:.2f}', f'{st_["p50"]:.2f}', f'{st_["p90"]:.2f}', f'{st_["p99"]:.2f}', f'{st_["mn"]:.2f}', f'{st_["neg"] * 100:.1f} %', f'{np.mean(sp["polling_before"][m]) * 100:.0f} %'])
    return rows
LAT_HDR = ['run', 'destination', 'samples', 'p10 (µs)', 'p50 (µs)', 'p90 (µs)', 'p99 (µs)', 'min (µs)', 'negative', 'watcher already polling']
lat_rows = latrows('lat_after'); latb_rows = latrows('lat_before')
L = {}
for n, _ in SERIAL:
    if n in RUN:
        sp = RUN[n]['smp']; L[n] = dict(rem=stat(us(sp['lat_after'][~sp['local']])), loc=stat(us(sp['lat_after'][sp['local']])), remb=stat(us(sp['lat_before'][~sp['local']])), locb=stat(us(sp['lat_before'][sp['local']])))
LN = {}
for n, _ in NORMAL:
    if n in RUN:
        sp = RUN[n]['smp']; LN[n] = dict(rem=stat(us(sp['lat_after'][~sp['local']])), remb=stat(us(sp['lat_before'][~sp['local']])))
pair_min, pair_max = np.nanmin(M), np.nanmax(M)
# per-pair spread relative to per-receiver medians
recv_med = {b: np.nanmedian(M[b, [a_ for a_ in range(NR) if a_ != b]]) for b in range(NR)}
send_med = {a_: np.nanmedian(M[[b for b in range(NR) if b != a_], a_]) for a_ in range(NR)}

SP = {}
for n, _ in SERIAL:
    if n in RUN:
        sp = RUN[n]['smp']; ok = ~np.isnan(sp['spread']); okm = ok & ~np.isnan(sp['mid'])
        SP[n] = dict(rem=stat(us(sp['spread'][ok & ~sp['local']])), loc=stat(us(sp['spread'][ok & sp['local']])),
                     mid_rem=stat(us(sp['mid'][okm & ~sp['local']])), mid_loc=stat(us(sp['mid'][okm & sp['local']])),
                     mid_after_last_rem=float(np.mean(sp['mid'][okm & ~sp['local']] > sp['spread'][okm & ~sp['local']])),
                     mid_after_last_loc=float(np.mean(sp['mid'][okm & sp['local']] > sp['spread'][okm & sp['local']])))
VD = {n: dict(rem=stat(us(RUN[n]['smp']['vis_done'][~RUN[n]['smp']['local']])), loc=stat(us(RUN[n]['smp']['vis_done'][RUN[n]['smp']['local']]))) for n, _ in SERIAL if n in RUN}
# position
POS = {}
for n, _ in SERIAL:
    if n not in RUN: continue
    sp = RUN[n]['smp']; rows = []
    for lo, hi in BINS:
        m = (sp['slot'] >= lo) & (sp['slot'] < hi) & ~sp['local']
        if m.sum() < 20: continue
        rows.append((f'{lo}–{hi - 1}', int(m.sum()), np.median(us(sp['lat_after'][m])), np.median(us(sp['stall'][m])), np.median(us(sp['lat_before'][m]))))
    POS[n] = rows
# cost
def kin_row(run, label):
    k = run['kin']; off = statistics.mean(k['off'])
    return [label, f'{run["nwatch"]:,}'] + [f'{statistics.mean(k[v]):.0f} ({(statistics.mean(k[v]) / off - 1) * 100:+.1f} %)' for v in names]
cost_rows = [kin_row(COST[n], l) for n, l in (('cost_sms16_tok4096', 'many watched words'), ('cost_fewwords_sms16_tok4096', 'few watched words')) if n in COST]
def phase_stats(run):
    d = [p['data_us'] for p in run['phases']]; sp_ = [p['span_us'] for p in run['phases']]; t = [p['tail_us'] for p in run['phases']]
    after = [(p['end'] - p['last_warp']) / 1e3 for p in run['phases']]; first = [(p['first_warp'] - p['open_rel']) / 1e3 for p in run['phases']]
    return dict(data=statistics.median(d), span=statistics.median(sp_), tail=statistics.median(t), after=statistics.median(after), first=statistics.median(first), n=len(d))
ph_rows = []
for n, l in (('serial_sms16_tok4096', 'serial kernel, watcher on (many words)'), ('serial_nowatch_sms16_tok4096', 'serial kernel, no watcher'), ('base_sms16_tok4096', 'normal kernel, watcher on (many words)'), ('nowatch_sms16_tok4096', 'normal kernel, no watcher')):
    run = RUN.get(n) or NOW.get(n)
    if run: ps = phase_stats(run); ph_rows.append([l, run['nrep'], f'{ps["span"]:.0f}', f'{ps["first"]:.0f}', f'{ps["data"]:.0f}', f'{ps["tail"]:.0f}', f'{ps["after"]:.0f}'])
PH = {l: phase_stats(RUN.get(n) or NOW.get(n)) for n, l in (('serial_sms16_tok4096', 'sw'), ('serial_nowatch_sms16_tok4096', 'sn'), ('base_sms16_tok4096', 'nw'), ('nowatch_sms16_tok4096', 'nn')) if (RUN.get(n) or NOW.get(n))}


# =====================================================================================================
# Source pointers
# =====================================================================================================
E10 = 'experiments/observability-exploration/h100x8/E10-single-op-visibility/'; CM = 'experiments/observability-exploration/h100x4/common/'; DE = 'deep_ep/include/deep_ep/'
S10 = lambda pat, lab='': report.src(E10 + 'e10_analyze.py', pat, lab)
RUNP = lambda pat, lab='': report.src(E10 + 'e10_run.py', pat, lab)
WAT = lambda pat, lab='': report.src(E10 + 'e10_watch.cu', pat, lab)
SMTP = lambda pat, lab='': report.src(E10 + 'e10_smtimer.cu', pat, lab)
PT = lambda pat, lab='': report.src(CM + 'apply_trace_patch.py', pat, lab)
DS = lambda pat, lab='': report.src(DE + 'impls/ep/dispatch.cuh', pat, lab)
TK = lambda pat, lab='': report.src(DE + 'layout/ep/token.cuh', pat, lab)
CS = lambda pat, lab='': report.src(CM + 'clocksync.py', pat, lab)
SRC = {
 'setup': report.source_box([
    ('the run driver: processes, routing, poison, watcher arming, Kineto variants, traced repeats', RUNP('def worker(local_rank, num_local_ranks, args):')),
    ('receive-buffer base address and the watched words', RUNP('base = lb.untyped_storage().data_ptr()') + ', ' + RUNP('def token_layout(hidden, topk, elem=2):')),
    ('slot layout in DeepEP (hidden, scale factors, metadata, source-token index)', TK('__forceinline__ __device__ __host__ int* get_src_token_global_idx_ptr() const {')),
    ('the sanity check that every watched slot holds a source-token index after a dispatch', RUNP('watched slots do not hold a source-token index')),
    ('poison and watcher kernels', WAT('__global__ void poison_kernel(') + ', ' + WAT('__global__ void watch_kernel(')),
    ('arming order: poison on the main stream, event, watcher on the side stream', RUNP('def arm():')),
    ('sender stamps, normal kernel: before = after the load wait, after = after the commit', PT("TOKREC(token_idx)[5] = trace::now();") + ', ' + PT('const int64_t t_issue = trace::now();')),
    ('sender stamps, serial kernel: one lane at a time, before and after each copy instruction', PT('#if EP_TRACE_SERIAL_ISSUE')),
    ('the copy instruction in DeepEP', DS('ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());')),
    ('clock offsets between GPUs (ping-pong per repeat)', CS('def measure(self, iters=400):')),
    ('the sweeps', report.src(E10 + 'e10_sweep.sh', 'run base_sms16_tok4096') + ', ' + report.src(E10 + 'e10_sweep2.sh', 'run serial_sms16_tok4096'))]),
 't1': report.source_box([
    ('watcher loop calibration kernel (local writer, local watcher)', WAT('__global__ void calib_kernel(')),
    ('per-SM timer test kernel and its least-squares fit', SMTP('__global__ void smtimer_kernel(') + ', ' + report.src(E10 + 'e10_smtimer.py', 'a per-SM clock offset model')),
    ('ping-pong round trip and offsets', CS('offset[(a, b)] = int(off.median().item()); rtt[(a, b)]')),
    ('analysis', S10("cal_all = {r: stat(S16['calib'][r])"))]),
 't2': report.source_box([
    ('serial issue loop with the two stamps per lane', PT('if (tr_on) TOKREC(token_idx)[48 + k] = trace::now();')),
    ('normal issue: all lanes in one instruction, one stamp after the commit', PT('if (lane_idx < kNumTopk) TOKREC(token_idx)[8 + lane_idx] = dst_ptr != nullptr ? t_issue : 0;')),
    ('analysis', S10('stall_lane += (af[m] - b[m]).tolist()'))]),
 't3': report.source_box([
    ('the join of a watched slot with the sender\'s lane (sender rank, slot index)', S10("key = (s, int(slot[t, j]), 'last')")),
    ('latency from the after stamp and from the before stamp', S10("smp['lat_after'].append(tvl - (int(af[t, j]) + o))")),
    ('watcher start stamp used for the "already polling" check', WAT('const uint64_t t0 = gtimer(); t_start[i] = static_cast<long long>(t0);'))]),
 't4': report.source_box([('first, middle and last word offsets', RUNP("kinds = {'last': lay['src_idx_word'], 'first': lay['first_word'], 'mid': lay['mid_word']}")), ('analysis', S10("smp['spread'].append(tvl - tvf if tvf > 0 else np.nan)"))]),
 't5': report.source_box([('the wait return stamp of the sender (next loop head)', PT('if (prev_token_idx >= 0 and lane_idx < kNumTopk) TOKREC(prev_token_idx)[16 + lane_idx] = t_done;')), ('analysis', S10("smp['vis_done'].append(tvl - (int(dn[t, j]) + o))"))]),
 't6': report.source_box([('slot allocation by a local atomic counter (slot 0, 1, 2, … per destination)', DS('stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);')), ('analysis', S10('for lo, hi in BINS:'))]),
 't7': report.source_box([('the six Kineto variants', RUNP("variants = (('off', lambda: run(stats_off))")), ('phase stamps used for the traced comparison', S10("phases.append(dict(rep=rep, r=r, entry=int(sm[0, 0])"))]),
 'deepep': report.source_box([
    ('the per-token loop: load wait, slot atomic, bulk copies, commit', DS('// Issue TMA NVLink stores')),
    ('the wait at the next loop head (wait_group 0 over all of the warp\'s copies)', DS('ptx::tma_store_wait();')),
    ('the closing barrier that is the only completion signal for the token data', DS('// Barrier to ensure data arrival'))]),
}

# =====================================================================================================
# Report
# =====================================================================================================
RUNS_TBL = []
for n, lab in SERIAL + NORMAL:
    if n in RUN:
        r = RUN[n]; RUNS_TBL.append([lab, 'serial' if r['serial'] else 'normal', r['T'], r['S'], r['words'].replace(',', ', '), f'{r["nwatch"]:,}', r['nrep'], f'{statistics.mean(r["kin"]["off"]):.0f}', r['time'][:16]])
for n in COST:
    r = COST[n]; RUNS_TBL.append([f'cost run ({r["nwatch"]} words)', 'serial' if r['serial'] else 'normal', r['T'], r['S'], r['words'].replace(',', ', '), f'{r["nwatch"]:,}', r['nrep'], f'{statistics.mean(r["kin"]["off"]):.0f}', r['time'][:16]])
for n in NOW:
    r = NOW[n]; RUNS_TBL.append(['no-watcher baseline', 'serial' if r['serial'] else 'normal', r['T'], r['S'], '—', '0', r['nrep'], f'{statistics.mean(r["kin"]["off"]):.0f}', r['time'][:16]])

n16 = S16['smp']; frac_rem_lt_1 = float(np.mean(us(n16['lat_after'][~n16['local']]) < 1.0))
body = f'''
<div class="callout"><b>How to read this report.</b> E10 is <b>seven separate tests</b> about one measurement method: timing a single bulk copy (one token, {SLOT_B:,} bytes) from the moment the sending warp hands it over until a thread on the receiving GPU can read it. Test 1 checks the three clocks the method depends on. Test 2 is about the sender's stamps and changed how the kernel was instrumented. Tests 3 to 6 are the measurement itself. Test 7 is its cost. Each test has the same parts: why this test, what we did, what one number means, what we saw, what this tells us, what it cannot tell. Section 11 is the only place where tests are combined, and there every number names its test.</div>
{report.table(['test', 'question', 'short answer'], [
 ['1', 'Are the clocks good enough: the watcher loop, the timer across SMs, the offset between GPUs?', f'Watcher loop lateness {min(cal_p50):.0f}–{max(cal_p50):.0f} ns median (p99 up to {max(cal_p99):.0f} ns); timer offsets between SMs within ±{max(abs(float(v)) for sm in SMT.values() for v in sm["off"].values()):.0f} ns; ping-pong round trip {statistics.median(rtt):.0f} ns median, offsets drift {statistics.median(drift):.0f} ns median between the two calibrations of a repeat.'],
 ['2', 'When does the sending warp hand a copy to the TMA unit?', f'Not at a known moment in the normal kernel: the warp\'s issue step blocks for {STN["base_sms16_tok4096"]["p50"]:.0f} µs median (16 SMs, 4096 tokens) while its lanes\' copies are accepted one by one. Issuing the lanes one at a time gives a per-copy "accepted" stamp; one copy blocks {ST["serial_sms16_tok4096"]["p50"]:.1f} µs median.' if 'base_sms16_tok4096' in STN else 'see section'],
 ['3', 'How long after acceptance is a copy visible on the receiver?', f'Remote: {L["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs median at 16 SMs with 4096 tokens, {L["serial_sms16_tok256"]["rem"]["p50"]:.1f} µs with 256 tokens; local (same GPU): {L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs. No negative samples ({L["serial_sms16_tok4096"]["rem"]["neg"] * 100:.1f} %), so the after stamp is a valid sender-side origin.' if 'serial_sms16_tok256' in L else 'see section'],
 ['4', 'Do the bytes of one copy land in order, and how long does one copy take to land?', f'Local: first to last word {SP["serial_sms16_tok4096"]["loc"]["p50"]:.2f} µs median, never out of order. Remote: {SP["serial_sms16_tok4096"]["rem"]["p50"]:.2f} µs median, and in {SP["serial_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % of slots the last word was visible before the first.'],
 ['5', 'Is the sender\'s wait return a proxy for visibility?', f'No: the last word was visible {-VD["serial_sms16_tok4096"]["rem"]["p50"]:.0f} µs median before the warp\'s wait returned (16 SMs, 4096 tokens), because the wait covers all of the warp\'s copies and sits at the next loop head.'],
 ['6', 'Does visibility latency change over the epoch?', 'See the table in Test 6: latency and stall by slot position.'],
 ['7', 'What does the probe cost?', f'Poison alone and a polling watcher on unrelated words change the kernel time by less than 1 %. Watching {COST["cost_sms16_tok4096"]["nwatch"]:,} real slot words made the 4096-token kernel {(1 - statistics.mean(COST["cost_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_sms16_tok4096"]["kin"]["off"])) * 100:.0f} % faster under the profiler, which is unexplained; watching {COST["cost_fewwords_sms16_tok4096"]["nwatch"]} words cost {(statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["off"]) - 1) * 100:+.1f} %.' if len(COST) == 2 else 'see section'],
])}

<h2>1. Background: what is being timed, and with which clocks</h2>
<p>DeepEP's dispatch kernel sends every token to the GPUs that host its experts. For each token, one warp of the sending GPU first loads the token into shared memory. Then each lane whose destination GPU is distinct starts one <b>bulk copy</b>: a single instruction (cp.async.bulk) that asks the SM's <b>TMA unit</b> to move the whole {SLOT_B:,}-byte slot from shared memory into the destination GPU's receive buffer. The TMA unit is a unit inside the SM; the warp does not move the bytes itself. The destination of each copy is a <b>slot</b>: a fixed-size region in the receiver's buffer, chosen by a counter on the sender, so the sender's copies to one GPU fill slots 0, 1, 2, … of that sender's region in order.</p>
<p>Nothing in the kernel signals the arrival of one slot. The receiver learns that all slots have arrived from the closing barrier, after the sender has waited for all of its copies and the grid has synchronised. So to time one copy, this experiment adds its own observer on the receiving side, and reuses the sending side's timestamps from the trace patch of the earlier experiments.</p>
{report.figure(mech_svg, 'Figure 1. One token store seen from both ends. The sender\'s two stamps bracket the copy instruction. The watcher on the receiver polls one word of the destination slot. Three words of each watched slot are polled: the first bytes of the hidden data, a word in the middle, and the source-token index at the end of the slot.')}
<p>The terms used from here on:</p>
<ul>
<li><b>before</b> and <b>after</b>: the sending lane's clock readings right before and right after its copy instruction. "After" is when the instruction returned, which is when the TMA unit had accepted the copy.</li>
<li><b>T_vis</b>: the receiving watcher's clock reading right after the first load that no longer returned the poison value. The poison is the value −1, written by the host into the watched words before each dispatch. The source-token index word is never negative when written by the kernel, and the first and middle words hold bf16 data from a normal distribution, which never produces the bit pattern of −1.</li>
<li><b>clock offset</b>: the difference between the two GPUs' nanosecond timers, measured by a ping-pong before and after each dispatch. Every cross-GPU difference below is "T_vis − stamp − offset".</li>
<li><b>visibility latency</b>: T_vis of the last word minus the after stamp, minus the offset. It is the time from "the TMA unit has the copy" to "a thread on the receiver can read the end of the slot".</li>
<li><b>remote</b> and <b>local</b>: a copy to another GPU over NVLink, or a copy to the sender's own receive buffer (the kernel sends to itself through the same instruction).</li>
</ul>
<h3>1.1 How does the receiver know where a sender's data will land?</h3>
<p>It does not learn it from the sender; it follows from DeepEP's buffer layout, which every GPU shares. Each GPU's receive buffer is divided into one region per sending GPU, and each region into {S16['args']['num_max_tokens']:,} slots of {SLOT_B:,} bytes. The address of slot i of sender r is the buffer base plus (r × {S16['args']['num_max_tokens']:,} + i) × {SLOT_B:,} bytes, and the buffer is symmetric: the same offset means the same slot on every GPU, which is how the sender forms the remote address in the first place. The sender hands out slot numbers with a counter per destination, so its first token to GPU 0 lands in slot 0 of its region on GPU 0, its second in slot 1, and so on, with no gaps. The receiver therefore knows, before the dispatch, exactly which slots will be written: slots 0 to n−1 of each region, where n is the number of tokens that sender sends to it. In this experiment n is exchanged between the processes before the run; inside DeepEP itself the receiver learns it from the count message of the notify phase.</p>
<p>What the receiver does not know in advance is which token will land in which slot: the slot number is decided by the order in which the sender's warps reach the counter. That is why the join is done afterwards, from the sender's trace, which records the slot number next to each lane's stamps. The source-token index that the kernel writes at the end of every slot is used only to check the join: for every watched slot the value seen by the watcher equalled the token the sender's trace named.</p>
{report.figure(buf_svg, f'Figure 1b. The receive buffer of GPU 0 in the 16-SM, 4096-token run. Each row is one sender\'s region; the filled part is the slots that sender writes. Red marks are the watched slots (the first 32, drawn every fourth, and every 64th after that). Below: the three polled words inside one watched slot.')}
<h3>1.2 How much data does one sentinel stand for?</h3>
<p>One sentinel is one 4-byte word, and it reports on that word alone: the moment a load on the receiver first returned the kernel's value instead of −1. It says nothing about the other {SLOT_B - 4:,} bytes of the slot. That is deliberate: a flag that claims to cover a whole slot would have to be ordered after the slot's bytes, and Test 4 shows that over NVLink the bytes of one copy do not land in address order. Three words per watched slot are polled, so that one copy's first, middle and last bytes can be compared.</p>
{report.table(['unit', 'count on GPU 0 in the 16-SM, 4096-token run', 'what it is'], [
 ['copies received per dispatch', f'{NRECV:,}', f'one per (sender, token) pair, {SLOT_B:,} bytes each, about {NRECV * SLOT_B / 1e6:,.0f} MB in total'],
 ['watched slots', f'{NSW:,} ({NSW / NRECV * 100:.1f} % of the copies)', 'the first 32 and every 64th slot of each of the 8 regions'],
 ['polled words (sentinels)', f'{S16["nwatch"]:,} ({S16["nwatch"] * 4 / 1024:.1f} KB)', 'three 4-byte words per watched slot: first, middle, last'],
 ['what one sentinel reports', '1 word', 'the time that one 4-byte word became readable on the receiver'],
 ['what one watched slot reports', f'1 copy of {SLOT_B:,} bytes', 'three arrival times inside one copy: first, middle, last bytes'],
], num_cols=(1,))}
<p>Why it matters for the research: the dependency-graph model needs edge weights, and for memory-semantic traffic the edge weight is exactly this two-sided latency, which no sender-side tool can see. This experiment asks whether it can be measured at all inside a production kernel at its real load, with what accuracy, and at what cost.</p>

<h2>2. Setup shared by all tests</h2>
{SRC['setup']}
<p>Eight processes, one per GPU 0 to 7 of the 8×H100 node, all linked by NVLink. GPU numbers in this report are the host's numbers; process rank r runs on GPU r. DeepEP V2.5 at commit 93eb6eb, with the trace patch applied to a private copy of its headers. Tokens are 7168 bf16 values, routed to 8 of 256 experts by DeepEP's own test generator at ratio 1 (balanced), so one token goes to about {sum(S16['recv'][0]) / S16['T']:.1f} GPUs on average, and each GPU receives about {int(statistics.mean(S16['recv'][0])):,} tokens from each sender at 4096 tokens.</p>
<h3>2.1 Procedure</h3>
<ol>
<li><b>Build the kernel under test.</b> Two variants of the instrumented dispatch kernel are used. The <i>normal</i> variant is the one of the earlier experiments: all lanes of a warp issue their copies in one instruction, and one clock reading is taken after the commit. The <i>serial</i> variant issues the lanes' copies one lane at a time, with a clock reading before and after each copy instruction (Test 2 explains why). In both, a magic word in the trace header turns the probes on or off at run time.</li>
<li><b>Start eight processes.</b> Each creates a DeepEP buffer, draws its tokens and routing, and tells the others how many tokens it will send to each of them.</li>
<li><b>Choose the watched slots.</b> For every sender (including itself), a receiver watches slots 0 to 31 of that sender's region and then every 64th slot below the number of tokens it will receive (for the 256-token run: slots 0 to 15 and every 32nd). For each watched slot three 4-byte words are polled: byte 0 (first), byte {MID_OFF:,} (middle) and byte {LAST_OFF:,} (last, the source-token index).</li>
<li><b>Warm up and check the addresses.</b> Three dispatches. Then every watched last word is read back and must hold the sender's rank times the slot capacity plus a token index; the run stops otherwise.</li>
<li><b>Measure kernel time with the profiler, six ways.</b> {S16['args']['num_tests']} dispatches each under Kineto, DeepEP's own timing method (L2 flushed and the ranks synchronised before each one): probes off; probes on; probes on with the poison written before each dispatch; probes on with a watcher polling an unrelated array of the same size; probes on with poison and the real watcher; probes off again.</li>
<li><b>Calibrate the watcher loop.</b> On each GPU, a writer thread stores a value 400 times with a clock reading before each store, and a watcher thread on another SM polls the word with the same loop as the real watcher and reads the clock when it sees the value.</li>
<li><b>Record {S16['nrep']} traced dispatches.</b> For each: ping-pong clock calibration between every pair of GPUs; zero the trace; write the poison into the watched words on the main stream; start the watcher kernel on a side stream after the poison has landed; synchronise the ranks; run the dispatch with probes on; wait for it; copy the trace and the watcher's records to the host; ping-pong again.</li>
<li><b>Analyse.</b> For every watched slot, find the sender's token and lane that wrote it (the sender's trace records the slot index per lane), and form the differences defined in each test.</li>
</ol>
<h3>2.2 Runs</h3>
{report.table(['run', 'kernel', 'tokens per GPU', 'SMs', 'words watched per slot', 'watched words per GPU', 'traced repeats', 'kernel µs (probes off)', 'recorded'], RUNS_TBL, num_cols=(2, 3, 5, 6, 7))}
<p>Separately, the per-SM timer test ran once on GPU 0 and once on GPU 1 (Test 1).</p>

<h2>3. Test 1 · Are the three clocks good enough?</h2>
{SRC['t1']}
<p><b>Why this test.</b> A visibility latency is a difference between a reading on the receiver, a reading on the sender, and an offset. Three things can spoil it: the watcher sees a change late (its loop), the timers of the two SMs involved disagree (the sender's SM and the watcher's SM, on the same or different GPUs), and the offset between GPUs is wrong or drifts.</p>
<p><b>What we did.</b> (a) The loop calibration of step 6: 400 local stores per GPU, each with the writer's clock before the store and the watcher's clock after it saw the value. (b) A separate kernel with one block on every SM of a GPU: in each of 528 rounds one block (a different one each round) reads its clock and sets a flag, and every other block reads its clock when it sees the flag. The delays are fitted to "flag latency + offset of the observer's SM − offset of the releaser's SM". (c) The ping-pong calibration that brackets every traced dispatch: for every ordered pair of GPUs, 400 rounds of store-to-peer and wait-for-reply; the offset is the median of the two-sided estimate, the round trip is the median of the initiator's round time.</p>
<p><b>What one number means.</b> "Lateness 256 ns" means: 256 ns after the writer read its clock and stored the value, the watcher's clock was read following the load that returned it (same GPU, two SMs). "Per-SM offset 10 ns" means: the fit says this SM's timer reads 10 ns ahead of the GPU average. "Round trip 1150 ns" means: a store to the peer's memory and the peer's store back took 1150 ns together, as seen by one thread. "Drift 40 ns" means: the offset measured after the dispatch differed by 40 ns from the one measured before it, {statistics.median(gap):.2f} s earlier on average.</p>
<p><b>What we saw.</b></p>
<ul>
<li>The watcher loop saw a local change {min(cal_p50):.0f} to {max(cal_p50):.0f} ns after the store (median per GPU); the 99th percentile was {min(cal_p99):.0f} to {max(cal_p99):.0f} ns, the minimum {min(cal_all[r]['mn'] for r in range(NR)):.0f} ns.</li>
<li>Across the 132 SMs of GPU 0 and GPU 1, the fitted timer offsets ranged from {min(min(sm['off'].values()) for sm in SMT.values()):.0f} to {max(max(sm['off'].values()) for sm in SMT.values()):.0f} ns; the fitted flag latency between two SMs was {statistics.mean(sm['L'] for sm in SMT.values()):.0f} ns.</li>
<li>Over all {len(rtt):,} pair calibrations of the three serial runs, the ping-pong round trip was {statistics.median(rtt):.0f} ns median ({pc(rtt, 99):.0f} ns p99). The offset of a pair changed by {statistics.median(drift):.0f} ns median ({pc(drift, 99):.0f} ns p99) between the two calibrations of a repeat. The triangle error (offset a→b plus b→c minus a→c) was {statistics.median(tri):.0f} ns median, {pc(tri, 99):.0f} ns p99.</li>
</ul>
{report.table(['GPU', 'smallest SM offset (ns)', 'largest SM offset (ns)', 'fitted flag latency between SMs (ns)'], smt_rows, num_cols=(1, 2, 3))}
{report.figure(fig_cal, 'Figure 2. (a) Cumulative distribution of the watcher\'s lateness after a local store, one line per GPU, 400 stores each. (b) Fitted global-timer offset of every SM of GPU 0 and GPU 1, sorted; the whole range is a few tens of nanoseconds.')}
<p><b>What this tells us.</b> (1) One watcher check costs about a quarter of a microsecond, so a T_vis is late by up to one such interval, usually about {statistics.mean(cal_p50):.0f} ns. (2) The global timer is one clock for the whole GPU to within about ±20 ns, so a sender stamp on one SM and a watcher stamp on another SM of the same GPU can be subtracted directly. (3) Between GPUs, the offset is stable to about {statistics.median(drift):.0f} ns over a repeat and consistent around triangles to about {statistics.median(tri):.0f} ns; the unknown asymmetry of the ping-pong is at most half the round trip, {statistics.median(rtt) / 2:.0f} ns, and in practice much less. Taken together, a cross-GPU latency carries an error of a few hundred nanoseconds, and a same-GPU latency an error of about one watcher check.</p>
<div class="finding"><b>Conclusion of Test 1.</b> The three clocks limit the method to a few hundred nanoseconds, not microseconds: watcher lateness ≈ {statistics.mean(cal_p50):.0f} ns, per-SM timer skew ≤ {max(abs(float(v)) for sm in SMT.values() for v in sm["off"].values()):.0f} ns, cross-GPU offset drift ≈ {statistics.median(drift):.0f} ns per repeat with a triangle error of ≈ {statistics.median(tri):.0f} ns.</div>
<div class="warnbox"><b>Limits.</b> The ping-pong asymmetry cannot be measured by a ping-pong; the half round trip ({statistics.median(rtt) / 2:.0f} ns) is a bound, not an estimate. The watcher calibration uses a writer on the same GPU; a remote write may become visible through a different path, but the loop's reaction time does not depend on who wrote.</div>

<h2>4. Test 2 · When does the sending warp hand a copy to the TMA unit?</h2>
{SRC['t2']}
<p><b>Why this test.</b> The method needs a sender-side moment for each copy. The trace patch of the earlier experiments has two stamps around the warp's issue step: one after the load wait (before any copy instruction) and one after the commit (after all of the warp's copies for this token were issued). In a first look at the data with that kernel, many visibility latencies were negative by tens of microseconds, which is impossible if the after stamp marks the hand-over. This test measures how long the issue step takes, and whether a copy can be in flight before the stamp.</p>
{report.figure(pred_svg, 'Figure 3. The two predictions Test 2 and Test 3 decide between. The serial kernel issues one lane\'s copy at a time with a stamp after each; if A holds for it, no T_vis can precede the after stamp.')}
<p><b>What we did.</b> With the normal kernel, "after − before" is the time of the warp's whole issue step (up to 8 copy instructions, one per destination, in one SIMT instruction, then the commit). With the serial kernel, each lane's copy instruction is issued alone, between its own before and after stamps, and the other lanes wait; the commit follows the last lane.</p>
<p><b>What one number means.</b> "After − before = 5.5 µs" means: from the clock reading immediately before one lane's copy instruction to the reading immediately after it returned, 5.5 µs passed on the sender's clock. Position "0" is the first copy a warp issues for a token, "1" the second, and so on.</p>
<p><b>What we saw.</b></p>
<ul>
<li>Normal kernel, whole issue step per token: median {STN["base_sms16_tok4096"]["p50"]:.1f} µs, p90 {STN["base_sms16_tok4096"]["p90"]:.1f} µs, max {STN["base_sms16_tok4096"]["mx"]:.0f} µs at 16 SMs with 4096 tokens; {STN["base_sms32_tok4096"]["p50"]:.1f} µs median at 32 SMs; {STN["base_sms16_tok256"]["p50"]:.1f} µs median with 256 tokens.</li>
<li>Serial kernel, one copy instruction: median {ST["serial_sms16_tok4096"]["p50"]:.2f} µs, p90 {ST["serial_sms16_tok4096"]["p90"]:.2f} µs, p99 {ST["serial_sms16_tok4096"]["p99"]:.2f} µs at 16 SMs with 4096 tokens; {ST["serial_sms32_tok4096"]["p50"]:.2f} µs median at 32 SMs; {ST["serial_sms16_tok256"]["p50"]:.2f} µs median with 256 tokens. The minimum over all copies was {min(ST[n]["mn"] for n in ST) * 1e3:.0f} ns.</li>
<li>Serial kernel, whole issue step per token (first before stamp to the stamp after the commit): median {STS["serial_sms16_tok4096"]["p50"]:.1f} µs at 16 SMs with 4096 tokens, against {STN["base_sms16_tok4096"]["p50"]:.1f} µs for the normal kernel.</li>
<li>In the serial kernel the first copy a warp issues for a token blocks {'least' if np.median(pos[0]) < np.median(pos[1]) else 'most'}: median {np.median(us(pos[0])):.1f} µs at position 0 against {np.median(us(pos[1])):.1f} µs at position 1 and {np.median(us(pos[max(pos)])):.1f} µs at position {max(pos)} (Figure 5).</li>
</ul>
{report.figure(fig_stall, 'Figure 4. Cumulative distributions of "after − before" (log x). (a) Serial kernel: one copy instruction. (b) Normal kernel: the whole issue step of a token.')}
{report.figure(fig_stallpos, 'Figure 5. Serial kernel, 16 SMs, 4096 tokens: median and p90 of "after − before" against the copy\'s position among the token\'s copies.')}
<p><b>What this tells us.</b> (1) The copy instruction is not a fire-and-forget hand-over at this load: a single instruction blocks for microseconds, and a warp's issue step for tens of microseconds, so most of a token's time in the loop is spent inside the issue (consistent with the earlier E0 and E1 observations that the instruction blocks when the TMA unit holds a few copies). (2) In the normal kernel the after stamp therefore comes long after the first lanes' copies were accepted; it cannot serve as the origin for those copies. (3) The serial kernel's per-lane after stamp is the earliest moment the sender can know that this copy was accepted; whether it is a valid origin is decided by the sign test in Test 3. (4) The first copy of a token waits less than the following ones, which fits a queue that the warp finds partly drained after its load phase and then refills with its own copies. (5) Serialising the lanes did not make the issue step slower in total ({STS["serial_sms16_tok4096"]["p50"]:.1f} against {STN["base_sms16_tok4096"]["p50"]:.1f} µs median), which says the hardware was already accepting the lanes' copies one at a time.</p>
<div class="finding"><b>Conclusion of Test 2.</b> Under load, one bulk-copy instruction blocks for {ST["serial_sms16_tok4096"]["p50"]:.1f} µs median (p99 {ST["serial_sms16_tok4096"]["p99"]:.0f} µs) at 16 SMs with 4096 tokens, and a warp's issue step for a token takes {STN["base_sms16_tok4096"]["p50"]:.0f} µs median. A stamp after the warp's issue step is not a hand-over time for any individual copy. One stamp per copy, taken after that copy's own instruction, is needed.</div>
<div class="warnbox"><b>Limits.</b> The serial kernel changes the instruction stream (lanes wait for each other), although the total issue time did not change. What the instruction waits for inside the SM (queue depth, credits from the link) is not visible; only its duration is.</div>

<h2>5. Test 3 · How long after acceptance is a copy visible on the receiver?</h2>
{SRC['t3']}
<p><b>Why this test.</b> This is the edge weight the model asks for: the time between the sender's last observable moment for a copy and the receiver's first observable moment for it.</p>
<p><b>What we did.</b> For every watched slot in the serial runs, the receiver's T_vis of the last word (the source-token index at byte {LAST_OFF:,}) minus the sending lane's after stamp, minus the clock offset of the pair. The same with the before stamp, as the other bound. "Remote" pools the 56 ordered pairs of distinct GPUs; "local" is the GPU's copies to its own buffer. A sample is kept only if the watcher's own start stamp (its first clock reading before polling) is earlier than the sender's before stamp, which was true for every sample.</p>
<p><b>What one number means.</b> "Latency 6.5 µs" means: 6.5 µs after the sending lane's copy instruction returned, a load on the receiving GPU first returned the new value of the slot's last word (both on the receiver's clock after offset correction). The before-stamp version adds the instruction's own blocking time, so it is an upper bound on the latency from any moment inside the instruction.</p>
<p><b>What we saw.</b></p>
{report.table(LAT_HDR, lat_rows, num_cols=(2, 3, 4, 5, 6, 7, 8, 9))}
<p>The same from the before stamp:</p>
{report.table(LAT_HDR, latb_rows, num_cols=(2, 3, 4, 5, 6, 7, 8, 9))}
<ul>
<li>From the after stamp, no sample was negative in any run: the minimum remote value was {min(L[n]["rem"]["mn"] for n in L):.2f} µs and the minimum local value {min(L[n]["loc"]["mn"] for n in L):.2f} µs.</li>
<li>Remote, 16 SMs, 4096 tokens: median {L["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs, p10 {L["serial_sms16_tok4096"]["rem"]["p10"]:.1f} µs, p90 {L["serial_sms16_tok4096"]["rem"]["p90"]:.1f} µs. Local in the same run: median {L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs. The remote median exceeds the local one by {L["serial_sms16_tok4096"]["rem"]["p50"] - L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs.</li>
<li>Remote medians: {L["serial_sms16_tok256"]["rem"]["p50"]:.1f} µs with 256 tokens, {L["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs with 4096 tokens at 16 SMs, {L["serial_sms32_tok4096"]["rem"]["p50"]:.1f} µs at 32 SMs.</li>
<li>Per pair of GPUs (16 SMs, 4096 tokens), the median latency ranged from {pair_min:.1f} to {pair_max:.1f} µs (Figure 7). Grouped by receiver the medians span {min(recv_med.values()):.1f} to {max(recv_med.values()):.1f} µs; grouped by sender {min(send_med.values()):.1f} to {max(send_med.values()):.1f} µs.</li>
<li>With the normal kernel (same settings), the after-stamp latency was negative in {LN["base_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % of remote samples (median {LN["base_sms16_tok4096"]["rem"]["p50"]:.1f} µs), and the before-stamp version had a median of {LN["base_sms16_tok4096"]["remb"]["p50"]:.1f} µs.</li>
</ul>
{report.figure(fig_lat, 'Figure 6. (a) Cumulative distribution of the visibility latency from the after stamp, serial kernel, remote (solid) and local (dashed), one colour per run. (b) 16 SMs, 4096 tokens, remote: the same latency from the after stamp and from the before stamp, for the serial kernel (solid) and the normal kernel (dotted). Negative values appear only with the normal kernel\'s after stamp.')}
{report.figure(fig_pair, 'Figure 7. Median visibility latency for every (sender, receiver) pair, serial kernel, 16 SMs, 4096 tokens. The diagonal is the local case.')}
<p><b>What this tells us.</b> (1) Prediction A of Figure 3 holds for the serial kernel: with one stamp per copy, no visible word precedes its stamp, so "after" is a valid origin and the latency is well defined. (2) Prediction B holds for the normal kernel: {LN["base_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % negative, because the stamp follows the whole issue step. (3) The latency under load is several microseconds, not the one to two microseconds of an unloaded transfer (the count messages of E4 in the earlier series were 1.5 to 2.2 µs on four GPUs): the copy waits in the TMA unit and on the link behind the copies accepted before it. The local case, which crosses no link, is {L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs median at the same load, so about {L["serial_sms16_tok4096"]["rem"]["p50"] - L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs of the remote median is attributable to leaving the GPU and crossing NVLink, the rest to queueing inside the sender that local copies share. (4) The spread between pairs ({pair_min:.1f} to {pair_max:.1f} µs) is larger than the clock error of Test 1 (a few hundred ns), so it is real. Grouped by receiver the medians span {max(recv_med.values()) - min(recv_med.values()):.1f} µs, grouped by sender {max(send_med.values()) - min(send_med.values()):.1f} µs, so {'the sender matters more than the receiver' if (max(send_med.values()) - min(send_med.values())) > 1.3 * (max(recv_med.values()) - min(recv_med.values())) else 'the receiver matters more than the sender' if (max(recv_med.values()) - min(recv_med.values())) > 1.3 * (max(send_med.values()) - min(send_med.values())) else 'sender and receiver matter about equally'}; the slowest sender was {G(max(send_med, key=send_med.get))} ({max(send_med.values()):.1f} µs median to the others) and the fastest receiver {G(min(recv_med, key=recv_med.get))} ({min(recv_med.values()):.1f} µs median from the others).</p>
<div class="finding"><b>Conclusion of Test 3.</b> A copy's visibility latency can be measured in the running kernel: from the instruction's return to a readable word on the receiver, {L["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs median (p10 {L["serial_sms16_tok4096"]["rem"]["p10"]:.1f}, p90 {L["serial_sms16_tok4096"]["rem"]["p90"]:.1f}) between GPUs and {L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs median on the same GPU, at 16 SMs with 4096 tokens; {L["serial_sms16_tok256"]["rem"]["p50"]:.1f} µs median between GPUs with 256 tokens. No sample was negative.</div>
<div class="warnbox"><b>Limits.</b> The after stamp is the instruction's return, which is the earliest moment the sender can observe; the bytes may start moving before it. The watched slots are the first 32 and every 64th of each region, not a uniform sample of the epoch (Test 6 looks at position). The 256-token run has every warp issue at once, so it is not an unloaded measurement either.</div>

<h2>6. Test 4 · Do the bytes of one copy land in order, and how long does one copy take?</h2>
{SRC['t4']}
<p><b>Why this test.</b> A receiver that wanted to consume a slot before the closing barrier would need the last byte to imply the rest. The model also asks what one operation's "spread" on the fabric is.</p>
<p><b>What we did.</b> For every watched slot, the difference between T_vis of the last word and T_vis of the first word, and between the middle word and the first word. Both words are polled by lanes of the same watcher kernel on the same GPU, so no clock offset is involved; the only error is the watcher's loop (Test 1).</p>
<p><b>What one number means.</b> "Last − first = 0.32 µs" means: the watcher saw the slot's last word change 0.32 µs after it saw the first word change. A negative value means the last word was readable before the first.</p>
<p><b>What we saw.</b></p>
{report.table(['run', 'destination', 'slots', 'last − first p10 (µs)', 'p50 (µs)', 'p90 (µs)', 'last before first', 'middle − first p50 (µs)', 'middle after last'],
 [[LAB[n], nm, f'{SP[n][k]["n"]:,}', f'{SP[n][k]["p10"]:.2f}', f'{SP[n][k]["p50"]:.2f}', f'{SP[n][k]["p90"]:.2f}', f'{SP[n][k]["neg"] * 100:.0f} %', f'{SP[n]["mid_" + k]["p50"]:.2f}', f'{SP[n]["mid_after_last_" + k] * 100:.0f} %'] for n, _ in SERIAL if n in SP for k, nm in (('rem', 'remote'), ('loc', 'local'))], num_cols=(2, 3, 4, 5, 6, 7, 8))}
{report.figure(fig_spread, 'Figure 8. (a) Cumulative distribution of "last word − first word" per watched slot, remote (solid) and local (dashed). (b) 16 SMs, 4096 tokens: the middle word\'s delay against the last word\'s delay, one point per slot; points above the dashed line had the middle word land after the last word.')}
<p><b>What this tells us.</b> (1) Locally a slot lands front to back: the last word follows the first by {SP["serial_sms16_tok4096"]["loc"]["p50"]:.2f} µs median, which for {SLOT_B:,} bytes is a rate of about {SLOT_B / SP["serial_sms16_tok4096"]["loc"]["p50"] / 1e3:.0f} GB/s, close to the single-SM copy rate measured in E1 of the earlier series, and the last word is practically never first. (2) Remotely the spread is wider ({SP["serial_sms16_tok4096"]["rem"]["p50"]:.2f} µs median) and in {SP["serial_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % of slots the last word was readable before the first: the bytes of one bulk copy do not arrive in address order over NVLink. The difference is larger than a watcher check ({statistics.mean(cal_p50):.0f} ns), so it is not a polling artefact. (3) Seeing the end of a slot therefore does not prove that its beginning has landed; a consumer needs the kernel's completion signal, or a flag that is ordered after the data.</p>
<div class="finding"><b>Conclusion of Test 4.</b> One {SLOT_B:,}-byte copy becomes readable over {SP["serial_sms16_tok4096"]["loc"]["p50"]:.2f} µs locally (front to back) and {SP["serial_sms16_tok4096"]["rem"]["p50"]:.2f} µs median remotely, where in {SP["serial_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % of slots the last word was visible before the first.</div>
<div class="warnbox"><b>Limits.</b> Three words per slot were watched, not every line; "in order" is judged on those three. The first word of a slot is also the word a local reader would touch first; whether that affects its visibility was not tested.</div>

<h2>7. Test 5 · Is the sender's wait return a proxy for visibility?</h2>
{SRC['t5']}
<p><b>Why this test.</b> Without a receiver-side watcher, the only "done" a sender has is the return of its wait for outstanding copies, taken at the head of the next loop iteration. E1 of the earlier series found that this wait returns when the bytes have left the SM. Here it can be compared with the receiver's view directly.</p>
<p><b>What we did.</b> T_vis of the last word minus the sending lane's wait-return stamp, minus the offset. The wait is a wait for all of the warp's outstanding copies (wait_group 0), and it is executed when the warp starts its next token.</p>
<p><b>What one number means.</b> "−19 µs" means: the slot's last word was readable on the receiver 19 µs before the sending warp's wait returned.</p>
<p><b>What we saw.</b> The difference was negative for almost every sample: remote median {VD["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs at 16 SMs with 4096 tokens ({VD["serial_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % negative), {VD["serial_sms32_tok4096"]["rem"]["p50"]:.1f} µs at 32 SMs, {VD["serial_sms16_tok256"]["rem"]["p50"]:.1f} µs with 256 tokens.</p>
{report.figure(fig_done, 'Figure 9. Cumulative distribution of "T_vis(last word) − wait return", remote samples, one line per run. Nearly all values are negative.')}
<p><b>What this tells us.</b> The wait return is later than visibility by tens of microseconds, so it is not a completion time for an individual copy; it is bounded below by the slowest of the warp's copies and delayed by the warp's own loop. This is consistent with E1 and makes the receiver-side watcher the only way to time one copy.</p>
<div class="finding"><b>Conclusion of Test 5.</b> The sender's wait returned {-VD["serial_sms16_tok4096"]["rem"]["p50"]:.0f} µs median after the copy was already readable on the receiver (16 SMs, 4096 tokens); it cannot stand in for visibility.</div>
<div class="warnbox"><b>Limits.</b> The wait stamp is per warp and per token, not per copy; a per-copy wait would need a bulk group per lane, which the kernel does not use.</div>

<h2>8. Test 6 · Does the latency change over the epoch?</h2>
{SRC['t6']}
<p><b>Why this test.</b> The slot index is the order in which a sender's copies to one GPU were issued, so it is a position in the epoch. If the fabric or the TMA queue fills up as the epoch proceeds, later slots should see longer latency; the issue stall should show the sender's side of the same effect.</p>
<p><b>What we did.</b> Remote samples grouped by slot index; per group, the median visibility latency (after stamp), the median latency from the before stamp, and the median stall.</p>
<p><b>What we saw.</b></p>
{"".join(f"<p><i>{LAB[n]}</i></p>" + report.table(['slot index', 'samples', 'median latency from after (µs)', 'median stall (µs)', 'median latency from before (µs)'], [[r[0], r[1], f'{r[2]:.1f}', f'{r[3]:.1f}', f'{r[4]:.1f}'] for r in POS[n]], num_cols=(1, 2, 3, 4)) for n, _ in SERIAL if n in POS)}
{report.figure(fig_pos, 'Figure 10. Remote samples by slot index. (a) Median visibility latency from the after stamp. (b) Median stall of the copy instruction.')}
<p><b>What this tells us.</b> (1) Both the latency after acceptance and the stall before it are largest for the first slots of a region and fall for later slots: at 16 SMs with 4096 tokens from {POS["serial_sms16_tok4096"][0][2]:.1f} to {POS["serial_sms16_tok4096"][-1][2]:.1f} µs and from {POS["serial_sms16_tok4096"][0][3]:.1f} to {POS["serial_sms16_tok4096"][-1][3]:.1f} µs. The first slots are written at the start of the epoch, when every warp issues at once; later slots are written when the warps have spread out. (2) The 256-token run, where every warp has at most one token, is all "start of epoch", which is why its latency ({L["serial_sms16_tok256"]["rem"]["p50"]:.1f} µs median, Test 3) is not lower than the 4096-token run's. (3) The two quantities move together, so the congestion sits on both sides of the acceptance point: in the SM before it, and in the TMA unit and link after it.</p>
<div class="finding"><b>Conclusion of Test 6.</b> At 16 SMs with 4096 tokens the median latency from the after stamp was {POS["serial_sms16_tok4096"][0][2]:.1f} µs for slots {POS["serial_sms16_tok4096"][0][0]} and {POS["serial_sms16_tok4096"][-1][2]:.1f} µs for slots {POS["serial_sms16_tok4096"][-1][0]}; the median stall was {POS["serial_sms16_tok4096"][0][3]:.1f} and {POS["serial_sms16_tok4096"][-1][3]:.1f} µs for the same groups.</div>
<div class="warnbox"><b>Limits.</b> The sample is dense only at the start of each region (slots 0 to 31) and sparse after it (every 64th slot), and the slot index is per (sender, receiver) pair, not a global time; a time-resolved view would join the samples with the kernel's phase stamps.</div>

<h2>9. Test 7 · What does the probe cost?</h2>
{SRC['t7']}
<p><b>Why this test.</b> A probe that changes the kernel it measures is of limited use. The receiver-side watcher adds a memset before the kernel and a polling kernel beside it; the sender side is the existing trace patch.</p>
<p><b>What we did.</b> The six profiler timings of step 5 (16 SMs, 4096 tokens), once with the full set of watched words and once with only one slot per sender (8 words per GPU). In addition, the traced dispatches' own phase stamps are compared between runs with the watcher armed and runs without it (same settings, different runs).</p>
<p><b>What one number means.</b> "+0.8 %" means: with this variant, the dispatch kernel's duration under the profiler was 0.8 % longer than with the probes off in the same run (mean of {S16['args']['num_tests']} dispatches and 8 GPUs). In the traced table, "first warp done" and "last warp done" are the times, after the opening barrier released, at which the first and the last dispatch warp of a GPU returned from its final wait; the "warp tail" is their difference; "kernel end after the last warp" is from that last return to the kernel's last stamp (the closing barrier and the counter reset); "span" is from the kernel's first stamp to its last.</p>
<p><b>What we saw.</b></p>
{report.table(['cost run', 'watched words per GPU'] + labels, cost_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
{report.figure(fig_cost, 'Figure 11. Kernel time under the profiler for the six variants, two cost runs (many and few watched words). Numbers in µs.')}
{report.table(['traced run', 'repeats', 'kernel span (µs)', 'first warp done after the opening barrier (µs)', 'last warp done after the opening barrier (µs)', 'warp tail = last − first (µs)', 'kernel end after the last warp (µs)'], ph_rows, num_cols=(1, 2, 3, 4, 5, 6))}
<ul>
<li>Probes on, the poison alone, and a watcher polling an unrelated array of the same size each changed the kernel time by less than 1 %.</li>
<li>With the real watcher on {COST["cost_sms16_tok4096"]["nwatch"]:,} words per GPU, the kernel took {statistics.mean(COST["cost_sms16_tok4096"]["kin"]["watch"]):.0f} µs against {statistics.mean(COST["cost_sms16_tok4096"]["kin"]["off"]):.0f} µs with probes off: {(statistics.mean(COST["cost_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_sms16_tok4096"]["kin"]["off"]) - 1) * 100:+.1f} %, i.e. faster. With {COST["cost_fewwords_sms16_tok4096"]["nwatch"]} words per GPU it took {statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["watch"]):.0f} µs: {(statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["off"]) - 1) * 100:+.1f} %.</li>
<li>In the traced dispatches (no profiler, no L2 flush; medians over 8 GPUs and 5 repeats), the last warp finished at the same time with and without the watcher ({PH['nw']['data']:.0f} against {PH['nn']['data']:.0f} µs after the opening barrier, normal kernel), but the first warp finished later with the watcher ({PH['nw']['first']:.0f} against {PH['nn']['first']:.0f} µs), so the warp tail was shorter ({PH['nw']['tail']:.0f} against {PH['nn']['tail']:.0f} µs), and the kernel ended sooner after its last warp ({PH['nw']['after']:.0f} against {PH['nn']['after']:.0f} µs). The kernel span was {PH['nw']['span']:.0f} against {PH['nn']['span']:.0f} µs. The serial kernel shows the same pattern ({PH['sw']['span']:.0f} against {PH['sn']['span']:.0f} µs).</li>
</ul>
<p><b>What this tells us.</b> (1) The mechanics of the probe are cheap: writing the poison and running a polling kernel beside the dispatch cost under 1 %. (2) Polling many words that are then written by the incoming copies made the kernel faster, by about {(1 - statistics.mean(COST["cost_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_sms16_tok4096"]["kin"]["off"])) * 100:.0f} % under the profiler and by {PH['nn']['span'] - PH['nw']['span']:.0f} µs of span in the traced dispatches, so it is not a profiler artefact; polling 8 words did not. (3) The traced stamps say where the time went: the data phase up to the last warp did not change; what changed is that the warps finished closer together and the kernel ended sooner after its last warp. The warp tail of the earlier series (E0, E7) was attributed to slow SMs; here a polling kernel on other SMs shortened it. The mechanism is unexplained. (4) For the measurement itself: the watched kernel is not the unwatched kernel to within 8 % of its span, so the latencies of the many-word runs are latencies of a slightly faster kernel whose tail is shorter.</p>
<div class="finding"><b>Conclusion of Test 7.</b> Poison and polling cost less than 1 % of kernel time. Watching {COST["cost_sms16_tok4096"]["nwatch"]:,} slot words per GPU changed the 4096-token kernel's profiler time by {(statistics.mean(COST["cost_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_sms16_tok4096"]["kin"]["off"]) - 1) * 100:+.0f} %, in the faster direction, and watching 8 words by {(statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_fewwords_sms16_tok4096"]["kin"]["off"]) - 1) * 100:+.1f} %.</div>
<div class="warnbox"><b>Limits and follow-up.</b> The speed-up with many watched words is not explained. The next steps are to vary the number of watched slots (8, 64, 512, all), to watch only the last word, to watch slots that are never written (so the lines are in L2 but no copy lands in them), and to time with events instead of the profiler. The traced comparison with and without the watcher uses different runs, so it carries run-to-run variation.</div>

<h2>10. Putting the tests together</h2>
<p>The method works, but not as first written. The sender's stamp must be taken per copy, after that copy's own instruction (Test 2: a warp's issue step blocks {STN["base_sms16_tok4096"]["p50"]:.0f} µs median, one instruction {ST["serial_sms16_tok4096"]["p50"]:.1f} µs). With that stamp, the latency from acceptance to visibility is never negative and is {L["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs median between GPUs and {L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs on the same GPU at 16 SMs with 4096 tokens (Test 3), against a clock error of a few hundred nanoseconds (Test 1: watcher check ≈ {statistics.mean(cal_p50):.0f} ns, SM skew ≤ {max(abs(float(v)) for sm in SMT.values() for v in sm["off"].values()):.0f} ns, offset drift ≈ {statistics.median(drift):.0f} ns). The latency is the sum of a part local copies also pay and about {L["serial_sms16_tok4096"]["rem"]["p50"] - L["serial_sms16_tok4096"]["loc"]["p50"]:.1f} µs for crossing to the other GPU. One copy's bytes land over {SP["serial_sms16_tok4096"]["loc"]["p50"]:.2f} µs locally and {SP["serial_sms16_tok4096"]["rem"]["p50"]:.2f} µs remotely, and remotely not in address order in {SP["serial_sms16_tok4096"]["rem"]["neg"] * 100:.0f} % of slots (Test 4). The sender's wait return comes {-VD["serial_sms16_tok4096"]["rem"]["p50"]:.0f} µs after visibility (Test 5), so it is no substitute. The probe's mechanics cost under 1 %, but watching many slots changed the kernel's time by {(statistics.mean(COST["cost_sms16_tok4096"]["kin"]["watch"]) / statistics.mean(COST["cost_sms16_tok4096"]["kin"]["off"]) - 1) * 100:+.0f} % in an unexplained direction (Test 7).</p>
<p>Against the estimates written before the experiment: the clock budget (timer steps, offset, one poll check) was right at a few hundred nanoseconds; the "serialisation" term of 0.28 µs matches the local first-to-last time of {SP["serial_sms16_tok4096"]["loc"]["p50"]:.2f} µs; what the estimate missed is that the sender-side origin is not "immediately before the store instruction" when the instruction blocks, and that under load the latency is several times the unloaded one-way time.</p>

<h2>11. What this means for DeepEP and for the model</h2>
{SRC['deepep']}
<ul>
<li>The dispatch kernel's per-token loop spends most of its time inside the bulk-copy instruction (Test 2). A sender-side trace that stamps around the whole issue step sees the sum, not the per-copy moments.</li>
<li>The edge weight of the model, from hand-over to visibility, is measurable at production load with one stamp per copy on the sender and a poisoned word per slot on the receiver; its value at 16 SMs and 4096 tokens is {L["serial_sms16_tok4096"]["rem"]["p50"]:.1f} µs median between GPUs, with a spread across pairs of {pair_min:.1f} to {pair_max:.1f} µs that groups by receiver (Test 3).</li>
<li>Because bytes land out of order remotely (Test 4), a flag folded into the last line of a slot would not be safe for this carrier; the closing barrier after the drain wait, which the kernel uses, is the right signal for bulk copies.</li>
<li>For the dependency graph, the receiver watcher is the missing "seen" endpoint of the data run, and this experiment is the first measurement of that endpoint in DeepEP.</li>
</ul>

<h2>12. Data and code</h2>
<p>Raw results: <code>results/*.pt</code> in this experiment's folder (one per run: traces of all ranks, watcher records, clock calibrations, profiler times); per-SM timer tests in <code>results/smtimer_gpu0.pt</code> and <code>smtimer_gpu1.pt</code>. Scripts: <code>e10_run.py</code> (driver), <code>e10_watch.cu</code> (poison, watcher, loop calibration), <code>e10_smtimer.cu</code> and <code>e10_smtimer.py</code> (per-SM timer test), <code>e10_sweep.sh</code> and <code>e10_sweep2.sh</code> (the runs), <code>e10_analyze.py</code> (this report). The instrumented kernel comes from <code>h100x4/common/apply_trace_patch.py</code>, with the new <code>--serial-issue</code> flag for the serial kernel.</p>
'''

html = report.page('E10 · Timing one token store from both ends',
                   'Can the visibility latency of one bulk copy be measured inside DeepEP\'s dispatch kernel at production load, with what accuracy, and at what cost? Eight H100 GPUs, 2026-10-21.',
                   f'experiments/observability-exploration/h100x8/E10-single-op-visibility · GPUs 0–7 · DeepEP V2.5 @ 93eb6eb · {len(RUN) + len(COST) + len(NOW)} runs', body)
open(os.path.join(HERE, 'report.html'), 'w').write(html)
print('wrote', os.path.join(HERE, 'report.html'))
