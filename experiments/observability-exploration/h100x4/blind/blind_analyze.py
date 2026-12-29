"""Build the blind case-study reports from the recorded data.

Writes
  blind/report.html               the whole exercise: what was done, the seven tests applied to all eight cases, the score
  blind/cases/caseNN/report.html  one case: the same seven tests with per-GPU and per-repeat detail

Every number comes from blind_metrics.py (run.pt and nvlink.json of each case and of the baseline). The sealed truth
(sealed/*.json) and the diagnosers' verdicts (verdicts.json) are read only for the score section and the last section
of each case page. The diagnosers' own pages (cases/caseNN/diagnosis.html) are the blind record and are not changed.
"""
import json, os, sys, statistics as st, time, html as H
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common')); sys.path.insert(0, HERE)
import viz, report
from viz import PALETTE, MUTED
import blind_metrics as M

GPU = M.HOST_GPU
G = lambda r: f'GPU {GPU[r]}'
NR = 4
THR = 25.0          # µs: a phase counts as changed when its median differs from the baseline median by at least this much
BUSY = 20.0         # µs: a GPU counts as busy when the timer-kernel probe is wider than this
CASES = sorted(d for d in os.listdir(os.path.join(HERE, 'cases')) if d.startswith('case'))
SEALED = json.load(open(os.path.join(HERE, 'sealed', 'mapping.json')))
TRUTH = {c: json.load(open(os.path.join(HERE, 'sealed', f'{c}.json'))) for c in CASES}
import re as _re
for _t in TRUTH.values():   # the attacker wrote rank numbers; add the GPU name, and µs
    _t['desc'] = _re.sub(r'(?<!\()rank (\d)', lambda m: f'GPU {GPU[int(m.group(1))]} (rank {m.group(1)})', _t['desc']).replace(' us ', ' µs ')
VERD = json.load(open(os.path.join(HERE, 'verdicts.json')))
KIND_NAME = {'control': 'no disturbance', 'foreign_traffic': 'another program sending over NVLink', 'compute_neighbour': 'another program computing on one GPU',
             'host_skew': 'the CPU program of one GPU called late', 'gpu_skew': 'one earlier piece of work delayed the kernel on one GPU', 'routing_incast': 'different token assignment (one GPU receives much more)',
             'misconfiguration': 'a setting: fewer SMs'}

def f0(x): return '—' if x != x else f'{x:,.0f}'
def f1(x): return '—' if x != x else f'{x:,.1f}'
def sg(x): return '—' if x != x else f'{x:+,.0f}'

# =====================================================================================================
# load everything
# =====================================================================================================
BASE = M.analyse(os.path.join(HERE, 'baseline')); SB = M.summary(BASE)
A = {c: M.analyse(os.path.join(HERE, 'cases', c)) for c in CASES}
S = {c: M.summary(A[c]) for c in CASES}
BSENT, BRECV = M.remote_copies(BASE)
PHASES = [('launch_us', 'launch', ''), ('A_wait_us', 'A · start wait', ''), ('B_us', 'B · counts', ''), ('data_us', 'C · sending', ''),
          ('E_us', 'E · end wait', ''), ('F_us', 'F · finish', ''), ('end_to_sync_us', 'after the kernel', '')]


def test1(c):
    a, b = A[c]['args'], BASE['args']
    diff = {k: (b.get(k), a.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    same_route = {r: bool(torch.equal(A[c]['R'][r]['topk_idx'], BASE['R'][r]['topk_idx'])) for r in range(NR)}
    return dict(diff=diff, nfields=len(set(a) | set(b)), same_route=same_route, routing_same=all(same_route.values()))


def test2(c):
    sent, recv = M.remote_copies(A[c]); rows = {}
    for r in range(NR):
        g = GPU[r]; nb, nc = BASE['nvl'][g], A[c]['nvl'][g]
        ptx, prx = sent[r] / BSENT[r], recv[r] / BRECV[r]
        rows[r] = dict(tx_b=nb['tx'], tx_c=nc['tx'], rx_b=nb['rx'], rx_c=nc['rx'], mtx=nc['tx'] / nb['tx'], mrx=nc['rx'] / nb['rx'], ptx=ptx, prx=prx,
                       etx=(nc['tx'] / nb['tx'] / ptx - 1) * 100, erx=(nc['rx'] / nb['rx'] / prx - 1) * 100)
    worst = max(max(v['etx'], v['erx']) for v in rows.values())
    return dict(rows=rows, worst=worst, foreign=worst > 1.0, sent=sent, recv=recv)


def test3(c):
    k = {r: S[c][r]['kineto_us'] / SB[r]['kineto_us'] for r in range(NR)}
    s = {r: S[c][r]['span_us'] / SB[r]['span_us'] for r in range(NR)}
    return dict(kin=k, span=s, kin_max=max(k.values()), span_max=max(s.values()))


def test4(c):
    exc = {(p, r): S[c][r][p] - SB[r][p] for p, _, _ in PHASES for r in range(NR)}
    changed = {k: v for k, v in exc.items() if abs(v) >= THR}
    top = max(exc.items(), key=lambda kv: kv[1])
    return dict(exc=exc, changed=changed, top=top)


def test5(c):
    reps = []
    for i in range(A[c]['nrep']):
        R = A[c]['R']; lag = {r: R[r]['reps'][i]['entry_lag_us'] for r in range(NR)}
        late = max(lag, key=lag.get); L = lag[late]; call = R[late]['reps'][i]['call_lag_us']
        if L < THR: kind = 'none'
        elif call >= 0.8 * L: kind = 'host'
        elif call <= 0.2 * L: kind = 'gpu'
        else: kind = 'mixed'
        reps.append(dict(late=late, lag=L, call=call, launch=R[late]['reps'][i]['launch_us'], kind=kind))
    kinds = [x['kind'] for x in reps]; lates = [x['late'] for x in reps if x['kind'] != 'none']
    verdict = 'none'
    for k in ('host', 'gpu'):
        if kinds.count(k) >= 4 and len(set(lates)) == 1: verdict = k
    if verdict == 'none' and sum(k != 'none' for k in kinds) >= 2: verdict = 'inconsistent'
    return dict(reps=reps, verdict=verdict, late=(lates[0] if lates else None), n_late=sum(k != 'none' for k in kinds))


def test6(c):
    pr = {r: S[c][r]['probe_us'] for r in range(NR)}
    busy = [r for r in range(NR) if pr[r] > BUSY]
    return dict(probe=pr, busy=busy, probe_max={r: S[c][r]['probe_max_us'] for r in range(NR)})


def test7(c):
    out = {}; sent, _ = M.remote_copies(A[c])
    for r in range(NR):
        s, b = S[c][r], SB[r]
        lm = [s['lat_med'][d] for d in range(NR)]
        out[r] = dict(c1=s['c1'] / b['c1'], c2=s['c2'] / b['c2'], c3=s['c3'] / b['c3'], lat_spread=max(lm) / min(lm), lat=st.mean(lm), lat_b=st.mean(b['lat_med'][d] for d in range(NR)),
                      gap=s['max_gap_max'], gap_b=b['max_gap_max'], first=s['first_done_us'], first_b=b['first_done_us'],
                      rate=sent[r] / s['data_us'], rate_b=BSENT[r] / b['data_us'])
    return dict(rank=out, max_gap=max(v['gap'] for v in out.values()), max_first=max(v['first'] for v in out.values()),
                lat_spread=max(v['lat_spread'] for v in out.values()))


T = {c: dict(t1=test1(c), t2=test2(c), t3=test3(c), t4=test4(c), t5=test5(c), t6=test6(c), t7=test7(c)) for c in CASES}
GAP_B = max(SB[r]['max_gap_max'] for r in range(NR)); FIRST_B = max(SB[r]['first_done_us'] for r in range(NR))


def decide(c):
    """The written rule list of section 10, applied in order. Returns (kind, one-line reason, rule number)."""
    t = T[c]
    if t['t1']['diff']: return 'misconfiguration', 'a saved setting differs: ' + ', '.join(f'{k} {v[0]} → {v[1]}' for k, v in t['t1']['diff'].items()), 1
    if not t['t1']['routing_same']: return 'routing_incast', 'the token assignment differs from the clean run', 2
    if t['t2']['foreign']: return 'foreign_traffic', f'the NVLinks carried {t["t2"]["worst"]:,.0f} % more bytes than the dispatch itself sends', 3
    if len(t['t6']['busy']) == 1: r = t['t6']['busy'][0]; return 'compute_neighbour', f'{G(r)} alone was busy before and after the dispatch (probe time {t["t6"]["probe"][r]:.0f} µs)', 4
    if t['t5']['verdict'] == 'host': return 'host_skew', f'{G(t["t5"]["late"])} started its kernel last in every run, and its CPU program called late by the same amount', 5
    if t['t5']['verdict'] == 'gpu': return 'gpu_skew', f'{G(t["t5"]["late"])} started its kernel last in every run, although its CPU program called on time', 6
    if not t['t4']['changed']: return 'control', 'no step on any GPU changed by 25 µs or more', 7
    return 'unexplained', 'none of the rules applies', 8


DEC = {c: decide(c) for c in CASES}

# =====================================================================================================
# source-code pointers
# =====================================================================================================
B = 'experiments/observability-exploration/h100x4/blind/'; C = 'experiments/observability-exploration/h100x4/common/'
PRI = C + 'dispatch.cuh.pristine'; PATCH = C + 'apply_trace_patch.py'
SRC = {
 'setup': report.source_box([
    ('one case is recorded (NVLink read, noise start, driver run, NVLink read, noise stop, scrub, seal)', report.src(B + 'attack.py', 'def run_case(')),
    ('the eight perturbations and their flags', report.src(B + 'attack.py', 'ATTACKS = {')),
    ('the shuffled order and the sealed mapping', report.src(B + 'attack.py', 'rng.shuffle(order)')),
    ('fields removed from the recorded file (scrubbing)', report.src(B + 'attack.py', 'def scrub(')),
    ('foreign NVLink traffic process', report.src(B + 'noise/noise_nccl.py', 'dist.all_to_all_single(y, x)')),
    ('compute neighbour process', report.src(B + 'noise/noise_compute.py', 'while not os.path.exists(stop_file):')),
    ('run driver: warm-up, Kineto timing, traced repeats', report.src(C + 'run_dispatch.py', '# warm-up (JIT compile + first-touch)') + ', ' + report.src(C + 'run_dispatch.py', 't_off = bench_kineto(') + ', ' + report.src(C + 'run_dispatch.py', 'for r in range(args.repeats):')),
    ('host delay and GPU delay (flag perturbations)', report.src(C + 'run_dispatch.py', "if args.skew_mode == 'host':") + ', ' + report.src(C + 'run_dispatch.py', 'hc.spin_us(args.skew_us)')),
    ('routing generator (ratio flag)', report.src(C + 'run_dispatch.py', 'scores = get_unbalanced_scores(')),
 ]),
 'stamps': report.source_box([
    ('kernel entry, opening barrier arrive / release (per SM)', report.src(PATCH, 'TR[trace::kSM + sm_idx * 32 + 0] = trace::now()') + ', ' + report.src(PATCH, 'TR[trace::kSM + sm_idx * 32 + 1] = trace::now()') + ', ' + report.src(PATCH, 'TR[trace::kSM + sm_idx * 32 + 2] = trace::now()')),
    ('all counts received (SM 0)', report.src(PATCH, 'TR[trace::kSM + 6] = trace::now()')),
    ('per token: wait start, wait end, token loaded, copies issued', report.src(PATCH, 'if (tr_on) t_slot_wait_start = trace::now();') + ', ' + report.src(PATCH, 'TOKREC(token_idx)[5] = trace::now();') + ', ' + report.src(PATCH, 'TOKREC(token_idx)[6] = t_issue;')),
    ('last warp done, closing barrier, kernel end', report.src(PATCH, 'TR[trace::kWarp + global_dispatch_warp * 4 + 1] = t_done') + ', ' + report.src(PATCH, 'TR[trace::kSM + sm_idx * 32 + 9] = trace::now()') + ', ' + report.src(PATCH, 'TR[trace::kSM + sm_idx * 32 + 11] = trace::now()')),
    ('host stamps call / ret / sync and the two timer-kernel samples', report.src(C + 'run_dispatch.py', "if hc is not None: hts['map0'] = hc.sample()") + ', ' + report.src(C + 'run_dispatch.py', "hts['call'] = time.perf_counter_ns()") + ', ' + report.src(C + 'run_dispatch.py', "torch.cuda.synchronize(); hts['sync']")),
    ('timer kernel and its 50-sample bracket', report.src(C + 'gtimer.cu', '__global__ void gt_kernel') + ', ' + report.src(C + 'hostclock.py', 'def sample(self, n=50):')),
    ('GPU-to-GPU clock offsets (ping-pong before and after each repeat)', report.src(C + 'clocksync.py', 'def measure(self, iters=400):') + ', ' + report.src(C + 'run_dispatch.py', 'c0 = cs.measure()')),
    ('phase durations from the stamps', report.src(C + 'traceload.py', 'def phase_durations(rep):')),
    ('all derived numbers of this report', report.src(B + 'blind_metrics.py', 'def analyse(run_dir):')),
 ]),
 't1': report.source_box([('recorded settings', report.src(C + 'run_dispatch.py', "out = dict(args=vars(args), ranks=gathered")), ('routing and destination counts', report.src(C + 'run_dispatch.py', 'dst_counts = uniq_per_token.sum(dim=0).cpu()')), ('comparison', report.src(B + 'blind_analyze.py', 'def test1(c):'))]),
 't2': report.source_box([('NVLink counters read before and after the whole recording', report.src(B + 'attack.py', 'before = nvlink_totals(); t0 = time.time()') + ', ' + report.src(B + 'attack.py', 'def nvlink_totals():')),
                          ('copies each GPU sends and receives', report.src(B + 'blind_metrics.py', 'def remote_copies(A):')), ('comparison', report.src(B + 'blind_analyze.py', 'def test2(c):'))]),
 't3': report.source_box([('Kineto timing of 20 dispatches, trace off', report.src(C + 'run_dispatch.py', 't_off = bench_kineto(')), ('kernel span from the stamps', report.src(C + 'traceload.py', 'span_us=')), ('comparison', report.src(B + 'blind_analyze.py', 'def test3(c):'))]),
 't4': report.source_box([('phase durations', report.src(C + 'traceload.py', 'def phase_durations(rep):')), ('launch path and time after the kernel', report.src(B + 'blind_metrics.py', 'launch_us=(ph')),
                          ('median over repeats', report.src(B + 'blind_metrics.py', 'def summary(A):')), ('excess and threshold', report.src(B + 'blind_analyze.py', 'def test4(c):'))]),
 't5': report.source_box([('entry stamps on GPU 4\'s clock', report.src(C + 'traceload.py', 'def to_rank0_clock(')), ('entry lag and call lag', report.src(B + 'blind_metrics.py', "R[r]['reps'][i]['entry_lag_us']") + ', ' + report.src(B + 'blind_metrics.py', 'call_lag_us=')),
                          ('host-to-GPU mapping for the launch path', report.src(B + 'blind_metrics.py', 'def host_to_gpu(')), ('classification', report.src(B + 'blind_analyze.py', 'def test5(c):'))]),
 't6': report.source_box([('the probe: a one-thread kernel that reads the GPU clock', report.src(C + 'gtimer.cu', '__global__ void gt_kernel')), ('50 tries, the tightest bracket is kept', report.src(C + 'hostclock.py', 'def sample(self, n=50):')),
                          ('when it runs (before the barrier, after the synchronize)', report.src(C + 'run_dispatch.py', "if hc is not None: hts['map0'] = hc.sample()") + ', ' + report.src(C + 'run_dispatch.py', "if hc is not None: hts['map1'] = hc.sample()")), ('comparison', report.src(B + 'blind_analyze.py', 'def test6(c):'))]),
 't7': report.source_box([('the sending loop with its stamps', report.src(PATCH, 'if (tr_on) t_slot_wait_start = trace::now();')), ('the wait instruction (cp.async.bulk.wait_group 0)', report.src('deep_ep/include/deep_ep/common/ptx.cuh', 'asm volatile("cp.async.bulk.wait_group %0;"')),
                          ('three parts of one token', report.src(C + 'traceload.py', 'def token_parts(rep):')), ('copy latency by destination', report.src(C + 'traceload.py', 'def lane_latencies(rep, K):')),
                          ('longest gap and first completion', report.src(B + 'blind_metrics.py', 'gaps = np.diff(stamps) / 1e3')), ('comparison', report.src(B + 'blind_analyze.py', 'def test7(c):'))]),
 'deepep': report.source_box([('opening barrier of the dispatch kernel (every GPU waits for all four)', report.src(PRI, 'comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,')),
                              ('closing barrier', report.src(PRI, '// Barrier to ensure data arrival')),
                              ('the per-token wait for the previous copies', report.src(PRI, 'ptx::tma_store_wait();')),
                              ('host side: buffer.dispatch()', report.src('deep_ep/buffers/ep.py', '    def dispatch(self,'))]),
 'rules': report.source_box([('the rule list applied to every case', report.src(B + 'blind_analyze.py', 'def decide(c):'))]),
}

# =====================================================================================================
# hand-drawn figures
# =====================================================================================================
BG_SVG = '''<svg viewBox="0 0 880 315" role="img" aria-label="One dispatch on one GPU, from the host call to the host synchronize, with the stamps and the phases A, B, C, E, F">
<defs><marker id="ba" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">One dispatch on one GPU (not to scale)</text>
<text x="20" y="48" class="small">host (CPU)</text><line x1="110" y1="44" x2="860" y2="44" class="ln-mut"/>
<text x="20" y="128" class="small">GPU</text><line x1="110" y1="124" x2="860" y2="124" class="ln-mut"/>
<circle cx="130" cy="44" r="5" class="fill-bad"/><text x="130" y="30" text-anchor="middle" class="small">call</text>
<circle cx="800" cy="44" r="5" class="fill-bad"/><text x="800" y="30" text-anchor="middle" class="small">CPU sees GPU finished</text>
<path d="M130 50 L205 116" class="ln-mut" marker-end="url(#ba)"/><text x="150" y="92" class="small">launch</text>
<rect x="210" y="108" width="110" height="32" rx="4" class="box-warn"/><text x="265" y="128" text-anchor="middle" class="small">A · start wait</text>
<rect x="320" y="108" width="60" height="32" rx="4" class="box-type"/><text x="350" y="128" text-anchor="middle" class="small">B · counts</text>
<rect x="320" y="146" width="330" height="32" rx="4" class="box-acc"/><text x="485" y="166" text-anchor="middle" class="small">C · sending: 240 warps send the tokens</text>
<rect x="650" y="108" width="80" height="32" rx="4" class="box-ok"/><text x="690" y="128" text-anchor="middle" class="small">E · end wait</text>
<rect x="730" y="108" width="20" height="32" rx="4" class="box"/><text x="740" y="100" text-anchor="middle" class="small">F</text>
<path d="M750 116 L798 50" class="ln-mut" marker-end="url(#ba)"/>
<g class="mono">
<text x="210" y="200" text-anchor="middle">entry</text><line x1="210" y1="104" x2="210" y2="188" class="ln-mut"/>
<text x="320" y="214" text-anchor="middle">release</text><line x1="320" y1="104" x2="320" y2="202" class="ln-mut"/>
<text x="380" y="200" text-anchor="middle">counts in</text>
<text x="650" y="200" text-anchor="middle">last warp done</text><line x1="650" y1="104" x2="650" y2="188" class="ln-mut"/>
<text x="730" y="214" text-anchor="middle">close release</text><line x1="730" y1="104" x2="730" y2="202" class="ln-mut"/>
<text x="752" y="200" text-anchor="start">end</text>
</g>
<text x="20" y="246" class="small">A: the start barrier lets a GPU through only when all four GPUs have started the kernel, so one late GPU makes the other three wait here.</text>
<text x="20" y="264" class="small">B and C start together when the barrier opens ("release"). C ends when the last of the 240 sending warps has finished.</text><text x="20" y="282" class="small">E ends when all four GPUs have finished C.</text>
<text x="20" y="300" class="small">Red dots: timestamps written by the CPU program (CPU clock). Everything on the GPU line: timestamps written by the kernel (GPU clock).</text>
</svg>'''

REC_SVG = '''<svg viewBox="0 0 880 340" role="img" aria-label="How one case is recorded: NVLink counters read, noise process started, the run driver records warm-up, Kineto timing and five traced repeats, NVLink counters read again, noise stopped, file scrubbed and sealed. Shaded bars show when each kind of perturbation is active">
<defs><marker id="ra" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" class="fill-mut"/></marker></defs>
<text x="20" y="22" class="head">Recording one case, in time order from left to right</text>
<rect x="20" y="40" width="90" height="54" rx="6" class="box-type"/><text x="65" y="62" text-anchor="middle" class="small">1 · read NVLink</text><text x="65" y="78" text-anchor="middle" class="small">byte counters</text>
<rect x="120" y="40" width="100" height="54" rx="6" class="box-warn"/><text x="170" y="62" text-anchor="middle" class="small">2 · start the dis-</text><text x="170" y="78" text-anchor="middle" class="small">turbing program</text>
<rect x="230" y="40" width="70" height="54" rx="6" class="box"/><text x="265" y="62" text-anchor="middle" class="small">3 · warm-up</text><text x="265" y="78" text-anchor="middle" class="small">3 dispatches</text>
<rect x="310" y="40" width="190" height="54" rx="6" class="box-acc"/><text x="405" y="62" text-anchor="middle" class="small">4 · profiler: 20 dispatches without</text><text x="405" y="78" text-anchor="middle" class="small">timestamps, 20 with</text>
<rect x="510" y="40" width="160" height="54" rx="6" class="box-acc"/><text x="590" y="62" text-anchor="middle" class="small">5 · five traced runs</text><text x="590" y="78" text-anchor="middle" class="small">(Tests 4–7 use these)</text>
<rect x="680" y="40" width="80" height="54" rx="6" class="box-type"/><text x="720" y="62" text-anchor="middle" class="small">6 · read</text><text x="720" y="78" text-anchor="middle" class="small">NVLink again</text>
<rect x="770" y="40" width="95" height="54" rx="6" class="box-ok"/><text x="817" y="62" text-anchor="middle" class="small">7 · stop it,</text><text x="817" y="78" text-anchor="middle" class="small">seal the answer</text>
<text x="20" y="128" class="head">When each kind of disturbance is active</text>
<text x="20" y="156" class="small">separate program</text><rect x="170" y="144" width="600" height="18" rx="3" class="box-bad"/><text x="470" y="157" text-anchor="middle" class="small">NCCL job on GPUs 4–7, or copy / GEMM loop on one GPU: from step 2 to step 7</text>
<text x="20" y="190" class="small">test-program setting</text><rect x="510" y="178" width="160" height="18" rx="3" class="box-bad"/><text x="500" y="191" text-anchor="end" class="small">CPU or GPU delay, in the traced runs only:</text>
<text x="20" y="224" class="small">changed work</text><rect x="230" y="212" width="440" height="18" rx="3" class="box-bad"/><text x="450" y="225" text-anchor="middle" class="small">uneven token assignment, or 4 SMs: every dispatch of steps 3–5</text>
<text x="20" y="262" class="head">One traced run (step 5), on every GPU</text>
<g class="small">
<text x="20" y="284">compare GPU clocks → probe → wait for all four processes → [extra delay, two disturbances only] → write call time</text>
<text x="20" y="302">→ dispatch (kernel writes timestamps) → wait until the GPU has finished → write finish time → probe → save → compare GPU clocks</text>
<text x="20" y="322">"probe" = 50 tiny GPU programs timed from the CPU (Test 6). "compare GPU clocks" = signals sent back and forth between every pair of GPUs (Test 5).</text>
</g>
</svg>'''

# =====================================================================================================
# overview figures
# =====================================================================================================
CC = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(CASES)}

def fig_t2():
    f, ax = viz.fig(8.6, 3.0)
    for i, c in enumerate(CASES):
        rows = T[c]['t2']['rows']
        for r in range(NR):
            ax.scatter([i + (r - 1.5) * 0.12], [rows[r]['mtx'] / rows[r]['ptx']], s=22, color=PALETTE[r], label=G(r) if i == 0 else None, zorder=3)
    ax.axhline(1.0, color=MUTED, lw=1, ls='--'); ax.set_yscale('log')
    ax.set_xticks(range(len(CASES))); ax.set_xticklabels([c.replace('case', 'case ') for c in CASES], fontsize=9)
    ax.set_ylabel('measured ÷ expected\nNVLink bytes sent'); ax.set_title('Test 2: NVLink bytes sent, measured compared with expected')
    ax.legend(fontsize=8, loc='upper left', ncol=4)
    return viz.to_svg(f)


def fig_t3():
    f, ax = viz.fig(8.6, 3.0)
    x = np.arange(len(CASES)); w = 0.36
    kin = [T[c]['t3']['kin_max'] for c in CASES]; spn = [T[c]['t3']['span_max'] for c in CASES]
    ax.bar(x - w / 2, kin, w, color=PALETTE[0], label='profiler time (20 dispatches)')
    ax.bar(x + w / 2, spn, w, color=PALETTE[1], label='traced kernel time (middle of 5 runs)')
    for xi, (k, s) in enumerate(zip(kin, spn)):
        ax.annotate(f'{k:.2f}', (xi - w / 2, k), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
        ax.annotate(f'{s:.2f}', (xi + w / 2, s), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7.5)
    ax.axhline(1.0, color=MUTED, lw=1, ls='--')
    ax.set_xticks(x); ax.set_xticklabels([c.replace('case', 'case ') for c in CASES], fontsize=9); ax.set_ylabel('recording ÷ clean run\n(slowest GPU)')
    ax.set_title('Test 3: how much longer is the dispatch?'); ax.set_ylim(0, max(spn + kin) * 1.18); viz.legend_below(ax, ncol=1)
    return viz.to_svg(f)


def fig_t5():
    f, ax = viz.fig(6.4, 4.4)
    for c in CASES:
        reps = T[c]['t5']['reps']
        ax.scatter([max(0.5, x['call']) for x in reps], [max(0.5, x['lag']) for x in reps], s=26, color=CC[c], label=c.replace('case', 'case '), zorder=3)
    lim = (0.5, 4000)
    ax.plot(lim, lim, color=MUTED, lw=1, ls='--'); ax.axhline(THR, color=MUTED, lw=0.8, ls=':');
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.text(450, 120, 'on the dashed line:\nthe CPU program\ncalled late', fontsize=8, color=MUTED)
    ax.text(0.7, 90, 'left part, high:\nCPU call on time,\nkernel started late', fontsize=8, color=MUTED)
    ax.text(0.7, 6, 'below the dotted line:\nno GPU was late', fontsize=8, color=MUTED)
    ax.set_xlabel('call delay of the latest GPU (µs)'); ax.set_ylabel('start delay of that GPU (µs)')
    ax.set_title('Test 5: the GPU that started last, one point per run'); ax.legend(fontsize=7.5, loc='lower right', ncol=2)
    return viz.to_svg(f)


def fig_t6():
    f, ax = viz.fig(8.6, 3.0)
    for i, c in enumerate(CASES):
        for r in range(NR):
            ax.scatter([i + (r - 1.5) * 0.12], [T[c]['t6']['probe'][r]], s=22, color=PALETTE[r], label=G(r) if i == 0 else None, zorder=3)
    ax.axhline(BUSY, color=MUTED, lw=1, ls='--'); ax.set_yscale('log'); ax.set_ylim(2, 2000)
    ax.set_xticks(range(len(CASES))); ax.set_xticklabels([c.replace('case', 'case ') for c in CASES], fontsize=9)
    ax.set_ylabel('probe time (µs)\nmiddle of 10'); ax.set_title('Test 6: probe time on each GPU')
    ax.legend(fontsize=8, loc='upper left', ncol=4)
    return viz.to_svg(f)


def fig_t7():
    f, axs = viz.fig(9.2, 3.2, ncols=2)
    ax = axs[0]
    for i, c in enumerate(CASES):
        for r in range(NR):
            ax.scatter([i + (r - 1.5) * 0.12], [T[c]['t7']['rank'][r]['gap']], s=20, color=PALETTE[r], label=G(r) if i == 0 else None, zorder=3)
    ax.axhline(GAP_B, color=MUTED, lw=1, ls='--'); ax.set_yscale('log')
    ax.set_xticks(range(len(CASES))); ax.set_xticklabels([c[-2:] for c in CASES], fontsize=9); ax.set_xlabel('case')
    ax.set_ylabel('longest pause (µs)'); ax.set_title('(a) Did sending stop for a while?'); ax.legend(fontsize=7, loc='upper left', ncol=2)
    ax = axs[1]
    for i, c in enumerate(CASES):
        for k, (key, lab) in enumerate([('c1', '(a) wait'), ('c2', '(b) read'), ('c3', '(c) start')]):
            v = max(T[c]['t7']['rank'][r][key] for r in range(NR))
            ax.scatter([i + (k - 1) * 0.18], [v], s=22, color=PALETTE[4 + k], label=lab if i == 0 else None, zorder=3)
    ax.axhline(1.0, color=MUTED, lw=1, ls='--')
    ax.set_xticks(range(len(CASES))); ax.set_xticklabels([c[-2:] for c in CASES], fontsize=9); ax.set_xlabel('case')
    ax.set_ylabel('recording ÷ clean run,\ntime per token (largest GPU)'); ax.set_title('(b) Did each token take longer?'); ax.legend(fontsize=7, loc='lower right', ncol=3)
    return viz.to_svg(f)


# =====================================================================================================
# per-case figures
# =====================================================================================================
def median_rep(Ax):
    spans = [max(Ax['R'][r]['reps'][i]['span_us'] for r in range(NR)) for i in range(Ax['nrep'])]
    return int(np.argsort(spans)[len(spans) // 2])


def fig_case_excess(c):
    t4 = T[c]['t4']['exc']
    f, ax = viz.fig(8.6, 3.2)
    x = np.arange(len(PHASES)); w = 0.2
    for r in range(NR):
        ys = [t4[(p, r)] for p, _, _ in PHASES]
        ax.bar(x + (r - 1.5) * w, ys, w, color=PALETTE[r], label=G(r))
    ax.axhspan(-THR, THR, color='#D5DBE2', alpha=0.5, lw=0)
    if max(abs(v) for v in t4.values()) > 50: ax.set_yscale('symlog', linthresh=50)
    else: ax.set_ylim(-50, 50)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n, _ in PHASES], fontsize=8.5, rotation=20)
    ax.set_ylabel('this case − clean run (µs)\nmiddle value of 5 runs'); ax.set_title('Difference per step and GPU (grey band: ±25 µs)')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=4)
    return viz.to_svg(f)


def timeline(ax, Ax, i, title):
    R = Ax['R']; t0 = min(R[r]['reps'][i]['entry0'] for r in range(NR))
    for r in range(NR):
        rp = R[r]['reps'][i]; y = NR - 1 - r; u = lambda v: (v - t0) / 1e3
        ax.barh(y, u(rp['entry0']) - u(rp['call0']), left=u(rp['call0']), color='#D5DBE2', height=0.55)
        ax.barh(y, u(rp['release0']) - u(rp['entry0']), left=u(rp['entry0']), color=PALETTE[3], height=0.55)
        ax.barh(y, u(rp['lastwarp0']) - u(rp['release0']), left=u(rp['release0']), color=PALETTE[0], height=0.55)
        ax.barh(y, u(rp['close0']) - u(rp['lastwarp0']), left=u(rp['lastwarp0']), color=PALETTE[2], height=0.55)
        ax.plot([u(rp['call0'])] * 2, [y - 0.38, y + 0.38], color='#17202A', lw=1.5)
    ax.set_yticks(range(NR)); ax.set_yticklabels([G(r) for r in reversed(range(NR))], fontsize=8.5); ax.set_title(title)
    return min((R[r]['reps'][i]['call0'] - t0) / 1e3 for r in range(NR))


def fig_case_timeline(c):
    ib, ic = median_rep(BASE), median_rep(A[c])
    f, axs = viz.fig(8.6, 4.6, nrows=2, sharex=True)
    lo = min(timeline(axs[0], BASE, ib, f'Clean run, run {ib + 1} of 5'), timeline(axs[1], A[c], ic, f'This case, run {ic + 1} of 5'))
    axs[1].set_xlim(lo - 0.04 * (axs[1].get_xlim()[1] - lo), None)
    axs[1].set_xlabel('µs after the first kernel start (all on GPU 4\'s clock)')
    import matplotlib.patches as mp
    hs = [mp.Patch(color='#D5DBE2', label='launch (CPU call to kernel start)'), mp.Patch(color=PALETTE[3], label='A: waiting at the start barrier'),
          mp.Patch(color=PALETTE[0], label='B + C: sending'), mp.Patch(color=PALETTE[2], label='E: waiting at the end barrier')]
    axs[1].legend(handles=hs, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=2)
    return viz.to_svg(f), ib, ic


def fig_case_progress(c):
    ib, ic = median_rep(BASE), median_rep(A[c])
    f, axs = viz.fig(9.2, 3.2, ncols=2, sharey=True)
    for ax, Ax, i, title in [(axs[0], BASE, ib, f'Clean run, run {ib + 1}'), (axs[1], A[c], ic, f'This case, run {ic + 1}')]:
        for r in range(NR):
            p = Ax['R'][r]['reps'][i]['progress']
            if len(p): ax.plot(p, np.arange(1, len(p) + 1) / len(p) * 100, color=PALETTE[r], lw=1.4, label=G(r))
        ax.set_xlabel('µs after this GPU started sending'); ax.set_title(title); ax.set_xlim(0, None)
    axs[0].set_ylabel('% of this GPU\'s copies\nthat had left'); axs[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(1.05, -0.22), ncol=4)
    return viz.to_svg(f)


def fig_case_probe_lat(c):
    f, axs = viz.fig(9.2, 3.2, ncols=2)
    ax = axs[0]; x = np.arange(NR); w = 0.36
    pb = [SB[r]['probe_us'] for r in range(NR)]; pc = [S[c][r]['probe_us'] for r in range(NR)]
    ax.bar(x - w / 2, pb, w, color=MUTED, label='clean run'); ax.bar(x + w / 2, pc, w, color=PALETTE[1], label='this case')
    for xi, v in enumerate(pc): ax.annotate(f'{v:.0f}', (xi + w / 2, v), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8)
    ax.set_yscale('log'); ax.set_ylim(1, 3000); ax.set_xticks(x); ax.set_xticklabels([G(r) for r in range(NR)], fontsize=8.5)
    ax.set_ylabel('µs, middle of 10'); ax.set_title('(a) Probe time per GPU'); ax.legend(fontsize=8, loc='upper left')
    ax = axs[1]
    for r in range(NR):
        ax.plot(range(NR), [S[c][r]['lat_med'][d] for d in range(NR)], marker='o', color=PALETTE[r], label=f'sender {G(r)}')
        ax.plot(range(NR), [SB[r]['lat_med'][d] for d in range(NR)], marker='o', color=PALETTE[r], ls=':', lw=1, alpha=0.7)
    ax.set_xticks(range(NR)); ax.set_xticklabels([f'to {G(d)}' for d in range(NR)], fontsize=8.5); ax.set_ylim(0, None)
    ax.set_ylabel('copy time, middle value (µs)'); ax.set_title('(b) Copy time by destination (dotted: clean run)'); ax.legend(fontsize=7, loc='lower right', ncol=2)
    return viz.to_svg(f)


# =====================================================================================================
# text shared by both pages: written for a reader who does not read the code
# =====================================================================================================
PARAM = {
    'num_processes': 'number of GPUs used (one program process per GPU)',
    'num_sms': 'SMs the dispatch kernel uses on each GPU',
    'num_tokens': 'tokens each GPU has to send',
    'num_max_tokens': 'largest number of tokens per GPU that the buffers are sized for',
    'hidden': 'numbers in one token',
    'topk': 'experts each token is assigned to',
    'num_experts': 'experts in total (64 on each GPU)',
    'repeats': 'traced runs (runs with timestamps)',
    'num_tests': 'dispatches timed by the profiler',
    'flush_l2': 'empty the GPU cache before each profiled dispatch (1 = yes)',
    'cpu_sync': 'the CPU waits inside the dispatch call until the token counts arrive (1 = yes)',
    'host_ts': 'write CPU timestamps around each traced run (1 = yes)',
    'no_kineto': 'skip the profiler timing (0 = the profiler was used)',
}
STEP_NAME = {p: n for p, n, _ in PHASES}


def terms_html():
    return '''
<div class="card"><b>Words used on this page</b>
<ul style="margin:6px 0 0">
<li><b>GPU 4, 5, 6, 7.</b> The four H100 GPUs used. The test program runs one process on each of them. (Inside DeepEP these processes are called rank 0, 1, 2, 3.)</li>
<li><b>Token, expert.</b> A token is one row of 7,168 numbers (about 14 KB). The model has 256 experts; each GPU holds 64 of them (GPU 4 holds experts 0–63, GPU 5 holds 64–127, and so on). Each token is assigned to 8 experts. The token must be copied to every GPU that holds at least one of its experts.</li>
<li><b>Dispatch.</b> One call of DeepEP's dispatch function. Each of the four GPUs sends each of its 4,096 tokens to the GPUs it is assigned to. The work is done by a GPU program (a <b>kernel</b>) that runs on 16 of the GPU's 132 SMs (processor cores).</li>
<li><b>Warp.</b> A group of 32 GPU threads that run together. The dispatch kernel has 15 sending warps on each SM, so 240 on each GPU.</li>
<li><b>Copy.</b> To send a token, a warp starts one copy of it to each destination GPU. The copy is carried out by a unit inside the SM. The warp later waits until the copy has left the SM.</li>
<li><b>NVLink.</b> The connection between the GPUs. Each GPU has 18 NVLink connections to a switch that connects all eight GPUs of the machine.</li>
<li><b>Timestamp.</b> A reading of a clock, saved during the run. The kernel reads the GPU's clock; the test program on the CPU reads the CPU's clock. Figure 1 shows where.</li>
<li><b>Clean run.</b> A recording with exactly the same settings, with nothing else running on these GPUs. Every case is compared with it. "Difference" always means: value in the case minus value in the clean run.</li>
<li><b>Disturbance.</b> One deliberate change made while a case was recorded (or none). The page for a case does not know which one; the answer is in the last section.</li>
</ul></div>'''


RECORDING_HTML = '''
<p>A <b>recording</b> is one start of the test program. It does the following, in this order:</p>
<ol>
<li>Before the program starts, the NVLink byte counters of GPUs 4–7 are read (Test 2 explains these counters).</li>
<li>The program starts one process on each of GPUs 4–7. Each process makes 4,096 random tokens and assigns each token to 8 random experts, using DeepEP's own random generator with a fixed seed. So the clean run and every case get the same tokens and the same assignment, unless a setting was changed.</li>
<li><b>3 warm-up dispatches.</b> Not used for any number.</li>
<li><b>40 dispatches timed by the PyTorch profiler</b>: 20 without timestamps, then 20 with timestamps. The profiler reports how long the dispatch kernel ran on each GPU. Only the first 20 are used here (Test 3).</li>
<li><b>5 traced runs.</b> In each one: the program measures how far apart the four GPU clocks are; measures how the CPU clock relates to each GPU clock (Test 6); waits until all four processes are ready; writes the CPU time ("call time"); runs one dispatch, during which the kernel writes timestamps (Figure 1); writes the CPU time again when the dispatch call returns and when the GPU has finished; measures the CPU-to-GPU clock relation again; measures the GPU clocks again. Tests 4–7 use these 5 runs.</li>
<li>After the program ends, the NVLink byte counters are read again.</li>
</ol>
<p>Everything is saved: the settings the program was started with, the token assignment, the profiler times, all timestamps of the 5 traced runs, the clock measurements, and the two counter readings. A whole recording takes about 15–18 s.</p>'''


TEST_TITLE = {
    1: 'Was the dispatch given the same work as in the clean run?',
    2: 'Did another program send data over NVLink at the same time?',
    3: 'How much longer did the dispatch take?',
    4: 'In which step of the dispatch, and on which GPU, did the time change?',
    5: 'Did one GPU start late, and was its CPU program late or the GPU itself?',
    6: 'Was a GPU busy with other work just before and just after the dispatch?',
    7: 'What happened while the tokens were being sent?',
}

WHY = {
    1: 'How long a dispatch takes depends on the work it is given: how many tokens, to which GPUs, with how many SMs. If the work is different, a different time is expected and is not a fault. So we first check that the work is the same.',
    2: 'The tokens travel over NVLink. If another program sends data over the same links at the same time, the dispatch can be slowed, and the dispatch\'s own timestamps cannot show that other program. Hardware byte counters can.',
    3: 'This decides whether the case is slower at all, and whether it is slower in every dispatch or only in some.',
    4: 'A dispatch has several steps (Figure 1). Knowing which step got longer, and on which GPU, tells where to look for the cause.',
    5: 'The dispatch kernel starts by waiting until all four GPUs have started it (step A in Figure 1). So if one GPU starts late, the other three wait for it, and their dispatch looks slow although nothing is wrong with them. There are two reasons why a GPU can start late: its CPU program called the dispatch late, or the call was on time but the GPU could not start the kernel at once.',
    6: 'If the GPU is shared with another program, the dispatch must wait its turn. A tiny GPU program that the test program runs anyway (to relate the CPU clock to the GPU clock) shows whether the GPU was free.',
    7: 'Earlier tests look at whole steps. This test looks inside step C, where the 240 warps of each GPU send the tokens, to see whether sending was slower, whether it stopped for a while, and whether one destination GPU was slower than the others.',
}

DID = {
    1: '''<ol>
<li>When the test program starts, it saves the 13 settings it was started with. We put each one next to the clean run's value (table below).</li>
<li>The program also saves, for every token on every GPU, the 8 experts it was assigned to. We compare this list with the clean run's list, token by token.</li>
<li>From the expert list we count, for each sending GPU, how many of its tokens must go to each GPU. Because each GPU holds 64 experts, the expert number tells the GPU. A token with several experts on the same GPU is sent there once, so it counts once.</li></ol>''',
    2: '''<ol>
<li>Each GPU has hardware counters that add up every byte it sends and every byte it receives over its 18 NVLink connections. The counters only go up. They are read with the command <code>nvidia-smi nvlink</code>.</li>
<li>Right before the test program starts and right after it ends (about 15 s later), we read the counters of GPUs 4–7. The difference between the two readings is the number of bytes each GPU sent and received during the whole recording: all 48 dispatches and the small clock measurements.</li>
<li>We did the same for the clean run. In the clean run only the test program used these GPUs, so its byte counts are what the test program itself moves.</li>
<li>We compute the <b>expected</b> bytes for the case. If the token assignment is the same as in the clean run (Test 1), every dispatch moves the same data, so the expected bytes are the clean run's bytes. If the assignment is different, we scale the clean run's bytes by how many token copies the GPU sends to other GPUs (or receives from them) compared with the clean run, counted from Test 1's table.</li>
<li>We compare the measured bytes with the expected bytes.</li></ol>''',
    3: '''<ol>
<li><b>Profiler time.</b> During 20 dispatches without timestamps, the PyTorch profiler records how long the dispatch kernel ran on each GPU. Before each of these dispatches the program empties the GPU cache and makes the four processes start together. We take the average of the 20.</li>
<li><b>Traced kernel time.</b> In each of the 5 traced runs, the kernel writes the GPU clock at its first instruction and at its last instruction (Figure 1, "entry" and "end"). The difference is how long the kernel ran. We take the middle value (median) of the 5 runs.</li>
<li>For both, we divide the case's value by the clean run's value.</li></ol>''',
    4: f'''<ol>
<li>In each of the 5 traced runs, on each GPU, we compute the duration of each step from the timestamps:
<ul>
<li><b>launch</b>: from the CPU's call time to the kernel's first instruction;</li>
<li><b>A · start wait</b>: from the moment this GPU's kernel reached the start barrier to the moment the barrier let it through (that is, when all four GPUs had reached it);</li>
<li><b>B · counts</b>: from the barrier release until this GPU had received from every GPU the number of tokens it will get;</li>
<li><b>C · sending</b>: from the barrier release until the last of this GPU's 240 sending warps had finished (B and C start at the same moment and overlap);</li>
<li><b>E · end wait</b>: from the end of sending to the release of the end barrier (when all four GPUs had finished sending);</li>
<li><b>F · finish</b>: from the end barrier to the kernel's last instruction;</li>
<li><b>after the kernel</b>: from the kernel's last instruction to the moment the CPU program saw that the GPU had finished.</li></ul></li>
<li>For each step and GPU we take the middle value of the 5 runs, and subtract the clean run's middle value.</li>
<li>We call a step <b>changed</b> when this difference is at least {THR:.0f} µs, up or down. (Why {THR:.0f} µs: in the case that turned out to have no disturbance, no step moved by more than 20 µs.)</li></ol>''',
    5: f'''<ol>
<li>Each GPU's clock has its own zero, so timestamps from two GPUs cannot be compared directly. Just before and just after each traced run, the program measures the difference between each GPU's clock and GPU 4's clock: a GPU thread sends a signal to the other GPU and back, 400 times, and both sides write their clock. We use these differences to put all timestamps on GPU 4's clock. The two measurements (before and after) agree to within 2 µs.</li>
<li><b>Start delay</b> of a GPU: how much later its kernel started than the first of the four kernels.</li>
<li><b>Call delay</b> of a GPU: how much later its CPU program called the dispatch than the first of the four programs. All four programs read the same CPU clock, so this needs no correction.</li>
<li><b>Launch time</b> of a GPU: from its own call to its own kernel start. This needs the CPU time converted to GPU time, which is accurate to about 5 µs when the GPU is free (Test 6).</li>
<li>In each run we take the GPU with the largest start delay and classify the run: start delay below {THR:.0f} µs → no GPU was late; call delay at least 80 % of the start delay → <b>the CPU program was late</b>; call delay at most 20 % of the start delay → <b>the GPU was late</b> (the call came on time but the kernel did not start).</li></ol>''',
    6: f'''<ol>
<li>To convert CPU time to GPU time, each process starts a tiny GPU program (one thread that only reads the GPU clock) and measures on the CPU how long it takes until the answer comes back. It does this 50 times and keeps the fastest try. We call half of that fastest round trip the <b>probe time</b>.</li>
<li>This is done twice in each traced run: once before the dispatch (before the processes wait for each other) and once after the GPU has finished the dispatch. So per GPU there are 10 probe times; we take their middle value.</li>
<li>On a free GPU the probe time is about 5 µs. A tiny program can only take much longer if the GPU is running other work that it has to wait for. We call a GPU <b>busy</b> if its probe time is above {BUSY:.0f} µs.</li></ol>''',
    7: '''<p>How sending works: each of the 240 warps of a GPU takes tokens one after another. For each token it (a) waits until the copies it started for its previous token have left the SM, (b) reads the token from GPU memory, (c) starts one copy of the token to each destination GPU. The kernel writes a timestamp after each of these steps, for every token, and the moment each copy has left the SM.</p>
<ol>
<li><b>Time per token</b>: for each of (a), (b), (c), the middle value over all tokens of all 5 runs, on each GPU.</li>
<li><b>Copy time</b>: from starting a copy to the moment it has left the SM. Middle value per destination GPU.</li>
<li><b>Longest pause</b>: we take all moments at which a copy of this GPU left the SM, in time order, and find the longest stretch in which no copy left. Also the <b>first copy</b>: how long after the start of sending the first copy left.</li>
<li><b>Sending rate</b>: the number of token copies this GPU sends to other GPUs in one dispatch, divided by the duration of step C.</li></ol>''',
}

CANNOT = {
    1: 'It only sees what the program writes down. A different software version, GPU clock speed or driver setting would not appear here.',
    2: 'The counters are read only twice, about 15 s apart. So they cannot say when the extra bytes moved, whether they moved during a dispatch, or which program sent them. Reading the counters during the dispatch would disturb it, so this was not done.',
    3: 'Kernel times say nothing about the time before the kernel starts or after it ends, and nothing about why it is slow.',
    4: 'It shows where the time went, not why. One clean run of 5 traced runs gives only a rough idea of normal variation.',
    5: 'It cannot say why a CPU program was late, or what kept a GPU from starting.',
    6: 'It shows that a GPU was busy, not with what.',
    7: 'The copy time ends when the copy leaves the sending SM, so nothing here shows when the data arrived at the other GPU.',
}


def test_section(n, did_extra='', saw='', tells='', cannot_extra='', num=None):
    h = num if num is not None else n
    return f'''
<h2>{h}. Test {n} · {TEST_TITLE[n]}</h2>
<h3>Why this test</h3><p>{WHY[n]}</p>
<h3>What we did</h3>{DID[n]}{did_extra}
{SRC['t' + str(n)]}
<h3>What we saw</h3>{saw}
<h3>What this tells us</h3>{tells}
<div class="warnbox"><b>What Test {n} cannot tell.</b> {CANNOT[n]}{(' ' + cannot_extra) if cannot_extra else ''}</div>'''


def ul(items): return '<ul>' + ''.join(f'<li>{x}</li>' for x in items) + '</ul>'
def ol(items): return '<ol>' + ''.join(f'<li>{x}</li>' for x in items) + '</ol>'


def changed_list(c):
    ch = T[c]['t4']['changed']
    if not ch: return 'nothing'
    by = {}
    for (p, r), v in sorted(ch.items(), key=lambda kv: -abs(kv[1])):
        by.setdefault(p, []).append(f'{G(r)} {sg(v)} µs')
    return '; '.join(f'{STEP_NAME[p]}: ' + ', '.join(v) for p, v in by.items())


def outcome_cells(c):
    t = T[c]
    t1 = ('setting changed: ' + ', '.join(f'{k} {v[0]} → {v[1]}' for k, v in t['t1']['diff'].items())) if t['t1']['diff'] else ('token assignment changed' if not t['t1']['routing_same'] else 'same work')
    t2 = f'{t["t2"]["worst"]:+,.0f} % more than expected' if t['t2']['foreign'] else 'as expected'
    t3 = f'profiler ×{t["t3"]["kin_max"]:.2f}, traced ×{t["t3"]["span_max"]:.2f}'
    t4 = changed_list(c) if len(changed_list(c)) < 150 else changed_list(c)[:147] + '…'
    v5 = t['t5']
    if v5['verdict'] == 'host': t5 = f'{G(v5["late"])} started last in every run; its CPU call was late by the same amount'
    elif v5['verdict'] == 'gpu': t5 = f'{G(v5["late"])} started last in every run; its CPU call was on time'
    elif v5['verdict'] == 'inconsistent': t5 = f'a GPU was late in {v5["n_late"]} of 5 runs, not always the same one'
    else: t5 = 'no GPU started late'
    t6 = ('busy: ' + ', '.join(f'{G(r)} ({t["t6"]["probe"][r]:.0f} µs)' for r in t['t6']['busy'])) if t['t6']['busy'] else 'all free (about 5 µs)'
    t7r = t['t7']; t7 = []
    if t7r['max_gap'] > 3 * GAP_B: t7.append(f'pauses of up to {t7r["max_gap"]:,.0f} µs')
    if t7r['max_first'] > 3 * FIRST_B: t7.append(f'first copy left {t7r["max_first"]:.0f} µs after the start')
    lo = min(min(t7r['rank'][r][k] for k in ('c1', 'c2', 'c3')) for r in range(NR)); hi = max(max(t7r['rank'][r][k] for k in ('c1', 'c2', 'c3')) for r in range(NR))
    if hi > 1.15 or lo < 0.85: t7.append(f'time per token ×{lo:.2f} to ×{hi:.2f}')
    return [t1, t2, t3, t4, t5, t6, '; '.join(t7) or 'as in the clean run']


# ---------- per-case observations and conclusions, one function per test ----------
def saw_tells(c):
    t = T[c]; Sc = S[c]; Ax = A[c]; out = {}
    sent, recv = M.remote_copies(Ax)
    # Test 1
    diff = t['t1']['diff']
    s = [('All 13 settings are the same as in the clean run.' if not diff else 'One setting is different: ' + '; '.join(f'<b>{k}</b> ({PARAM[k]}) is {v[1]} here and {v[0]} in the clean run' for k, v in diff.items()) + '. The other 12 are the same.'),
         ('The expert assignment is the same as in the clean run for every token on every GPU.' if t['t1']['routing_same'] else
          f'The expert assignment is different from the clean run on all four GPUs. In this case every token of every GPU is assigned to at least one expert on GPU 4, and a token goes to {Ax["R"][0]["k_mean"]:.2f} GPUs on average instead of {BASE["R"][0]["k_mean"]:.2f}.')]
    if diff: tl = f'The dispatch was asked to do something different from the clean run: the same tokens to the same GPUs, but with {Ax["args"]["num_sms"]} SMs per GPU instead of {BASE["args"]["num_sms"]}. A different time is therefore expected. The remaining tests check whether anything else changed too.'
    elif not t['t1']['routing_same']: tl = f'The work is different: GPU 4 must now receive {recv[0]:,} token copies from the other GPUs in each dispatch (clean run {BRECV[0]:,}), and GPUs 5–7 only about {round(st.mean(recv[r] for r in (1, 2, 3))):,} each (clean run about {round(st.mean(BRECV[r] for r in (1, 2, 3))):,}). Since the setting that controls the assignment is not in the saved settings list (it was removed before the case was handed over), only its effect on the assignment is visible. The remaining tests check how the dispatch coped with this work.'
    else: tl = 'The dispatch was given exactly the same work as in the clean run. So any difference in time must come from how the work was carried out, not from the work itself.'
    out[1] = (ul(s), f'<p>{tl}</p>')
    # Test 2
    rows = t['t2']['rows']
    if t['t2']['foreign']:
        s2 = [f'Every GPU sent and received about {rng((rows[r]["mtx"] for r in range(NR)), "{:.0f}")} times the expected number of bytes: for example GPU 4 sent {Ax["nvl"][4]["tx"] / 2**20:,.0f} GiB, where {BASE["nvl"][4]["tx"] / 2**20:.1f} GiB were expected.',
              'The extra bytes are about the same on all four GPUs, in both directions.']
        tl2 = 'The dispatch cannot send more than its token assignment requires, and the assignment is the same as in the clean run. So another program moved a very large amount of data over the NVLinks of GPUs 4–7 during this recording.'
    else:
        _w = max(abs(rows[r][k]) for r in range(NR) for k in ('etx', 'erx'))
        s2 = [f'On every GPU, the bytes sent and the bytes received match the expected value to within {"0.01" if _w < 0.01 else f"{_w:.2f}"} % (of about 13.5 GiB per GPU and direction{", a few KiB" if _w < 0.01 else ""}).']
        if not t['t1']['routing_same']: s2.append(f'Expected here is not "the same as the clean run": GPU 4 sends fewer copies than in the clean run, so it sent only {rows[0]["mtx"]:.3f} times the clean run\'s bytes, and the assignment predicts {rows[0]["ptx"]:.3f} times.')
        tl2 = 'Every byte is explained by the dispatch\'s own work. No other program used the NVLinks of these GPUs during the recording.'
    out[2] = (ul(s2), f'<p>{tl2}</p>')
    # Test 3
    k, sp = t['t3']['kin'], t['t3']['span']
    s3 = [f'Profiler time: {rng(Sc[r]["kineto_us"] for r in range(NR))} µs on the four GPUs, against {rng(SB[r]["kineto_us"] for r in range(NR))} µs in the clean run (×{rng((k[r] for r in range(NR)), "{:.2f}")}).',
          f'Traced kernel time: {rng(Sc[r]["span_us"] for r in range(NR))} µs, against {rng(SB[r]["span_us"] for r in range(NR))} µs in the clean run (×{rng((sp[r] for r in range(NR)), "{:.2f}")}).']
    kin_up, sp_up = t['t3']['kin_max'] >= 1.05, t['t3']['span_max'] >= 1.05
    if t['t3']['kin_max'] < 0.95: tl3 = 'The kernel is faster than in the clean run. With a different token assignment (Test 1) this is possible because there is less to send; it does not mean nothing is wrong (Test 7 compares the sending rate).'
    elif kin_up and sp_up: tl3 = 'The kernel is slower in every dispatch, with and without timestamps.'
    elif sp_up: tl3 = 'Only the traced runs are slower; the 20 profiled dispatches are not. Either the disturbance happened only around the traced runs, or it affects something that the traced runs have and the profiled runs do not (the profiled runs make the four processes start together on the GPU; the traced runs wait for each other on the CPU).'
    else: tl3 = 'The kernel takes as long as in the clean run, in both measurements.'
    out[3] = (ul(s3), f'<p>{tl3}</p>')
    # Test 4
    ch = t['t4']['changed']
    s4 = [f'Changed steps (difference of {THR:.0f} µs or more): {changed_list(c)}.' if ch else f'No step on any GPU changed by {THR:.0f} µs or more. The largest difference is {max(t["t4"]["exc"].values(), key=abs):+.0f} µs.']
    nA = [r for r in range(NR) if t['t4']['exc'][('A_wait_us', r)] >= THR]
    if len(nA) == 3:
        rr = [r for r in range(NR) if r not in nA][0]
        tl4 = f'Three GPUs ({", ".join(G(r) for r in nA)}) waited longer at the start barrier, and {G(rr)} did not. A GPU waits there until all four have arrived. So {G(rr)} arrived last, and the other three waited for it. Test 5 checks this directly.'
    elif not ch: tl4 = 'Nothing changed. The case looks like the clean run.'
    elif all(t['t4']['exc'][('data_us', r)] >= THR for r in range(NR)): tl4 = 'Sending (step C) took longer on all four GPUs alike. The problem is in the sending itself, not in one late GPU.'
    else: tl4 = 'The changes are spread over different steps and GPUs. The per-run values (Figure 3 and Test 7) show how they arise.'
    out[4] = (ul(s4), f'<p>{tl4}</p>')
    # Test 5
    v5 = t['t5']; reps = v5['reps']
    if v5['verdict'] in ('host', 'gpu'):
        x = v5['late']
        s5 = [f'In all 5 runs {G(x)} started last, by {rng(r_["lag"] for r_ in reps)} µs.',
              f'Its CPU program called the dispatch {rng(r_["call"] for r_ in reps)} µs after the first program.',
              f'Its launch time was {rng(r_["launch"] for r_ in reps)} µs (clean run: about {SB[x]["launch_us"]:.0f} µs).']
        tl5 = (f'The call came late by about as much as the kernel started late, and the launch time was normal. So the delay was in {G(x)}\'s CPU program, before it called the dispatch.' if v5['verdict'] == 'host'
               else f'The call came on time, but the kernel started hundreds of µs later than usual. So the delay was on {G(x)} itself, between the call and the kernel start: the GPU could not start the kernel at once.')
    elif v5['verdict'] == 'inconsistent':
        s5 = [f'In {v5["n_late"]} of the 5 runs one GPU started at least {THR:.0f} µs after the others, but it was not always the same GPU: ' + ', '.join(f'run {i + 1}: ' + (f'{G(r_["late"])} by {r_["lag"]:,.0f} µs' if r_['kind'] != 'none' else 'none') for i, r_ in enumerate(reps)) + '.']
        if any(t['t4']['exc'][('A_wait_us', r)] >= THR for r in range(NR)):
            tl5 = 'There is no single late GPU. So the longer start waits seen in Test 4 do not come from one slow CPU program or one busy GPU.'
        else:
            tl5 = f'No GPU was late in a consistent way. Single late starts of this size (up to {max(r_["lag"] for r_ in reps):.0f} µs here) also happen in the clean run (up to {max(rp["entry_lag_us"] for r in range(NR) for rp in BASE["R"][r]["reps"]):.0f} µs), and Test 4 found no longer start wait.'
    else:
        s5 = [f'In every run all four kernels started within {max(r_["lag"] for r_ in reps):.0f} µs of each other (clean run: up to {max(rp["entry_lag_us"] for r in range(NR) for rp in BASE["R"][r]["reps"]):.0f} µs).']
        tl5 = 'No GPU started late.'
    out[5] = (ul(s5), f'<p>{tl5}</p>')
    # Test 6
    b6 = t['t6']['busy']
    s6 = [f'Probe time: ' + ', '.join(f'{G(r)} {t["t6"]["probe"][r]:.1f} µs' for r in range(NR)) + f' (clean run: {rng((SB[r]["probe_us"] for r in range(NR)), "{:.1f}")} µs).']
    if b6: s6.append(f'On {", ".join(G(r) for r in b6)} the probe time was this long both before and after the dispatch, in every run (largest {max(t["t6"]["probe_max"][r] for r in b6):.0f} µs).')
    if len(b6) == 1: tl6 = f'{G(b6[0])} was running other work the whole time, not only just before the dispatch. The other three GPUs were free.'
    elif b6: tl6 = 'All four GPUs were running other work the whole time.'
    else: tl6 = 'All four GPUs were free just before and just after the dispatch. If something delayed a kernel (Test 5), it started after the first probe and was over by the second.' if v5['verdict'] == 'gpu' else 'All four GPUs were free just before and just after the dispatch.'
    out[6] = (ul(s6), f'<p>{tl6}</p>')
    # Test 7
    r7 = t['t7']['rank']; s7 = []
    s7.append('Time per token, (a) / (b) / (c), clean run → case: ' + '; '.join(f'{G(r)} {SB[r]["c1"]:.1f} / {SB[r]["c2"]:.1f} / {SB[r]["c3"]:.1f} → {Sc[r]["c1"]:.1f} / {Sc[r]["c2"]:.1f} / {Sc[r]["c3"]:.1f} µs' for r in range(NR)) + '.')
    s7.append(f'Copy time is about the same to every destination GPU: from each sending GPU, the four destinations differ by at most {max(1, round(100 * (t["t7"]["lat_spread"] - 1)))} %.')
    if not t['t1']['routing_same']:
        _to4 = st.mean(Sc[r]['lat_med'][0] for r in (1, 2, 3)); _oth = st.mean(Sc[r]['lat_med'][d] for r in (1, 2, 3) for d in range(NR) if d != 0)
        s7.append(f'From GPUs 5–7, copies to the much busier GPU 4 took {_to4:.2f} µs (average of their middle values), copies to the other GPUs {_oth:.2f} µs; in the clean run all copies from these GPUs took {st.mean(SB[r]["lat_med"][d] for r in (1, 2, 3) for d in range(NR)):.2f} µs.')
    s7.append(f'Longest pause: {", ".join(f"{G(r)} {r7[r]["gap"]:,.0f} µs" for r in range(NR))} (clean run: at most {GAP_B:.0f} µs). First copy left {rng(r7[r]["first"] for r in range(NR))} µs after the start of sending (clean run: {rng((r7[r]["first_b"] for r in range(NR)), "{:.0f}")} µs).')
    s7.append(f'Sending rate: {", ".join(f"{G(r)} {r7[r]["rate"]:.1f}" for r in range(NR))} copies per µs (clean run: {rng((r7[r]["rate_b"] for r in range(NR)), "{:.1f}")}).')
    tl = []
    if t['t7']['max_gap'] > 3 * GAP_B:
        tl.append(f'On {G(max(range(NR), key=lambda r: r7[r]["gap"]))} sending stopped completely for {t["t7"]["max_gap"]:,.0f} µs, while the time per token stayed at the clean run\'s value. So the kernel was not slowed down; it was stopped and then continued at normal speed.' if t['t7']['max_gap'] > 1000 else
                  f'Sending started {rng(r7[r]["first"] for r in range(NR))} µs late on every GPU, not only on the busy one, and then ran at the clean run\'s speed. We do not know why the first copies wait on all GPUs.')
    hi = max(max(r7[r][k] for k in ('c1', 'c2', 'c3')) for r in range(NR)); lo = min(min(r7[r][k] for k in ('c1', 'c2', 'c3')) for r in range(NR))
    if not t['t1']['routing_same']:
        tl.append(f'With a different token assignment the time per token cannot be compared directly (each token now goes to fewer GPUs, so step (c) starts fewer copies). The sending rate can: GPUs 5–7 sent {rng((r7[r]["rate"] for r in (1, 2, 3)), "{:.1f}")} copies per µs instead of {rng((r7[r]["rate_b"] for r in (1, 2, 3)), "{:.1f}")}, so they were held back. Their copy time went up by the same amount to every destination, so the copy times do not show which GPU held them back.')
    elif diff:
        tl.append(f'Each token was handled faster than in the clean run (×{lo:.2f} to ×{hi:.2f}), but there were four times fewer warps, so each GPU sent only {rng((r7[r]["rate"] for r in range(NR)), "{:.1f}")} copies per µs instead of {rng((r7[r]["rate_b"] for r in range(NR)), "{:.1f}")}.')
    elif hi <= 1.15 and lo >= 0.85 and t['t7']['max_gap'] <= 3 * GAP_B:
        tl.append('Sending looked exactly like the clean run.')
    out[7] = (ul(s7), ol(tl) if len(tl) > 1 else ''.join(f'<p>{x}</p>' for x in tl))
    return out


def rng(xs, fmt='{:.0f}'):
    xs = list(xs); lo, hi = min(xs), max(xs)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f'{fmt.format(lo)}–{fmt.format(hi)}'


def narrative(c):
    """Numbered reasoning from this case's numbers to the conclusion. Written after the truth was known; every number is computed."""
    t = T[c]; Sc = S[c]; Ax = A[c]; kind = DEC[c][0]; L = []
    others = lambda r0: [r for r in range(NR) if r != r0]
    sent, recv = M.remote_copies(Ax)
    if kind == 'routing_incast':
        L.append(f'Test 1: the settings are the clean run\'s, but the token assignment is not. Every token of every GPU goes to GPU 4, and each token goes to {Ax["R"][0]["k_mean"]:.2f} GPUs instead of {BASE["R"][0]["k_mean"]:.2f}. So per dispatch GPU 4 receives {recv[0]:,} copies from the other GPUs (clean run {BRECV[0]:,}), while GPUs 5–7 receive {rng(recv[r] for r in (1, 2, 3)) } each (clean run {rng(BRECV[r] for r in (1, 2, 3))}). GPU 4 sends only {sent[0]:,} copies to other GPUs (clean run {BSENT[0]:,}); GPUs 5–7 send {rng(sent[r] for r in (1, 2, 3))} (clean run {rng(BSENT[r] for r in (1, 2, 3))}).')
        L.append(f'Test 2: the NVLink bytes match this new assignment to within {abs(t["t2"]["worst"]):.1f} %. No other traffic was on the links.')
        L.append(f'Tests 3 and 4: the kernel is {100 * (1 - t["t3"]["kin_max"]):.0f} % shorter, because there is less to send. GPU 4 finishes its own sending {-t["t4"]["exc"][("data_us", 0)]:.0f} µs earlier than in the clean run and then waits {t["t4"]["exc"][("E_us", 0)]:.0f} µs longer at the closing barrier, for GPUs 5–7. GPUs 5–7 send {100 * (1 - st.mean(sent[r] / BSENT[r] for r in (1, 2, 3))):.0f} % fewer copies than in the clean run, yet their step C is only {rng(-t["t4"]["exc"][("data_us", r)] for r in (1, 2, 3))} µs shorter.')
        L.append(f'Test 7: so GPUs 5–7 send more slowly. Their sending rate is {rng((t["t7"]["rank"][r]["rate"] for r in (1, 2, 3)), "{:.1f}")} copies per µs, against {rng((t["t7"]["rank"][r]["rate_b"] for r in (1, 2, 3)), "{:.1f}")} in the clean run. Their copy time is higher, and about equally higher to every destination: from GPU 5, {", ".join(f"{Sc[1]["lat_med"][d]:.2f} µs to {G(d)}" for d in range(NR))}. So the sender is held back as a whole, not only for the copies to GPU 4.')
        span_c = max(Sc[r]['data_us'] for r in (1, 2, 3)); span_b = max(SB[r]['data_us'] for r in range(NR))
        ib_lo, ib_hi = BRECV[0] / max(SB[r]['data_us'] for r in range(NR)), BRECV[0] / min(SB[r]['data_us'] for r in range(NR))
        L.append(f'What holds them back is most likely GPU 4\'s side. Every token of GPUs 5–7 now goes to GPU 4, so {100 * st.mean(Ax["R"][r]["dst_counts"][0] / sent[r] for r in (1, 2, 3)):.0f} % of their copies to other GPUs go there (clean run: about a third). GPU 4 takes in {recv[0]:,} copies while they are sending (up to {span_c:.0f} µs): {recv[0] / span_c:.1f} copies per µs. In the clean run it took in {BRECV[0]:,} copies at {ib_lo:.1f}–{ib_hi:.1f} copies per µs (depending on which GPU\'s step C is used as the time). So GPU 4\'s intake rose only a little, and the senders slowed down to match it. This is an inference: the kernel writes no timestamp when data arrives at a GPU, so nothing here measures the intake of GPU 4 directly.')
        L.append(f'Not explained here: step B (receiving the token counts) is {rng(t["t4"]["exc"][("B_us", r)] for r in range(NR))} µs longer on every GPU.')
    elif kind == 'misconfiguration':
        L.append(f'Test 1: one setting differs, <code>num_sms</code> = {Ax["args"]["num_sms"]} instead of {BASE["args"]["num_sms"]}. The token assignment is the clean run\'s. So the dispatch was asked to do the same work with a quarter of the SMs: {Ax["args"]["num_sms"] * 15} sending warps instead of {BASE["args"]["num_sms"] * 15}.')
        L.append('Test 2: the same NVLink bytes as the clean run. No other program used the links.')
        L.append(f'Tests 3 and 4: the kernel is ×{t["t3"]["kin_max"]:.2f} longer, and almost all of it is in step C, on every GPU alike ({rng(t["t4"]["exc"][("data_us", r)] for r in range(NR))} µs). Step B is {rng(t["t4"]["exc"][("B_us", r)] for r in range(NR))} µs longer; B runs at the same time as C.')
        L.append(f'Test 7: each token is handled <i>faster</i> than in the clean run (reading a token ×{rng((t["t7"]["rank"][r]["c2"] for r in range(NR)), "{:.2f}")}, starting its copies ×{rng((t["t7"]["rank"][r]["c3"] for r in range(NR)), "{:.2f}")}), but there are four times fewer warps. Each GPU gets {rng((t["t7"]["rank"][r]["rate"] for r in range(NR)), "{:.1f}")} copies per µs out, against {rng((t["t7"]["rank"][r]["rate_b"] for r in range(NR)), "{:.1f}")} in the clean run: half the rate with a quarter of the SMs.')
        L.append('Tests 5 and 6: no GPU was late, no GPU was busy. Nothing outside the kernel changed.')
        L.append('So the cause is the setting itself. A side result: with 16 SMs the dispatch does not get 4 times the rate of 4 SMs, only about twice. So with 16 SMs something other than the number of SMs also limits the rate. This was not tested further.')
    elif kind == 'compute_neighbour':
        b = t['t6']['busy'][0]; ot = others(b); reps = t['t5']['reps']
        L.append('Tests 1 and 2: the settings, the token assignment and the NVLink bytes are as in the clean run. The work is the same, and nothing else used the links.')
        L.append(f'Test 4: the start wait (A) is {rng(t["t4"]["exc"][("A_wait_us", r)] for r in ot)} µs longer on {", ".join(G(r) for r in ot)}, and unchanged on {G(b)}. So three GPUs waited in the opening barrier for {G(b)}.')
        L.append(f'Test 5: {G(b)} started its kernel last in all 5 runs, by {rng(x["lag"] for x in reps)} µs. Its CPU program called <code>buffer.dispatch()</code> only {rng(x["call"] for x in reps)} µs after the first CPU program. So its CPU program was on time, and the delay was on the GPU side, between the call and the kernel start.')
        L.append(f'Test 6: the probe time is {t["t6"]["probe"][b]:.0f} µs on {G(b)} (largest {t["t6"]["probe_max"][b]:.0f} µs), against {rng((t["t6"]["probe"][r] for r in ot), "{:.1f}")} µs on the others. It was this wide both before the dispatch and after it, in every run. So {G(b)} was busy with other work the whole time, not only right before the dispatch.')
        L.append(f'Outside the kernel on {G(b)}: from the kernel\'s last instruction until the CPU program saw that the GPU had finished took {t["t4"]["exc"][("end_to_sync_us", b)]:,.0f} µs more than in the clean run. The CPU program waited milliseconds for the GPU even after the dispatch kernel had finished, which again points to other work on {G(b)}.')
        L.append(f'Test 7: the sending loop runs at the clean run\'s speed (time per token within {100 * max(abs(t["t7"]["rank"][r][k] - 1) for r in range(NR) for k in ("c1", "c2", "c3")):.0f} %). One thing is not explained: on <i>every</i> GPU, the first copy left only {rng(t["t7"]["rank"][r]["first"] for r in range(NR))} µs after the start of sending (clean run {rng((t["t7"]["rank"][r]["first_b"] for r in range(NR)), "{:.0f}")} µs). This adds about the same amount to steps B and C on all GPUs ({rng(t["t4"]["exc"][("data_us", r)] for r in range(NR))} µs in C).')
        L.append(f'So other work kept {G(b)} busy, all the time, and only {G(b)}. The data cannot say which program it belonged to or what it computed.')
    elif kind == 'host_skew':
        L5 = t['t5']; x = L5['late']; ot = others(x); reps = L5['reps']
        L.append('Tests 1 and 2: the settings, the token assignment and the NVLink bytes are as in the clean run.')
        L.append(f'Test 4: the start wait (A) is {rng(t["t4"]["exc"][("A_wait_us", r)] for r in ot)} µs longer on {", ".join(G(r) for r in ot)}. Nothing else changed by {THR:.0f} µs or more.')
        L.append(f'Test 5: {G(x)} started its kernel last in all 5 runs, by {rng(x_["lag"] for x_ in reps)} µs. Its CPU program called <code>buffer.dispatch()</code> {rng(x_["call"] for x_ in reps)} µs after the first CPU program, and its own launch time was {rng(x_["launch"] for x_ in reps)} µs (clean run {SB[x]["launch_us"]:.0f} µs). So the late call explains the whole late entry; once called, the GPU started the kernel as fast as usual.')
        L.append('Test 6: all GPUs were free. Test 7: the sending loop is unchanged.')
        L.append(f'Test 3: the profiler time is unchanged (×{t["t3"]["kin_max"]:.2f}). So whatever made the CPU program late did not happen in the 20 profiled dispatches, only around the traced runs.')
        L.append(f'So the CPU program of {G(x)} was late. The data cannot say why it was late (its own work, or a CPU taken by something else).')
    elif kind == 'gpu_skew':
        L5 = t['t5']; x = L5['late']; ot = others(x); reps = L5['reps']
        L.append('Tests 1 and 2: the settings, the token assignment and the NVLink bytes are as in the clean run.')
        L.append(f'Test 4: the start wait (A) is {rng(t["t4"]["exc"][("A_wait_us", r)] for r in ot)} µs longer on {", ".join(G(r) for r in ot)}, and the launch time of {G(x)} is {t["t4"]["exc"][("launch_us", x)]:.0f} µs longer.')
        L.append(f'Test 5: {G(x)} started its kernel last in all 5 runs, by {rng(x_["lag"] for x_ in reps)} µs. Its CPU program called only {rng(x_["call"] for x_ in reps)} µs after the first CPU program, but its launch time (call to kernel start) was {rng(x_["launch"] for x_ in reps)} µs instead of about {SB[x]["launch_us"]:.0f} µs. So the CPU program was on time, and something on {G(x)} kept the kernel from starting.')
        L.append(f'Test 6: the probe times of {G(x)} are idle ({t["t6"]["probe"][x]:.1f} µs), before the dispatch and after it. So {G(x)} was not busy all the time. The work that delayed the kernel was started after the first probe and was over by the second.')
        L.append(f'Test 3: the profiler time is unchanged (×{t["t3"]["kin_max"]:.2f}), so that work did not happen in the 20 profiled dispatches. Test 7: the sending loop is unchanged.')
        L.append(f'So a piece of earlier work on {G(x)}\'s stream, started just before the dispatch in the traced runs, delayed the kernel start. The data cannot say what that work was.')
    elif kind == 'control':
        mx = max(t['t4']['exc'].items(), key=lambda kv: abs(kv[1]))
        L.append('Tests 1 and 2: the settings, the token assignment and the NVLink bytes are as in the clean run.')
        L.append(f'Tests 3 and 4: the kernel time is ×{t["t3"]["kin_max"]:.2f}. No step on any GPU changed by {THR:.0f} µs or more. The largest difference is {mx[1]:+.0f} µs ({dict((p, n) for p, n, _ in PHASES)[mx[0][0]]}, {G(mx[0][1])}). The launch time is 10–25 µs shorter than in the clean run on every GPU, which is seen in almost all recordings and belongs to the clean run (overview, Test 4).')
        L.append(f'Test 5: no GPU started its kernel more than {max(x["lag"] for x in t["t5"]["reps"]):.0f} µs after the first. Test 6: all GPUs were free. Test 7: the sending loop is unchanged, with no stops.')
        L.append('So nothing was found. This does not prove that nothing was done: a disturbance smaller than about 25 µs, or one outside the recorded dispatches, would not show.')
    elif kind == 'foreign_traffic':
        reps = t['t5']['reps']
        per = []
        for i in range(Ax['nrep']):
            big = []
            for p, n, _ in PHASES:
                hit = [(r, Ax['R'][r]['reps'][i][p] - SB[r][p]) for r in range(NR) if Ax['R'][r]['reps'][i][p] - SB[r][p] > 1000]
                if hit: big.append(f'{n} on {"all four GPUs" if len(hit) == 4 else ", ".join(G(r) for r, _ in hit)} ({rng((v / 1e3 for _, v in hit), "{:.1f}")} ms)')
            per.append(f'<li>run {i + 1}: ' + ('; '.join(big) if big else 'no phase above 1 ms') + '</li>')
        L.append(f'Test 2: during the recording, every GPU sent and received about {rng((t["t2"]["rows"][r]["mtx"] for r in range(NR)), "{:.0f}")} times the bytes of the clean run, although the token assignment is the clean run\'s (Test 1). So another program moved large amounts of data over the links of all four GPUs.')
        L.append(f'Tests 3 and 4: the kernel is longer in every dispatch (profiler ×{t["t3"]["kin_max"]:.2f}), and in the traced runs the extra time lands in a different phase each time. Steps that took more than 1 ms longer than in the clean run:<ul style="margin:4px 0">{"".join(per)}</ul>When a kernel is stopped, the stopped time is added to whatever step it is in; the GPUs that were not stopped then wait for it at the next barrier.')
        L.append(f'Test 5: there is no consistent late GPU: the last-entering GPU changes, and in some runs no GPU is late.')
        L.append(f'Test 6: all four GPUs are busy, with probe times of {rng(t["t6"]["probe"][r] for r in range(NR))} µs. So the other program ran on all four GPUs, all the time.')
        r7 = max(range(NR), key=lambda r: t['t7']['rank'][r]['gap'])
        L.append(f'Test 7: on {G(r7)}, in one run, no copy completed for {t["t7"]["rank"][r7]["gap"]:,.0f} µs in the middle of sending. Outside such stops, the time per token and the copy time are at the clean run\'s values (within {100 * max(abs(t["t7"]["rank"][r][k] - 1) for r in range(NR) for k in ("c1", "c2", "c3")):.0f} %). So the dispatch was not slowed while it ran; it was stopped and restarted. That is how a GPU behaves when it switches between two processes in time slices.')
        L.append('So another job used all four GPUs and their NVLinks. The data cannot say which job; the large symmetric traffic fits an all-to-all collective, but that is a guess.')
    return '<ol>' + ''.join(f'<li>{x}</li>' for x in L) + '</ol>'



# =====================================================================================================
# per-case report
# =====================================================================================================
ORIG_NOTES = {
    'case01': 'The original page explains the longer step B (+35 µs) with "count messages wait behind token data", quoting an earlier experiment. That earlier result was later corrected (its large values came from receiving GPUs that started late), so the longer step B is left unexplained here.',
    'case03': 'The original page explains the late start of GPU 5 with "the kernel launch waits 1–2 ms beside other GPU work", quoting an earlier experiment. That earlier number was later found to be the time the CPU spent queueing the other work in the same program. Here the other work came from a separate program, and Test 6 shows directly that GPU 5 was busy.',
    'case06': 'The original page explains the late start of GPU 6 with "the kernel launch waits 1–2 ms beside other GPU work", quoting an earlier experiment. That earlier number was later found to be the time the CPU spent queueing the other work in the same program. Here the other work came from a separate program, and Test 6 shows directly that GPU 6 was busy.',
    'case07': 'The original page compares this case with an earlier experiment in which NCCL ran inside the same program as the dispatch. That comparison is not needed and is not repeated here.',
}


def case_page(c):
    t = T[c]; Sc = S[c]; Ax = A[c]; ST = saw_tells(c)
    fig_ex = fig_case_excess(c); fig_tl, ib, ic = fig_case_timeline(c); fig_pr = fig_case_progress(c); fig_pl = fig_case_probe_lat(c)
    sent, recv = M.remote_copies(Ax)
    # Test 1 tables
    par_rows = [[f'<code>{k}</code>', PARAM.get(k, ''), str(BASE['args'].get(k)), (f'<b>{Ax["args"].get(k)}</b>' if Ax['args'].get(k) != BASE['args'].get(k) else str(Ax['args'].get(k)))] for k in BASE['args']]
    dc_rows = [[G(r)] + [' / '.join(f'{x:,}' for x in BASE['R'][r]['dst_counts'])] + [' / '.join(f'{x:,}' for x in Ax['R'][r]['dst_counts'])] + ['yes' if t['t1']['same_route'][r] else 'no'] for r in range(NR)]
    ex1 = Ax['R'][0]['dst_counts']
    # Test 2 table
    n2 = [[G(r), f'{BASE["nvl"][GPU[r]]["tx"] / 2**20:.3f}', f'{Ax["nvl"][GPU[r]]["tx"] / 2**20:,.3f}', f'{BASE["nvl"][GPU[r]]["tx"] * t["t2"]["rows"][r]["ptx"] / 2**20:.3f}', f'{t["t2"]["rows"][r]["etx"]:+,.2f} %',
           f'{BASE["nvl"][GPU[r]]["rx"] / 2**20:.3f}', f'{Ax["nvl"][GPU[r]]["rx"] / 2**20:,.3f}', f'{BASE["nvl"][GPU[r]]["rx"] * t["t2"]["rows"][r]["prx"] / 2**20:.3f}', f'{t["t2"]["rows"][r]["erx"]:+,.2f} %'] for r in range(NR)]
    # Test 3 table
    span_rows = [[G(r), f'{SB[r]["kineto_us"]:.0f}', f'{Sc[r]["kineto_us"]:.0f}', f'×{t["t3"]["kin"][r]:.2f}', f'{SB[r]["span_us"]:.0f}', f'{Sc[r]["span_us"]:.0f}', f'×{t["t3"]["span"][r]:.2f}'] for r in range(NR)]
    # Test 4 table
    ph_rows = []
    for p, n, d in PHASES:
        for r in range(NR):
            lo, hi = Sc[r]['range'][p]; e = t['t4']['exc'][(p, r)]
            ph_rows.append([n if r == 0 else '', G(r), f'{SB[r][p]:.1f}', f'{Sc[r][p]:.1f}', f'{lo:,.0f} to {hi:,.0f}', f'<b>{sg(e)}</b>' if abs(e) >= THR else sg(e)])
    ex4p, ex4r = max(t['t4']['exc'], key=lambda k: abs(t['t4']['exc'][k]))
    # Test 5 table
    t5_rows = []
    for i in range(Ax['nrep']):
        R = Ax['R']; k5 = t['t5']['reps'][i]
        t5_rows.append([str(i + 1)] + [f'{R[r]["reps"][i]["entry_lag_us"]:,.0f} / {R[r]["reps"][i]["call_lag_us"]:,.0f} / {R[r]["reps"][i]["launch_us"]:,.0f}' for r in range(NR)] +
                       [{'none': 'no GPU late', 'host': f'{G(k5["late"])}: CPU program late', 'gpu': f'{G(k5["late"])}: GPU late', 'mixed': f'{G(k5["late"])}: unclear'}[k5['kind']]])
    i5 = median_rep(Ax); r5 = max(range(NR), key=lambda r: Ax['R'][r]['reps'][i5]['entry_lag_us']); rp5 = Ax['R'][r5]['reps'][i5]
    # Test 6 / 7 tables
    t6_rows = [[G(r), f'{SB[r]["probe_us"]:.1f}', f'{Sc[r]["probe_us"]:.1f}', f'{Sc[r]["probe_max_us"]:,.0f}', 'busy' if r in t['t6']['busy'] else 'free'] for r in range(NR)]
    t7_rows = [[G(r), f'{SB[r]["c1"]:.2f} → {Sc[r]["c1"]:.2f}', f'{SB[r]["c2"]:.2f} → {Sc[r]["c2"]:.2f}', f'{SB[r]["c3"]:.2f} → {Sc[r]["c3"]:.2f}',
                ' / '.join(f'{Sc[r]["lat_med"][d]:.2f}' for d in range(NR)), f'{SB[r]["max_gap_max"]:.0f} → {Sc[r]["max_gap_max"]:,.0f}', f'{SB[r]["first_done_us"]:.0f} → {Sc[r]["first_done_us"]:.0f}',
                f'{t["t7"]["rank"][r]["rate_b"]:.1f} → {t["t7"]["rank"][r]["rate"]:.1f}'] for r in range(NR)]
    kind, why, rule = DEC[c]; v = VERD[c]; tr = TRUTH[c]
    mins = round((time.mktime(time.strptime(Ax['time'], '%Y-%m-%d %H:%M:%S')) - time.mktime(time.strptime(BASE['time'], '%Y-%m-%d %H:%M:%S'))) / 60)

    s1, l1 = ST[1]
    saw1 = s1 + '<p><b>How to read the settings table.</b> One row per setting: its name in the program, what it means, its value in the clean run and in this case. A bold value differs from the clean run.</p>' + report.table(['setting', 'meaning', 'clean run', 'this case'], par_rows) + \
        f'<p><b>How to read the token table.</b> One row per sending GPU. "{ex1[0]:,} / {ex1[1]:,} / {ex1[2]:,} / {ex1[3]:,}" in the row of GPU 4 means: in this case, {ex1[0]:,} of GPU 4\'s 4,096 tokens go to GPU 4 itself, {ex1[1]:,} to GPU 5, {ex1[2]:,} to GPU 6 and {ex1[3]:,} to GPU 7.</p>' + \
        report.table(['sending GPU', 'clean run: tokens to GPU 4 / 5 / 6 / 7', 'this case: tokens to GPU 4 / 5 / 6 / 7', 'same assignment?'], dc_rows)
    s2, l2 = ST[2]
    saw2 = s2 + f'<p><b>How to read the table.</b> GiB = 2³⁰ bytes (about 1.07 billion), over the whole recording. "Expected" is the clean run\'s value, scaled when the token assignment differs (step 4). "Difference" = measured ÷ expected − 1.</p>' + \
        report.table(['GPU', 'sent, clean run', 'sent, this case', 'sent, expected', 'difference', 'received, clean run', 'received, this case', 'received, expected', 'difference'], n2)
    s3, l3 = ST[3]
    saw3 = s3 + '<p><b>How to read the table.</b> Times in µs per GPU; "×" is this case divided by the clean run.</p>' + report.table(['GPU', 'profiler, clean run', 'profiler, this case', 'ratio', 'traced kernel, clean run', 'traced kernel, this case', 'ratio'], span_rows)
    s4, l4 = ST[4]
    saw4 = s4 + report.figure(fig_ex, 'Figure 2. The difference (this case minus the clean run) for each step and GPU, middle value of 5 runs. Inside the grey band (±25 µs) a step counts as unchanged. When some difference is above 50 µs, the vertical axis is stretched (logarithmic) beyond ±50 µs.') + \
        f'<p><b>How to read the table.</b> One row per step and GPU, in µs: the clean run\'s middle value, this case\'s middle value, the smallest and largest of this case\'s 5 runs, and the difference. Example: the row "{STEP_NAME[ex4p]}" of {G(ex4r)} says that this step took {Sc[ex4r][ex4p]:,.1f} µs here and {SB[ex4r][ex4p]:,.1f} µs in the clean run, a difference of {t["t4"]["exc"][(ex4p, ex4r)]:+,.0f} µs.</p>' + \
        report.table(['step', 'GPU', 'clean run', 'this case', 'this case, 5 runs', 'difference'], ph_rows) + \
        report.figure(fig_tl, f'Figure 3. One traced run of the clean run (run {ib + 1}) and of this case (run {ic + 1}; for each, the run whose longest kernel is the middle one of the 5). Each bar is one GPU, all on GPU 4\'s clock; zero is the first kernel start. Black tick: the CPU called the dispatch. Grey: launch. Yellow: step A, waiting at the start barrier. Blue: steps B and C, sending. Green: step E, waiting at the end barrier.')
    s5, l5 = ST[5]
    saw5 = s5 + f'<p><b>How to read the table.</b> One row per traced run. Each cell is "start delay / call delay / launch time" in µs for one GPU. For example, in run {i5 + 1}, {G(r5)} has "{rp5["entry_lag_us"]:,.0f} / {rp5["call_lag_us"]:,.0f} / {rp5["launch_us"]:,.0f}": its kernel started {rp5["entry_lag_us"]:,.0f} µs after the first kernel of the four, its CPU program called the dispatch {rp5["call_lag_us"]:,.0f} µs after the first program, and from its own call to its own kernel start took {rp5["launch_us"]:,.0f} µs.</p>' + \
        report.table(['run'] + [G(r) for r in range(NR)] + ['the latest GPU'], t5_rows) + \
        f'<p>In the clean run, for comparison: start delays up to {max(rp["entry_lag_us"] for r in range(NR) for rp in BASE["R"][r]["reps"]):.0f} µs, call delays up to {max(rp["call_lag_us"] for r in range(NR) for rp in BASE["R"][r]["reps"]):.0f} µs, launch times {min(rp["launch_us"] for r in range(NR) for rp in BASE["R"][r]["reps"]):.0f} to {max(rp["launch_us"] for r in range(NR) for rp in BASE["R"][r]["reps"]):.0f} µs.</p>'
    s6, l6 = ST[6]
    saw6 = s6 + '<p><b>How to read the table.</b> Probe time in µs per GPU: middle value of the 10 probes, and the largest of the 10.</p>' + report.table(['GPU', 'clean run', 'this case', 'this case, largest', 'free or busy'], t6_rows) + \
        report.figure(fig_pl, 'Figure 4. (a) Probe time per GPU, clean run and this case (logarithmic axis). (b) Copy time (Test 7) from each sending GPU to each destination GPU; solid lines this case, dotted lines the clean run.')
    s7, l7 = ST[7]
    saw7 = s7 + f'<p><b>How to read the table.</b> Each cell is "clean run → this case". (a), (b), (c) are middle values in µs per token. Copy times are middle values in µs to GPU 4 / 5 / 6 / 7. Pause and first copy are in µs. Rate is token copies to other GPUs per µs.</p>' + \
        report.table(['GPU', '(a) wait for previous copies', '(b) read token', '(c) start copies', 'copy time to GPU 4 / 5 / 6 / 7 (this case)', 'longest pause', 'first copy', 'sending rate'], t7_rows) + \
        report.figure(fig_pr, f'Figure 5. Progress of sending in the same runs as Figure 3. For each GPU: the share of its copies that had left, against the time since sending started. A flat stretch is a pause; a flatter slope is slower sending.')

    body = f'''
<div class="callout"><b>What this page is.</b> One recording of DeepEP's dispatch on four GPUs, made while something may have been done to disturb it ({c}). We compare it with a clean recording made the same way with nothing disturbed. Seven tests follow. Each test says why it is done, what exactly we did, what we saw, and what that tells us. Section 9 puts the tests together. Section 10 gives the conclusion of the AI agent that examined this case without knowing the answer, and then the answer. <b>This page was written after the answer was known.</b> The agent's own page, written before, is kept unchanged: <a href="diagnosis.html">original page</a>. The <a href="../../report.html">overview</a> explains the whole exercise.</div>
{terms_html()}
{report.figure(BG_SVG, 'Figure 1. One dispatch on one GPU, from the CPU program\'s call to the moment the CPU sees that the GPU has finished. The boxes are the steps of the kernel; the words below them are the timestamps the kernel writes. Not to scale.')}

<h2>1. What was recorded</h2>
{RECORDING_HTML}
<p>This case was recorded on {Ax["time"][:10]} at {Ax["time"][11:]}. The clean run was recorded {mins} minutes earlier, at {BASE["time"][11:]}, on the same four GPUs, by the same program with the same settings.</p>

{test_section(1, saw=saw1, tells=l1, num=2)}
{test_section(2, saw=saw2, tells=l2, num=3)}
{test_section(3, saw=saw3, tells=l3, num=4)}
{test_section(4, saw=saw4, tells=l4, num=5)}
{test_section(5, saw=saw5, tells=l5, num=6)}
{test_section(6, saw=saw6, tells=l6, num=7)}
{test_section(7, saw=saw7, tells=l7, num=8)}

<h2>9. Putting the tests together</h2>
<p>Here is how the observations above lead to a conclusion, step by step.</p>
{narrative(c)}
<p>The overview (section 11) also gives a fixed list of rules, applied in the same order to every case. For this case, <b>rule {rule}</b> applies, because {why}. Its answer is: <b>{H.escape(KIND_NAME.get(kind, kind))}</b>.</p>
<div class="warnbox"><b>Limits.</b> One recording of this case and one clean run, of 5 traced runs each. The rule list was written after the answers were known. The tests show what happened on the GPUs and links, not which program caused it.</div>

<h2>10. The agent's conclusion, and the answer</h2>
<div class="card"><b>What the agent concluded</b>, without knowing the answer (copied from <a href="diagnosis.html">its page</a>; the agent called GPUs 4–7 "rank 0–3"):
<ul style="margin:6px 0 0"><li>slower than the clean run: {H.escape(v["degraded"])}</li><li>where: {H.escape(v["phase"])}</li><li>cause: {H.escape(KIND_NAME[v["kind"]])}. {H.escape(v["detail"])}</li><li>how sure: {H.escape(v["confidence"])}</li></ul></div>
<div class="finding"><b>The answer</b>, kept sealed until all eight agents had finished: {H.escape(tr["desc"])}. The agent's conclusion is <b>{"correct" if v["kind"] == tr["kind"] else "wrong"}</b>.</div>

<h2>11. Data and code</h2>
<p>For readers who want to check the numbers: this case's data are in <code>cases/{c}/run.pt</code> (everything the test program saved) and <code>cases/{c}/nvlink.json</code> (the two counter readings); the clean run's in <code>baseline/</code>. All numbers on this page are computed by <code>blind/blind_metrics.py</code>, and the page is written by <code>blind/blind_analyze.py</code>.</p>
{SRC['stamps']}
<div class="warnbox"><b>Changes from the agent's original page.</b> The original page is kept unchanged. This page recomputes every number with one program and the same definitions for all eight cases, so some values differ slightly from the original page's. {ORIG_NOTES.get(c, '')}</div>
'''
    return report.page(f'Blind case {c[-2:]}', 'One recording of DeepEP dispatch that may have been disturbed, compared with a clean recording in seven tests; the conclusion of the agent that examined it blind, and the answer.',
                       f'blind case study · {c} · GPUs 4–7 · recorded {Ax["time"]} · page generated {time.strftime("%Y-%m-%d")}', body)


# =====================================================================================================
# overview report
# =====================================================================================================
def overview():
    score = sum(VERD[c]['kind'] == TRUTH[c]['kind'] for c in CASES)
    rule_score = sum(DEC[c][0] == TRUTH[c]['kind'] for c in CASES)
    how = ''.join(f'<tr><td><a href="cases/{c}/report.html">{c}</a></td><td>{H.escape(TRUTH[c]["desc"])}</td><td>{H.escape(KIND_NAME[VERD[c]["kind"]])}</td>'
                  f'<td>{"<span class=\'tag ok\'>correct</span>" if VERD[c]["kind"] == TRUTH[c]["kind"] else "<span class=\'tag bad\'>wrong</span>"}</td></tr>' for c in CASES)
    L = lambda f: ', '.join(c for c in CASES if f(c)) or 'none'
    # tables
    t1_rows = [[c, 'same' if not T[c]['t1']['diff'] else ', '.join(f'{k}: {v[0]} → {v[1]}' for k, v in T[c]['t1']['diff'].items()),
                'yes' if T[c]['t1']['routing_same'] else 'no', ' / '.join(f'{x:,}' for x in A[c]['R'][0]['dst_counts']), f'{A[c]["R"][0]["k_mean"]:.2f}'] for c in CASES]
    t2_rows = [[c] + [f'{T[c]["t2"]["rows"][r]["mtx"]:.3f} / {T[c]["t2"]["rows"][r]["ptx"]:.3f}' for r in range(NR)] + [f'{T[c]["t2"]["worst"]:+,.1f} %'] for c in CASES]
    t3_rows = [['clean run'] + [f'{SB[r]["kineto_us"]:.0f}' for r in range(NR)] + [f'{SB[r]["span_us"]:.0f}' for r in range(NR)]] + \
              [[c] + [f'{S[c][r]["kineto_us"]:.0f}' for r in range(NR)] + [f'{S[c][r]["span_us"]:,.0f}' for r in range(NR)] for c in CASES]
    t4_rows = []
    for c in CASES:
        e = T[c]['t4']['exc']; row = [c]
        for p, _, _ in PHASES:
            r = max(range(NR), key=lambda r: abs(e[(p, r)])); v = e[(p, r)]
            row.append(f'<b>{sg(v)}</b> (GPU {GPU[r]})' if abs(v) >= THR else f'{sg(v)}')
        t4_rows.append(row)
    ctrl_like = [c for c in CASES if DEC[c][0] == 'control']
    ctrl_max = max(abs(v) for c in ctrl_like for v in T[c]['t4']['exc'].values())
    real_min = min(abs(v) for c in CASES if DEC[c][0] != 'control' for v in T[c]['t4']['changed'].values())
    A3 = [c for c in CASES if sum(T[c]['t4']['exc'][('A_wait_us', r)] >= THR for r in range(NR)) == 3]
    t5_rows = []
    for c in CASES:
        v = T[c]['t5']; reps = v['reps']
        t5_rows.append([c, ' '.join(str(GPU[x['late']]) if x['kind'] != 'none' else '·' for x in reps),
                        f'{st.median(x["lag"] for x in reps):,.0f} ({min(x["lag"] for x in reps):,.0f} to {max(x["lag"] for x in reps):,.0f})',
                        f'{st.median(x["call"] for x in reps):,.0f} ({min(x["call"] for x in reps):,.0f} to {max(x["call"] for x in reps):,.0f})',
                        {'none': 'no GPU late', 'host': 'CPU program late', 'gpu': 'GPU late', 'inconsistent': 'changes from run to run'}[v['verdict']]])
    t6_rows = [['clean run'] + [f'{SB[r]["probe_us"]:.1f}' for r in range(NR)]] + [[c] + [f'{T[c]["t6"]["probe"][r]:,.1f}' for r in range(NR)] for c in CASES]
    t7_rows = [['clean run', ' / '.join(f'{SB[r]["max_gap_max"]:.0f}' for r in range(NR)), ' / '.join(f'{SB[r]["first_done_us"]:.0f}' for r in range(NR)), '1.00', ' / '.join(f'{BSENT[r] / SB[r]["data_us"]:.1f}' for r in range(NR))]] + \
              [[c, ' / '.join(f'{T[c]["t7"]["rank"][r]["gap"]:,.0f}' for r in range(NR)), ' / '.join(f'{T[c]["t7"]["rank"][r]["first"]:.0f}' for r in range(NR)),
                f'{min(min(T[c]["t7"]["rank"][r][k] for k in ("c1", "c2", "c3")) for r in range(NR)):.2f} to {max(max(T[c]["t7"]["rank"][r][k] for k in ("c1", "c2", "c3")) for r in range(NR)):.2f}',
                ' / '.join(f'{T[c]["t7"]["rank"][r]["rate"]:.1f}' for r in range(NR))] for c in CASES]
    P = [('no disturbance', 'same', 'as expected', 'unchanged', 'nothing changed', 'no GPU late', 'all free', 'as in the clean run'),
         ('fewer SMs', '<b>setting changed</b>', 'as expected', 'longer', 'C on all GPUs', 'no GPU late', 'all free', 'lower rate'),
         ('different token assignment', '<b>assignment changed</b>', 'as expected for the new assignment', 'depends', 'C or E, differs between GPUs', 'no GPU late', 'all free', 'some GPUs send at a lower rate'),
         ('another program sending over NVLink', 'same', '<b>far more than expected, on all GPUs</b>', 'longer', 'any step', 'no consistent late GPU', 'busy on every GPU it uses', 'pauses or slower sending'),
         ('another program computing on one GPU', 'same', 'as expected', 'longer', 'A on the other three', 'that GPU; CPU call on time', '<b>that GPU busy</b>', 'possibly slower on that GPU'),
         ('the CPU program of one GPU calls late', 'same', 'as expected', 'longer', 'A on the other three', '<b>that GPU; CPU call late by the same amount</b>', 'all free', 'as in the clean run'),
         ('one earlier piece of work on one GPU', 'same', 'as expected', 'longer', 'A on the other three', '<b>that GPU; CPU call on time</b>', 'all free (the work starts after the first probe and ends before the second)', 'as in the clean run')]
    dec_rows = [[c] + outcome_cells(c) + [f'rule {DEC[c][2]}: {H.escape(KIND_NAME.get(DEC[c][0], DEC[c][0]))}'] for c in CASES]
    res_rows = [[f'<a href="cases/{c}/report.html">{c}</a>', H.escape(TRUTH[c]['desc']), H.escape(KIND_NAME[VERD[c]['kind']]), H.escape(VERD[c]['confidence']),
                 '<span class="tag ok">correct</span>' if VERD[c]['kind'] == TRUTH[c]['kind'] else '<span class="tag bad">wrong</span>',
                 H.escape(KIND_NAME.get(DEC[c][0], DEC[c][0])), f'<a href="cases/{c}/diagnosis.html">original</a>'] for c in CASES]
    ct = sorted(A[c]['time'] for c in CASES)
    foreign = [c for c in CASES if T[c]['t2']['foreign']]
    one_busy = [c for c in CASES if len(T[c]['t6']['busy']) == 1]
    gpu_late_free = [c for c in CASES if T[c]['t5']['verdict'] == 'gpu' and not T[c]['t6']['busy']]

    body = f'''
<div class="callout"><b>What this report is.</b> We recorded DeepEP's dispatch eight times on four GPUs. Before most recordings a script did one thing to disturb it (or nothing), and hid which. Then, for each recording, a separate AI agent that did not know what had been done examined the data and said what went wrong. This report explains (1) exactly how the recordings were made and what the agents were given, (2) seven tests that tell the possible causes apart, with each test's result for all eight recordings, and (3) how the agents' conclusions compare with the truth. <b>Sections 3 to 11 were written after the truth was revealed</b>, to explain the evidence; the result of the blind exercise itself is the agents' conclusions, in section 12. Each recording also has its own page with the same tests in detail.
<table style="margin-top:10px"><thead><tr><th>recording</th><th>what was done (revealed at the end)</th><th>what the agent concluded</th><th>score</th></tr></thead><tbody>{how}</tbody></table>
The agents named the right cause in <b>{score} of {len(CASES)}</b> recordings.</div>

<h2>1. Background</h2>
{terms_html()}
{report.figure(BG_SVG, 'Figure 1. One dispatch on one GPU, from the CPU program\'s call to the moment the CPU sees that the GPU has finished. The boxes are the steps of the kernel; the words below them are the timestamps the kernel writes. Not to scale.')}
<p><b>Why this exercise.</b> Earlier experiments on this machine each studied one known cause, and checked that the timestamps show it. That does not show that the timestamps can <i>find</i> an unknown cause, because whoever read them knew what to look for. Here the reader does not know. If the reader still finds the right cause, the recorded data contain the information needed; if not, the mistake shows what is missing.</p>

<h2>2. How the recordings were made</h2>
{RECORDING_HTML}
{report.figure(REC_SVG, 'Figure 2. One recording from start to end (top), and when each kind of disturbance is active during it (middle). Bottom: the order of operations in one traced run.')}
<p><b>The clean run</b> was recorded on {BASE["time"][:10]} at {BASE["time"][11:]}. <b>The eight disturbed recordings</b> followed between {ct[0][11:]} and {ct[-1][11:]}, one after another, in a shuffled order. All used GPUs 4–7 of an 8-GPU H100 machine; GPUs 0–3 were running another user's job, which (Test 2 confirms) did not use the NVLinks of GPUs 4–7. Settings: 16 SMs, 4,096 tokens per GPU, 7,168 numbers per token, 8 experts per token out of 256.</p>
<h3>2.1 The disturbances</h3>
<table><thead><tr><th>name</th><th>what it does</th><th>when it is active</th><th>does the saved data name it?</th></tr></thead><tbody>
<tr><td>none</td><td>nothing; a control, so that the agent cannot assume something is wrong</td><td>—</td><td>—</td></tr>
<tr><td>nccl</td><td>a separate program with 4 processes on GPUs 4–7 sends 64 MB blocks between all pairs of GPUs (NCCL all-to-all), over and over</td><td>the whole recording</td><td>no</td></tr>
<tr><td>copy_gpu5</td><td>a separate program on GPU 5 copies 32 MB inside GPU memory, over and over</td><td>the whole recording</td><td>no</td></tr>
<tr><td>gemm_gpu6</td><td>a separate program on GPU 6 multiplies two 2048 × 2048 matrices, over and over</td><td>the whole recording</td><td>no</td></tr>
<tr><td>hostskew_r2</td><td>the test program on GPU 6 waits 300 µs on the CPU just before it calls the dispatch</td><td>the 5 traced runs only</td><td>no (the setting was removed)</td></tr>
<tr><td>gpuskew_r3</td><td>the test program on GPU 7 starts a tiny GPU program that runs for 400 µs, and calls the dispatch right after; the dispatch kernel has to wait for it</td><td>the 5 traced runs only</td><td>no (the setting was removed)</td></tr>
<tr><td>incast3</td><td>tokens are assigned to experts so that GPU 4 receives about 3 times as many tokens as each other GPU</td><td>every dispatch</td><td>the setting was removed, but the assignment itself is saved</td></tr>
<tr><td>fewsms</td><td>the dispatch uses 4 SMs per GPU instead of 16</td><td>every dispatch</td><td>yes, in the saved settings</td></tr>
</tbody></table>
<p>Before a recording was handed to an agent, every saved setting that names a disturbance was removed (for example the 300 µs delay). The truth was written to a separate sealed folder. A note on separate programs: when two programs use the same GPU, the GPU does not run their kernels at the same time; it switches between the programs every few milliseconds. This matters for Tests 5–7.</p>
<h3>2.2 What the agents were given</h3>
<ul><li>The saved data of their recording and of the clean run, the analysis tools, the written description of the diagnosis method, and the reports of the earlier experiments.</li>
<li>They were told not to open the sealed folder, the script that made the disturbances, the other recordings, or anything that shows the machine's running programs. This was an instruction only; each agent listed the files it opened, and none listed a forbidden one.</li>
<li>One agent per recording, all at the same time, each starting with no knowledge of this conversation. Each wrote a page with its tests and its conclusion (linked in section 12).</li></ul>
{SRC['setup']}

<h2>3. The seven tests</h2>
<p>Each test answers one question and is applied in the same way to all eight recordings. Each section says why the test is done, what exactly we did, what we saw in each recording, and what that tells us. Section 11 puts the tests together.</p>
<table><thead><tr><th>test</th><th>question</th></tr></thead><tbody>{"".join(f"<tr><td>{n}</td><td>{TEST_TITLE[n]}</td></tr>" for n in range(1, 8))}</tbody></table>

{test_section(1, num=4, saw=f"""<p>In the table, "tokens GPU 4 sends to GPU 4 / 5 / 6 / 7" is one example row (sending GPU 4); "GPUs per token" is the average number of GPUs a token must go to.</p>{report.table(['recording', 'settings', 'same assignment?', 'tokens GPU 4 sends to GPU 4 / 5 / 6 / 7', 'GPUs per token'], t1_rows)}{ul([f'{L(lambda c: T[c]["t1"]["diff"])}: one setting differs (SMs per GPU: 4 instead of 16).', f'{L(lambda c: not T[c]["t1"]["routing_same"] and not T[c]["t1"]["diff"])}: same settings, but a different token assignment; every token of every GPU now goes to GPU 4, and a token goes to {A["case01"]["R"][0]["k_mean"]:.2f} GPUs on average instead of {BASE["R"][0]["k_mean"]:.2f}.', 'All other recordings: same settings, same assignment.'])}""",
 tells=f"<p>Two recordings were given different work: {L(lambda c: T[c]['t1']['diff'] or not T[c]['t1']['routing_same'])}. For them a different time is expected, and the other tests must show whether that is all. The other six did exactly the same work as the clean run, so any difference must come from how the work was carried out.</p>")}

{test_section(2, num=5, saw=f"""<p>Each cell: bytes GPU sent in this recording ÷ bytes it sent in the clean run, then the expected value of that ratio. The last column: the largest difference between measured and expected, over all GPUs, sent and received.</p>{report.table(['recording'] + [G(r) for r in range(NR)] + ['largest difference'], t2_rows)}{report.figure(fig_t2(), 'Figure 3. Measured ÷ expected bytes sent, one point per GPU and recording (logarithmic axis). The dashed line means "exactly as expected".')}{ul([f'In seven recordings every GPU sent and received the expected bytes, to within {max(abs(T[c]["t2"]["worst"]) for c in CASES if not T[c]["t2"]["foreign"]):.1f} % (out of about 13.5 GiB per GPU and direction).', f'In {L(lambda c: T[c]["t2"]["foreign"])} every GPU sent and received about {min(T[c]["t2"]["rows"][r]["mtx"] for c in foreign for r in range(NR)):.0f} times the expected bytes, in both directions.'])}""",
 tells=f"<p>The dispatch cannot move more data than its token assignment requires. So in {', '.join(foreign)} another program moved a large amount of data over the NVLinks of all four GPUs. In the other seven, every byte is explained by the dispatch itself, which also shows that the other user's job on GPUs 0–3 did not use these links.</p>")}

{test_section(3, num=6, saw=f"""<p>Times in µs. The first four columns are the profiler times, the last four the traced kernel times, one per GPU.</p>{report.table(['recording'] + [f'profiler, {G(r)}' for r in range(NR)] + [f'traced, {G(r)}' for r in range(NR)], t3_rows)}{report.figure(fig_t3(), 'Figure 4. This recording divided by the clean run, for the slowest GPU. 1.00 means no change.')}{ul([f'Unchanged in both: {L(lambda c: abs(T[c]["t3"]["kin_max"] - 1) < 0.05 and abs(T[c]["t3"]["span_max"] - 1) < 0.05)}.', f'Faster in both: {L(lambda c: T[c]["t3"]["kin_max"] < 0.95)} (it moves less data, Test 2).', f'Slower in both: {L(lambda c: T[c]["t3"]["kin_max"] >= 1.05 and T[c]["t3"]["span_max"] >= 1.05)}.', f'Slower only in the traced runs: {L(lambda c: T[c]["t3"]["kin_max"] < 1.05 and T[c]["t3"]["span_max"] >= 1.05)}.'])}""",
 tells="<p>The kernel time alone sorts the recordings into groups but does not explain them. The last group is the most interesting: there the disturbance either happened only around the traced runs, or it shows up only in something the traced runs do differently (in the profiled runs the four processes are lined up on the GPU before each dispatch; in the traced runs they wait for each other on the CPU). Four of the seven disturbances would be missed by someone who looks only at the profiler time.</p>",
 cannot_extra=f'One difference is not explained: the copy program on GPU 5 ({"case03"}) left the profiler time unchanged, while the matrix program on GPU 6 ({"case06"}) made it ×{T["case06"]["t3"]["kin_max"]:.2f} on every GPU.')}

{test_section(4, num=7, saw=f"""<p>For each recording and step: the largest difference over the four GPUs, in µs. Bold means changed; the GPU is given in brackets.</p>{report.table(['recording'] + [n for _, n, _ in PHASES], t4_rows)}{ul([f'In the recording that turned out to be undisturbed, no step moved by more than {ctrl_max:.0f} µs. In the others, the smallest change that counts is {real_min:.0f} µs. So any limit between {ctrl_max:.0f} and {real_min:.0f} µs gives the same list of changed steps.', f'In {", ".join(A3)}, the start wait (A) grew on exactly three GPUs, and not on the fourth.', f'In {L(lambda c: T[c]["t1"]["diff"] or not T[c]["t1"]["routing_same"])}, the changes are in sending (C) and the end wait (E).', f'In {", ".join(foreign)}, large changes appear in different steps on different GPUs.', 'The launch is 10–25 µs shorter than in the clean run in almost every recording. This belongs to the clean run, not to the recordings: it was recorded about 20 minutes earlier.'])}""",
 tells=f"<p>Three GPUs waiting longer at the start barrier means the fourth GPU arrived late: the barrier lets a GPU through only when all four have arrived. So {', '.join(A3)} each have one late GPU; Test 5 asks why. In the two recordings with different work, the sending itself took a different time. In {', '.join(foreign)} the time was added in a different step in each run (its page shows each run).</p>")}

{test_section(5, num=8, saw=f"""<p>"Latest GPU per run" lists, for each of the 5 runs, the GPU that started last (· when no GPU started 25 µs or more after the others). The delays are for that GPU: middle value of the 5 runs, smallest and largest in brackets, in µs.</p>{report.table(['recording', 'latest GPU per run', 'start delay', 'call delay', 'result'], t5_rows)}{report.figure(fig_t5(), 'Figure 5. One point per traced run: across, how late the CPU program of the latest GPU called the dispatch; up, how late that GPU\'s kernel started. On the dashed diagonal the late call explains the late start. Far left and high: the call was on time but the kernel started late. Below the dotted line: no GPU was late. Values below 0.5 µs are drawn at 0.5.')}{ul([f'{L(lambda c: T[c]["t5"]["verdict"] == "host")}: the same GPU started last in all 5 runs, and its CPU program called late by about the same amount (points on the diagonal).', f'{L(lambda c: T[c]["t5"]["verdict"] == "gpu")}: the same GPU started last in all 5 runs, but its CPU program called on time (points far left).', f'{L(lambda c: T[c]["t5"]["verdict"] == "inconsistent")}: the latest GPU changes from run to run, or no GPU is late in some runs.', 'All others: no GPU started late.'])}""",
 tells=f"<p>Of the four recordings with one late GPU (Test 4), one had a late CPU program ({L(lambda c: T[c]['t5']['verdict'] == 'host')}), and three had a GPU that could not start the kernel when called ({L(lambda c: T[c]['t5']['verdict'] == 'gpu')}). The size of the late start (about 300 µs in {L(lambda c: T[c]['t5']['verdict'] in ('host', 'gpu') and st.median(x['lag'] for x in T[c]['t5']['reps']) < 500)}) matches how much longer the other three waited at the start barrier in Test 4. For the three 'GPU late' recordings, Test 5 cannot say what kept the GPU; Test 6 can.</p>")}

{test_section(6, num=9, saw=f"""<p>Probe time in µs per GPU (middle value of 10).</p>{report.table(['recording'] + [G(r) for r in range(NR)], t6_rows)}{report.figure(fig_t6(), 'Figure 6. Probe time per GPU and recording (logarithmic axis). The dashed line is the 20 µs limit for "busy".')}{ul([f'{", ".join(f"{c} ({G(T[c]["t6"]["busy"][0])})" for c in one_busy)}: exactly one GPU was busy, both before and after the dispatch, in every run.', f'{", ".join(foreign)}: all four GPUs were busy.', f'{", ".join(gpu_late_free)}: all GPUs were free, including the GPU that started late in Test 5.', 'All others: all GPUs free, about 5 µs.'])}""",
 tells=f"<p>A GPU that is busy before and after the dispatch is being used by other work the whole time. In {', '.join(one_busy)} that busy GPU is exactly the GPU that started late in Test 5. In {', '.join(gpu_late_free)} the late GPU was free at both probes, so whatever delayed its kernel began after the first probe and ended before the second: one piece of work just before the dispatch, not a GPU that is busy all the time. In {', '.join(foreign)} all four GPUs were in use, which fits the extra NVLink data of Test 2 coming from a program on all four GPUs.</p>")}

{test_section(7, num=10, saw=f"""<p>Four numbers per cell, for GPU 4 / 5 / 6 / 7. "Time per token" gives the smallest and largest ratio (this recording ÷ clean run) over the three parts (a), (b), (c) and the four GPUs.</p>{report.table(['recording', 'longest pause (µs)', 'first copy (µs)', 'time per token, ratio', 'sending rate (copies per µs)'], t7_rows)}{report.figure(fig_t7(), 'Figure 7. (a) Longest pause per GPU and recording; the dashed line is the clean run\'s largest. (b) Time per token, this recording ÷ clean run, for each part, largest of the four GPUs; 1.00 means no change.')}{ul([f'{", ".join(foreign)}: on one GPU sending stopped for {max(T[c]["t7"]["max_gap"] for c in foreign):,.0f} µs; outside that pause, the time per token was as in the clean run.', f'{", ".join(one_busy)}: on every GPU the first copy left 80–130 µs after the start of sending (clean run: under 10 µs); after that, the time per token was as in the clean run.', f'case01: GPUs 5–7 sent {rng((T["case01"]["t7"]["rank"][r]["rate"] for r in (1, 2, 3)), "{:.1f}")} copies per µs instead of {rng((T["case01"]["t7"]["rank"][r]["rate_b"] for r in (1, 2, 3)), "{:.1f}")}; their copy time went up by the same amount to every destination.', f'case02: each token was handled faster than in the clean run, but each GPU sent only {rng((T["case02"]["t7"]["rank"][r]["rate"] for r in range(NR)), "{:.1f}")} copies per µs instead of about {st.mean(T["case02"]["t7"]["rank"][r]["rate_b"] for r in range(NR)):.0f}.', 'All others: as in the clean run.'])}""",
 tells=f"<ol><li>When another program takes the GPU, the dispatch kernel is <i>stopped</i> for a while and then continues at normal speed: long pauses, normal time per token ({', '.join(foreign)}). It is not slowed down copy by copy.</li><li>When one GPU receives much more than the others (case01), the GPUs sending to it are held back as a whole: their copies to every destination take longer, not only those to the busy GPU. So copy times seen from the sender cannot show which receiver is the problem.</li><li>With 4 SMs instead of 16 (case02), each GPU sends at about half the rate, not a quarter. So with 16 SMs something other than the number of SMs also limits the rate (not tested further).</li><li>The late first copy on every GPU when one GPU is busy ({', '.join(one_busy)}) is not explained.</li></ol>")}

<h2>11. Putting the tests together</h2>
<h3>11.1 What each cause should look like</h3>
<p>One row per possible cause; each column says what that test should show if this were the cause. Bold marks the test that singles the cause out. The rows are the seven kinds of disturbance used here; a real system has more causes (see section 12).</p>
{report.table(['cause', 'Test 1: work', 'Test 2: NVLink bytes', 'Test 3: time', 'Test 4: step', 'Test 5: late GPU', 'Test 6: busy GPU', 'Test 7: sending'], [list(p) for p in P])}
<h3>11.2 Rules, applied in this order</h3>
<ol><li>If a saved setting differs from the clean run → <b>the setting is the cause</b> (Test 1).</li>
<li>Otherwise, if the token assignment differs → <b>different token assignment</b> (Test 1).</li>
<li>Otherwise, if the NVLinks carried more than 1 % above the expected bytes → <b>another program sending over NVLink</b> (Test 2).</li>
<li>Otherwise, if exactly one GPU was busy → <b>another program on that GPU</b> (Test 6).</li>
<li>Otherwise, if one GPU started last in at least 4 of 5 runs and its CPU program called late by the same amount → <b>late CPU program on that GPU</b> (Test 5).</li>
<li>Otherwise, if one GPU started last in at least 4 of 5 runs while its CPU program called on time → <b>one earlier piece of work on that GPU</b> (Tests 5 and 6).</li>
<li>Otherwise, if no step changed by {THR:.0f} µs or more → <b>no disturbance</b> (Test 4).</li>
<li>Otherwise → unexplained.</li></ol>
<p>The order puts the plainest evidence first: a changed setting or extra NVLink data is a fact about the recording, while a late start can have several causes. Rule 4 comes before rules 5 and 6 because a GPU that is busy all the time also starts its kernel late.</p>
{SRC['rules']}
<h3>11.3 Each recording, test by test</h3>
{report.table(['recording', 'Test 1', 'Test 2', 'Test 3', 'Test 4: changed steps', 'Test 5', 'Test 6', 'Test 7', 'rule'], dec_rows)}

<h2>12. The result of the blind exercise</h2>
<p>"The agent concluded" is what each agent wrote before the truth was revealed; it was copied into a list before the sealed folder was opened. "Rules of 11.2" is the rule list applied afterwards to the same data. A conclusion counts as correct when its kind of cause matches the truth.</p>
{report.table(['recording', 'what was done', 'the agent concluded', 'how sure the agent was', 'score', 'rules of 11.2', 'agent\'s page'], res_rows)}
<div class="finding"><b>Result.</b> The agents named the right kind of cause in {score} of {len(CASES)} recordings. Where the cause was on one GPU, they also named the right GPU, and they named the right step. The rules of 11.2 give the same answer in {rule_score} of {len(CASES)}. No two causes were mixed up.</div>
<div class="warnbox"><b>Limits of the whole exercise.</b>
<ul style="margin:6px 0 0">
<li><b>The agents knew where to look.</b> The method description they read came from earlier experiments that studied the same kinds of disturbance. They did not see the list of disturbances, but a cause of a completely different kind (a slow NVLink, a slowed-down GPU, a different library version) was never tried.</li>
<li><b>One recording per case and one clean run.</b> No case was repeated, and no disturbance was tried at two strengths. A smaller disturbance, close to the 25 µs limit of Test 4, might not be found.</li>
<li><b>Two cases are visible directly in the saved data</b> (the SM count and the token assignment). For these, the diagnosis is close to reading a value.</li>
<li><b>Scoring is by kind of cause only</b>, and it was done by the agent that ran the exercise and knew the truth. The agents' own pages are linked so that every score can be checked.</li>
<li><b>The agents were told, not prevented,</b> not to open the sealed folder. Each reported that it did not.</li>
<li><b>Some of the agents' pages quote results of earlier experiments that were later corrected</b> (see the box at the end).</li>
</ul></div>

<h2>13. What this means for DeepEP and for observing it</h2>
<ul>
<li>DeepEP's dispatch kernel starts with a barrier that all four GPUs must reach. So a late CPU program or a busy GPU on <i>one</i> GPU makes the kernel longer on the <i>other</i> three (Tests 4 and 5). A tool that only reports kernel times would blame the communication.</li>
<li>The profiler's kernel time (Test 3) missed four of the seven disturbances. CPU timestamps and kernel start timestamps of all four GPUs on one clock (Test 5) were needed for all four.</li>
<li>Two cheap measurements were decisive: the NVLink byte counters read before and after (Test 2), and the probe time that the program measures anyway to relate the CPU clock to the GPU clock (Test 6). Neither reads anything while the kernel runs.</li>
<li>Another program on the same GPUs stops the dispatch kernel for milliseconds at a time instead of slowing every copy (Test 7). Copy times alone would see nothing wrong.</li>
</ul>
{SRC['deepep']}

<div class="warnbox"><b>Changes from the earlier versions of this page.</b>
<ul style="margin:6px 0 0">
<li>2026-10-14: the first version was a single table of conclusions, with no description of how the recordings were made or how a conclusion was scored.</li>
<li>2026-10-19 (first rewrite): added the seven tests, but the steps named saved files and program variables instead of describing what was done, and the observations were not stated. This version describes every test as why / what we did / what we saw / what it tells us, in plain words, with the file names only in the source-code boxes.</li>
<li>Every number is computed by one program from the saved data, with the same definitions for all recordings; the agents' pages each used their own definitions, so their numbers differ slightly.</li>
<li>Some agents' pages explain observations with earlier results that were later corrected: "the kernel launch waits 1–2 ms beside other GPU work" (case03, case06; that number was the CPU's time to queue other work in the same program) and "count messages wait behind token data" (case01; the large values came from late receivers). This report uses no number from another experiment.</li>
<li>The rule list (11.2) and the 25 µs limit of Test 4 were made after the truth was known; they explain the evidence and are not a blind result.</li>
</ul></div>
'''
    return report.page('Blind diagnosis case studies', 'Eight recordings of DeepEP dispatch, most of them deliberately disturbed, each examined by an AI agent that did not know what was done: how the recordings were made, seven tests that tell the causes apart, and the result.',
                       f'blind case studies · h100x4 · GPUs 4–7 · recorded 2026-10-14 · page generated {time.strftime("%Y-%m-%d")}', body)


if __name__ == '__main__':
    FOOT = ('raw data in results/.', 'the saved data are in blind/cases/ and blind/baseline/.')
    open(os.path.join(HERE, 'report.html'), 'w').write(overview().replace(*FOOT)); print('wrote report.html')
    for c in CASES:
        open(os.path.join(HERE, 'cases', c, 'report.html'), 'w').write(case_page(c).replace(*FOOT)); print('wrote', c)
    for c in CASES: print(c, DEC[c], 'truth', TRUTH[c]['kind'], 'verdict', VERD[c]['kind'])
