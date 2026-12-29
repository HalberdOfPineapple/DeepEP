"""E2, clean incast sweep: the total number of token copies is constant, only the share going to GPU 4 (rank 0) changes.

Routing: run_dispatch.py --route fixedk. Every token goes to exactly k destination GPUs; rank 0 receives `ratio` times
as many tokens as each other GPU. k = 1: ratios 1, 1.5, 2, 3, 4 (4,096 copies per sender). k = 2: ratios 1, 1.5, 2, 3
(8,192 copies per sender; k = 2 cannot reach ratio 4 with 4 GPUs). Baseline build only, 16 SMs, 4,096 tokens, 5 traced
repeats each bracketed by clock calibration, 20 Kineto timings. Results go to results_fixedk/.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'results_fixedk'); os.makedirs(OUT, exist_ok=True)
CASES = [(1, r) for r in (1.0, 1.5, 2.0, 3.0, 4.0)] + [(2, r) for r in (1.0, 1.5, 2.0, 3.0)]
env = dict(os.environ, EP_DISABLE_GIN='1', CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '4,5,6,7'), PYTHONPATH=os.path.join(ROOT, 'common', 'pkg'))
sms = 16
subprocess.run([sys.executable, os.path.join(ROOT, 'common', 'apply_trace_patch.py')], check=True)   # baseline build
for k, ratio in CASES:
    out = os.path.join(OUT, f'k{k}_ratio{ratio}_sms{sms}.pt')
    if os.path.exists(out):
        print('skip', out); continue
    cmd = ['taskset', '-c', '52-103', sys.executable, os.path.join(ROOT, 'common', 'run_dispatch.py'), '--num-sms', str(sms), '--num-tokens', '4096',
           '--route', 'fixedk', '--route-k', str(k), '--ratio', str(ratio), '--repeats', '5', '--num-tests', '20', '--out', out]
    print('>> k', k, 'ratio', ratio, flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.strip().startswith('rank') or line.startswith('auto'):
            print('  ', line.strip(), flush=True)
    if r.returncode != 0:
        print('FAILED', r.stderr[-3000:], flush=True)
