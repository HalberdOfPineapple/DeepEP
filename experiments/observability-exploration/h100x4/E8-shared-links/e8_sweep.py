"""E8: a second communication kernel beside the traced dispatch, and the cost of reading NVLink counters.

Four cases (what runs on a side stream during each traced dispatch): nothing; a DeepEP combine on a second
EPBuffer; 6 NCCL all-to-all calls; 16 NCCL all-to-all calls. Each case is run twice:
  - "counter runs" (--nvml 1): rank 0 reads the per-link NVLink byte counters of all four GPUs before the
    barrier that precedes each traced dispatch and again after the final synchronize;
  - "timing runs" (--nvml 0, file names *_nonvml): the same run without the counter reads.
The counter runs were made first (2026-10-13 17:17-17:18; 'alone' repeated at 17:26, first copy kept in
results/old/alone_first.pt). The timing runs were launched by hand at 17:26-17:28 with identical arguments
apart from --nvml 0, after the counter read was found to perturb the dispatch. They are listed here so that
the whole set can be reproduced; run_cases skips cases whose result file already exists.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
from sweep import run_cases
base = ['--num-sms', 16, '--num-tokens', 4096, '--repeats', 5, '--no-kineto', 1]
cases = [
    # counter runs: NVML per-link counters read before and after every traced repeat
    ('alone', (), base + ['--nvml', 1, '--overlap', 'none']),
    ('combine', (), base + ['--nvml', 1, '--overlap', 'combine']),
    ('nccl6', (), base + ['--nvml', 1, '--overlap', 'nccl', '--bg-iters', 6]),
    ('nccl16', (), base + ['--nvml', 1, '--overlap', 'nccl', '--bg-iters', 16]),
    # timing runs: identical, without the counter read
    ('alone_nonvml', (), base + ['--nvml', 0, '--overlap', 'none']),
    ('combine_nonvml', (), base + ['--nvml', 0, '--overlap', 'combine']),
    ('nccl6_nonvml', (), base + ['--nvml', 0, '--overlap', 'nccl', '--bg-iters', 6]),
    ('nccl16_nonvml', (), base + ['--nvml', 0, '--overlap', 'nccl', '--bg-iters', 16]),
]
run_cases(HERE, cases)
