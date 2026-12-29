"""Run the per-SM timer test on one GPU and save per-SM offsets. Usage: CUDA_VISIBLE_DEVICES=g python e10_smtimer.py results/smtimer_gpuG.pt"""
import os, sys, torch, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from torch.utils.cpp_extension import load
ext = load(name='e10_smtimer', sources=[os.path.join(HERE, 'e10_smtimer.cu')], build_directory=os.path.join(HERE, 'build_smtimer'),
           extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
os.makedirs(os.path.join(HERE, 'build_smtimer'), exist_ok=True)
nsm = torch.cuda.get_device_properties(0).multi_processor_count
rounds = 4 * nsm
rec = ext.smtimer(nsm, rounds).cpu().view(rounds, nsm, 2)
sm = rec[:, :, 0].numpy(); t = rec[:, :, 1].numpy()
# per round: releaser block = k % nsm; delay of every other block = t_block - t_releaser (its own clock vs releaser's clock)
delays = {}   # (observer sm, releaser sm) -> list of ns
for k in range(rounds):
    rel = k % nsm; tr = int(t[k, rel])
    for b in range(nsm):
        if b == rel: continue
        delays.setdefault((int(sm[k, b]), int(sm[k, rel])), []).append(int(t[k, b]) - tr)
# a per-SM clock offset model: delay(obs, rel) = L + off[obs] - off[rel]; estimate off by least squares (sum off = 0)
sms = sorted({s for p in delays for s in p}); idx = {s: i for i, s in enumerate(sms)}; n = len(sms)
A = []; y = []
for (o, r), v in delays.items():
    row = np.zeros(n + 1); row[idx[o]] += 1; row[idx[r]] -= 1; row[n] = 1; A.append(row); y.append(float(np.median(v)))
A.append(np.r_[np.ones(n), 0.0]); y.append(0.0)
sol, *_ = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)
off = {s: float(sol[idx[s]]) for s in sms}; L = float(sol[n])
resid = [float(np.median(v)) - (L + off[o] - off[r]) for (o, r), v in delays.items()]
allv = np.concatenate([np.array(v) for v in delays.values()])
print(f'GPU {os.environ.get("CUDA_VISIBLE_DEVICES")}: {nsm} SMs, {rounds} rounds; raw delay p1/p50/p99 = {np.percentile(allv,1):.0f}/{np.median(allv):.0f}/{np.percentile(allv,99):.0f} ns, min {allv.min()} ns')
print(f'fitted flag latency L = {L:.0f} ns; per-SM offsets: min {min(off.values()):.0f}, max {max(off.values()):.0f}, std {np.std(list(off.values())):.0f} ns; residual p50 {np.median(np.abs(resid)):.0f} p99 {np.percentile(np.abs(resid),99):.0f} ns')
torch.save(dict(rec=rec, off=off, L=L, delays={k: v for k, v in delays.items()}), sys.argv[1])
