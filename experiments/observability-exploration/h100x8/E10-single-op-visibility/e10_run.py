"""E10: time one token store of DeepEP dispatch from both ends.

Sender side: the existing trace patch stamps %globaltimer right after each warp issues its bulk copies (per lane = per
destination). Receiver side: before each dispatch the host writes -1 into one or two 4-byte words of a sample of receive
slots, and a watcher kernel on a side stream polls those words with relaxed system-scope loads and records the time the
word changed. The cross-GPU clock offset comes from the per-repeat ping-pong calibration (common/clocksync.py).

Uses the h100x4 common tooling (PYTHONPATH must contain h100x4/common/pkg; the h100x4/common dir is added below).

  EP_DISABLE_GIN=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONPATH=../../h100x4/common/pkg python e10_run.py --out results/base.pt
"""
import argparse, os, sys, time
import torch, torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'h100x4', 'common')
sys.path.insert(0, COMMON)
import trace_layout as TL

POISON = -1
_ext = None
def load_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        os.makedirs(os.path.join(HERE, 'build'), exist_ok=True)
        _ext = load(name='e10_watch', sources=[os.path.join(HERE, 'e10_watch.cu')], build_directory=os.path.join(HERE, 'build'),
                    extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20'], verbose=False)
    return _ext

def align(v, a): return (v + a - 1) // a * a

def token_layout(hidden, topk, elem=2):
    """Byte offsets inside one receive slot, as TokenLayout(num_hidden_bytes, 0, num_topk, with_metadata=True) lays it out."""
    hid = align(hidden * elem, 32); sf = 0
    meta = topk * (4 + 4) + (1 + topk) * 4
    data = align(hid + align(sf, 32) + align(meta, 32), 64)
    return dict(slot_bytes=data, first_word=0, src_idx_word=hid + sf + topk * 4 + topk * 4, mid_word=(hid // 2) // 4 * 4)

def sample_slots(count, first, every):
    return sorted(set(list(range(0, min(first, count))) + list(range(every, count, every))))

def worker(local_rank, num_local_ranks, args):
    import deep_ep
    from deep_ep.utils.envs import init_dist
    from deep_ep.utils.testing import bench_kineto
    from deep_ep.utils.gate import get_unbalanced_scores
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks, seed=args.seed)
    torch.manual_seed(args.seed * 1000 + rank)
    ext = load_ext()
    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=args.num_max_tokens, hidden=args.hidden,
                              allow_hybrid_mode=False, allow_multiple_reduction=True, explicitly_destroy=True,
                              num_gpu_timeout_secs=60, num_cpu_timeout_secs=60)
    NLE = args.num_experts // num_ranks; T = args.num_tokens
    x = torch.randn(T, args.hidden, dtype=torch.bfloat16, device='cuda')
    scores = get_unbalanced_scores(T, args.num_experts, num_ranks, args.topk, args.ratio, True)
    topk_weights, topk_idx = torch.topk(scores, args.topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(deep_ep.topk_idx_t); topk_weights = topk_weights.float()
    dst_rank = topk_idx // NLE
    uniq = torch.stack([(dst_rank == r).any(dim=1) for r in range(num_ranks)], dim=1)
    dst_counts = uniq.sum(dim=0).cpu()                       # tokens this rank sends to each rank
    counts = [None] * num_ranks; dist.all_gather_object(counts, dst_counts.tolist())   # counts[s][d]
    recv_count = [counts[s][rank] for s in range(num_ranks)]  # tokens I receive from each sender

    stats_off, trace_off = TL.alloc_trace(NLE, T, 'cuda'); trace_off[TL.HDR] = 0
    stats_on, trace_on = TL.alloc_trace(NLE, T, 'cuda')

    # ---- receive buffer address and the watched words ----
    lb = buffer.runtime.lb_storage
    base = lb.untyped_storage().data_ptr()                  # context->buffer: the scale-up receive buffer starts here (lb itself may be empty)
    lay = token_layout(args.hidden, args.topk)
    kinds = {'last': lay['src_idx_word'], 'first': lay['first_word'], 'mid': lay['mid_word']}
    use_kinds = args.words.split(',')
    meta = []   # (sender, slot, kind)
    addrs = []
    for s in range(num_ranks):
        for slot in sample_slots(recv_count[s], args.first, args.every):
            for k in use_kinds:
                meta.append((s, slot, k)); addrs.append(base + (s * args.num_max_tokens + slot) * lay['slot_bytes'] + kinds[k])
    addrs_t = torch.tensor(addrs, dtype=torch.int64, device='cuda'); n = len(addrs)
    t_start = torch.zeros(n, dtype=torch.int64, device='cuda'); t_vis = torch.zeros(n, dtype=torch.int64, device='cuda'); seen = torch.zeros(n, dtype=torch.int32, device='cuda')
    side = torch.cuda.Stream(); ev = torch.cuda.Event()

    def run(stats):
        stats[:NLE].zero_()
        return buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights, cumulative_local_expert_recv_stats=stats,
            num_experts=args.num_experts, num_max_tokens_per_rank=args.num_max_tokens, expert_alignment=128,
            num_sms=args.num_sms, async_with_compute_stream=False, do_cpu_sync=True, do_expand=True,
            do_zero_padding=False, defer_epilogue=False)[3]

    def arm():
        """Poison on the main stream, then start the watcher on the side stream after the poison has landed."""
        if n == 0: return
        ext.poison(addrs_t, POISON); ev.record()
        with torch.cuda.stream(side):
            side.wait_event(ev); ext.watch(addrs_t, POISON, int(args.timeout_s * 1e9), t_start, t_vis, seen)

    def run_watched(stats):
        arm(); return run(stats)

    def stage(msg):
        if os.environ.get('E10_DEBUG'):
            torch.cuda.synchronize(); dist.barrier(); print(f'[rank {rank}] stage: {msg}', flush=True)
    stage(f'setup done, base=0x{base:x}, slot_bytes={lay["slot_bytes"]}, n_watch={n}, recv_count={recv_count}')
    for _ in range(3): run(stats_off)
    torch.cuda.synchronize(); dist.barrier()
    stage('warm-up done')

    # ---- sanity check of the address arithmetic: after a dispatch, the watched "last" words must hold sender*max_tokens + token ----
    if 'last' in use_kinds and n > 0:
        vals = torch.empty(n, dtype=torch.int32, device='cuda')
        # read the words through a tiny copy: build a view over the whole buffer
        whole = torch.empty(0, dtype=torch.uint8, device='cuda').set_(lb.untyped_storage(), 0, (lb.storage_offset() + lb.numel(),))
        bad = 0
        for (s, slot, k), a in zip(meta, addrs):
            if k != 'last': continue
            v = int(whole[a - base: a - base + 4].view(torch.int32).item())
            if v // args.num_max_tokens != s or not (0 <= v % args.num_max_tokens < T): bad += 1
        assert bad == 0, f'rank {rank}: {bad} watched slots do not hold a source-token index: address arithmetic wrong'
    torch.cuda.synchronize(); dist.barrier()
    stage('sanity check passed')
    if n: ext.poison(addrs_t, POISON)
    stage('poison alone ok')
    arm(); run(stats_off); torch.cuda.synchronize(); stage(f'armed dispatch ok, seen {int((t_vis > 0).sum())}/{n}')

    # ---- kernel time: no trace / trace / trace + watcher ----
    if not args.no_kineto:
        kt = {}
        dummy = torch.full((n,), POISON, dtype=torch.int32, device='cuda'); dummy_addrs = torch.arange(n, device='cuda', dtype=torch.int64) * 4 + dummy.data_ptr()
        def run_poison_only(stats):
            if n: ext.poison(addrs_t, POISON)
            return run(stats)
        def run_spin_only(stats):
            # a watcher that polls words nobody writes (its own dummy array), so it spins for the whole dispatch and ends by timeout
            if n:
                with torch.cuda.stream(side): ext.watch(dummy_addrs, POISON, int(3e6), t_start, t_vis, seen)
            return run(stats)
        variants = (('off', lambda: run(stats_off)), ('trace', lambda: run(stats_on)), ('watch', lambda: run_watched(stats_on)),
                    ('poison_only', lambda: run_poison_only(stats_on)), ('spin_only', lambda: run_spin_only(stats_on)), ('off_again', lambda: run(stats_off)))
        for name, fn in variants:
            t = bench_kineto(fn, 'dispatch_impl<', num_tests=args.num_tests, suppress_kineto_output=True, flush_l2=True, barrier_comm_profiling=True)
            kt[name] = float(t[0] if isinstance(t, (tuple, list)) else t)
        torch.cuda.synchronize()
    else:
        kt = dict(off=float('nan'), trace=float('nan'), watch=float('nan'), poison_only=float('nan'), spin_only=float('nan'), off_again=float('nan'))
    dist.barrier()

    # ---- watcher loop calibration on this GPU: how late does the loop see a local store? ----
    calib = ext.calib(400).cpu().view(-1, 2)[1:].clone()
    stage('calib done')

    from clocksync import ClockSync
    cs = ClockSync(group, rank, num_ranks)
    traces, clocks, watches = [], [], []
    for rep in range(args.repeats):
        c0 = cs.measure()
        TL.reset_trace(trace_on, T); t_vis.zero_(); t_start.zero_(); seen.zero_(); torch.cuda.synchronize()
        arm()
        dist.barrier()
        stats_on[:NLE].zero_()
        run(stats_on)
        torch.cuda.synchronize()
        traces.append(trace_on.detach().cpu().clone())
        watches.append(dict(t_start=t_start.cpu().clone(), t_vis=t_vis.cpu().clone(), seen=seen.cpu().clone()))
        c1 = cs.measure()
        clocks.append(dict(before=c0, after=c1))
        if rank == 0: print(f'repeat {rep}: {int((t_vis > 0).sum())}/{n} words seen', flush=True)
    dist.barrier()

    payload = dict(rank=rank, num_ranks=num_ranks, kineto_s=kt, dst_counts=dst_counts, recv_count=recv_count, topk_idx=topk_idx.cpu(),
                   traces=traces, clocks=clocks, watches=watches, meta=meta, layout=lay, calib=calib, base=base)
    gathered = [None] * num_ranks
    dist.all_gather_object(gathered, payload)
    if rank == 0:
        out = dict(args=vars(args), ranks=gathered, time=time.strftime('%Y-%m-%d %H:%M:%S'))
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        torch.save(out, args.out)
        for g in gathered:
            k = g['kineto_s']
            print(f"rank {g['rank']}: kernel " + ', '.join(f'{kk} {vv*1e6:.1f} us' for kk, vv in k.items()) + f"; recv {g['recv_count']}; watched {len(g['meta'])}", flush=True)
        print('saved', args.out, flush=True)
    buffer.destroy(); dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-processes', type=int, default=8)
    ap.add_argument('--num-sms', type=int, default=16)
    ap.add_argument('--num-tokens', type=int, default=4096)
    ap.add_argument('--num-max-tokens', type=int, default=4096)
    ap.add_argument('--hidden', type=int, default=7168)
    ap.add_argument('--topk', type=int, default=8)
    ap.add_argument('--num-experts', type=int, default=256)
    ap.add_argument('--ratio', type=float, default=1.0)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--num-tests', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--words', type=str, default='last,first', help='which 4-byte word of each watched slot: last (source-token index at the end), first (first hidden bytes), mid')
    ap.add_argument('--first', type=int, default=32, help='watch slots 0..first-1 of every sender region')
    ap.add_argument('--every', type=int, default=64, help='plus every k-th slot after that')
    ap.add_argument('--timeout-s', type=float, default=20.0)
    ap.add_argument('--no-kineto', type=int, default=0)
    ap.add_argument('--out', type=str, required=True)
    args = ap.parse_args()
    mp.spawn(worker, args=(args.num_processes, args), nprocs=args.num_processes)


if __name__ == '__main__':
    main()
