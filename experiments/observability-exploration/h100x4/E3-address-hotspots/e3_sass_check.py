"""E3 helper (CPU only): check, in the compiled dispatch kernels, what the "atomic end" timestamp waits for.

DeepEP compiles the dispatch kernel just in time and keeps each build in /root/.dj/cache/dispatch.<hash>/kernel.cubin.
For every cached build that contains the slot-counter atomic (an ATOMG at offset 0x12040 = the byte offset of
EPSignals::scaleup_atomic_sender_count, see e3_analyze.py), this script disassembles the kernel with cuobjdump and
reads the scheduling bits of each instruction:

  * the ATOMG sets a "scoreboard" (write barrier) that is cleared when the atomic's old value arrives in its register;
  * an instruction that needs that value carries a wait mask with that scoreboard's bit set;
  * the script finds the first %globaltimer read after the ATOMG (the probe's "atomic end" stamp) and checks
    whether its wait mask contains the atomic's scoreboard, and which later instruction is the first to wait on it.

Control bits of a Hopper SASS instruction (high 64-bit word h): stall = (h>>41)&15, write barrier = (h>>46)&7
(7 = none), read barrier = (h>>49)&7, wait mask = (h>>52)&63.
Writes results/sass_check.json, which e3_analyze.py reads. Run: python e3_sass_check.py
"""
import glob, json, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = '/root/.dj/cache'
CUOBJDUMP = '/usr/local/cuda/bin/cuobjdump'
SLOT_COUNTER_OFFSET = '0x12040'


def parse_sass(cubin):
    lines = subprocess.run([CUOBJDUMP, '-sass', cubin], capture_output=True, text=True, check=True).stdout.splitlines()
    out = []
    for i, line in enumerate(lines):
        m = re.match(r'\s*/\*([0-9a-f]{4,5})\*/\s+(.*?)\s*;\s*/\* (0x[0-9a-f]+) \*/', line)
        if not m: continue
        h = int(re.search(r'/\* (0x[0-9a-f]+) \*/', lines[i + 1]).group(1), 16)
        out.append(dict(addr=int(m.group(1), 16), text=m.group(2).strip(), stall=(h >> 41) & 15, wbar=(h >> 46) & 7, wait=(h >> 52) & 63))
    return out


def check(cubin):
    ins = parse_sass(cubin)
    for k, x in enumerate(ins):
        if 'ATOMG' in x['text'] and SLOT_COUNTER_OFFSET + ']' in x['text'] and 'PT, RZ' not in x['text']:
            sb = x['wbar']
            padded = any('SHL' in ins[j]['text'] and '0x20' in ins[j]['text'] for j in range(max(0, k - 4), k))
            start = max(j for j in range(k) if 'GLOBALTIMER' in ins[j]['text'])            # "atomic start" stamp
            end = next(j for j in range(k + 1, len(ins)) if 'GLOBALTIMER' in ins[j]['text'])  # "atomic end" stamp
            first_wait = next(j for j in range(k + 1, len(ins)) if (ins[j]['wait'] >> sb) & 1)
            excerpt = [dict(addr=f"{ins[j]['addr']:04x}", text=ins[j]['text'], stall=ins[j]['stall'], wbar=ins[j]['wbar'], wait=f"{ins[j]['wait']:06b}",
                            waits_on_atomic=bool((ins[j]['wait'] >> sb) & 1)) for j in range(start, first_wait + 1)]
            return dict(padded=padded, atomic_addr=f"{x['addr']:04x}", atomic_text=x['text'], scoreboard=sb,
                        end_stamp_addr=f"{ins[end]['addr']:04x}", end_stamp_waits_for_atomic=bool((ins[end]['wait'] >> sb) & 1),
                        first_wait_addr=f"{ins[first_wait]['addr']:04x}", first_wait_text=ins[first_wait]['text'],
                        end_stamp_before_first_wait=end < first_wait, instructions_between=end - k - 1, excerpt=excerpt)
    return None


def main():
    res = []
    for d in sorted(glob.glob(os.path.join(CACHE, 'dispatch.*'))):
        cubin, cu = os.path.join(d, 'kernel.cubin'), os.path.join(d, 'kernel.cu')
        if not (os.path.exists(cubin) and os.path.exists(cu)): continue
        tpl = re.search(r'dispatch_impl<([^>]*)>', open(cu).read())
        r = check(cubin)
        if r is None: continue
        r.update(build=os.path.basename(d), template=tpl.group(1) if tpl else '', num_sms=int(tpl.group(1).split(',')[3]) if tpl else -1,
                 compiled=os.path.getmtime(cubin))
        res.append(r)
    json.dump(dict(cache=CACHE, builds=res), open(os.path.join(HERE, 'results', 'sass_check.json'), 'w'), indent=1)
    for r in res:
        print(r['build'][:22], f"{r['num_sms']:2d} SMs", 'padded' if r['padded'] else 'base  ', 'end stamp waits for atomic:', r['end_stamp_waits_for_atomic'],
              '| first wait:', r['first_wait_addr'], r['first_wait_text'][:40])


if __name__ == '__main__':
    main()
