"""Per-token summary of llama.cpp's Vulkan per-operation timer (GGML_VK_PERF_LOGGER=1). Standard library only.

    py -3.13 -I tools/vk_perf_summary.py LOG --tokens N [--wall-ms MS] [--peak 456] [--out FILE]

The timer writes a timestamp and a barrier after every GPU operation, so each time is that operation run on its own,
without overlap. This sums every 'Vulkan Timings' block in LOG by operation and divides by N decoded tokens. For
matrix products it computes the weight bytes read from the logged shape and type (each used expert's weights once per
token) and the bandwidth reached, against the card's peak (--peak, GB/s; the Arc B580's 456 by default).
"""
import argparse
import re
from collections import defaultdict

# bytes per weight of each ggml type: block bytes / weights per block
BPW = {'f32': 4, 'f16': 2, 'bf16': 2, 'q4_0': 18 / 32, 'q4_1': 20 / 32, 'q5_0': 22 / 32, 'q5_1': 24 / 32,
       'q8_0': 34 / 32, 'q2_K': 84 / 256, 'q3_K': 110 / 256, 'q4_K': 144 / 256, 'q5_K': 176 / 256, 'q6_K': 210 / 256,
       'iq2_xxs': 66 / 256, 'iq2_xs': 74 / 256, 'iq2_s': 82 / 256, 'iq3_xxs': 98 / 256, 'iq3_s': 110 / 256,
       'iq1_s': 50 / 256, 'iq1_m': 56 / 256, 'iq4_nl': 18 / 32, 'iq4_xs': 136 / 256, 'mxfp4': 17 / 32,
       'tq1_0': 54 / 256, 'tq2_0': 66 / 256}
LINE = re.compile(r'^(?P<name>.+?): (?P<count>\d+) x (?P<avg>\S+) us = (?P<total>\S+) us(?: \((?P<gflops>\S+) GFLOPS/s\))?\s*$')
MATMUL = re.compile(r'^(?P<pre>.*?)(?P<op>MUL_MAT(?:_ID)?(?:_VEC)?) (?P<type>\S+) m=(?P<m>\d+) n=(?P<n>\d+) k=(?P<k>\d+)'
                    r'(?: n_expert=(?P<ne>\d+))?(?: batch=(?P<b>\d+))?')


def family(name):
    mm = MATMUL.match(name)
    if mm:
        return f"{mm.group('pre')}{mm.group('op')} {mm.group('type')}".strip()
    base = re.sub(r'\(.*$', '', name).strip()
    return re.sub(r'\s+\S*=.*$', '', base).strip() or name


def weight_bytes(name):
    mm = MATMUL.match(name)
    if not mm or mm.group('type') not in BPW:
        return None
    m, n, k = int(mm.group('m')), int(mm.group('n')), int(mm.group('k'))
    batch = int(mm.group('b') or 1)
    rows = m * k * batch
    if 'MUL_MAT_ID' in mm.group('op'):
        rows *= n  # decode: n is the number of experts used per token, each read once
    return rows * BPW[mm.group('type')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--tokens', type=int, required=True)
    ap.add_argument('--wall-ms', type=float, default=0.0, help='real time per token from a run without the timer')
    ap.add_argument('--peak', type=float, default=456.0)
    ap.add_argument('--top', type=int, default=30)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    count, total = defaultdict(int), defaultdict(float)
    blocks = 0
    with open(a.log, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('Vulkan Timings:'):
                blocks += 1
                continue
            mt = LINE.match(line.rstrip('\n'))
            if not mt or mt.group('name').startswith('Total time'):
                continue
            count[mt.group('name')] += int(mt.group('count'))
            total[mt.group('name')] += float(mt.group('total'))
    if not total:
        raise SystemExit(f'no Vulkan timings in {a.log}')
    t = a.tokens
    gpu_us = sum(total.values()) / t
    ops = sum(count.values()) / t
    out = []
    p = out.append
    p(f'{blocks} timing blocks, {t} tokens: {ops:.0f} GPU operations and {gpu_us / 1000:.2f} ms of GPU time per token '
      f'(each operation timed on its own)')
    if a.wall_ms:
        p(f'real time per token without the timer: {a.wall_ms:.2f} ms; the timed operations add up to '
          f'{100 * gpu_us / 1000 / a.wall_ms:.0f}% of it')

    fam_t, fam_c = defaultdict(float), defaultdict(int)
    for name in total:
        fam_t[family(name)] += total[name]
        fam_c[family(name)] += count[name]
    p('')
    p(f'{"operation (weight type)":<44}{"us/token":>10}{"share":>8}{"calls/token":>13}{"us/call":>9}')
    for fam in sorted(fam_t, key=fam_t.get, reverse=True)[:a.top]:
        p(f'{fam[:43]:<44}{fam_t[fam] / t:10.1f}{100 * fam_t[fam] / t / gpu_us:7.1f}%{fam_c[fam] / t:13.1f}'
          f'{fam_t[fam] / fam_c[fam]:9.2f}')

    mm_rows = []
    for name in total:
        wb = weight_bytes(name)
        if wb is None:
            continue
        calls = count[name] / t
        us = total[name] / t
        mm_rows.append((name, us, calls, wb * calls, wb * count[name] / (total[name] * 1e3)))  # bytes/ns = GB/s
    if mm_rows:
        mm_us = sum(r[1] for r in mm_rows)
        mm_bytes = sum(r[3] for r in mm_rows)
        p('')
        p(f'matrix products: {mm_bytes / 1e6:.0f} MB of weights and {mm_us / 1000:.2f} ms per token, '
          f'{mm_bytes / mm_us / 1e3:.0f} GB/s overall ({100 * mm_bytes / mm_us / 1e3 / a.peak:.0f}% of {a.peak:.0f} GB/s); '
          f'everything else {(gpu_us - mm_us) / 1000:.2f} ms')
        p(f'{"matrix product":<72}{"us/token":>10}{"calls":>7}{"us/call":>9}{"MB/token":>10}{"GB/s":>7}{"of peak":>9}')
        for name, us, calls, b, gbs in sorted(mm_rows, key=lambda r: r[1], reverse=True)[:a.top]:
            p(f'{name[:71]:<72}{us:10.1f}{calls:7.1f}{us / calls:9.2f}{b / 1e6:10.2f}{gbs:7.0f}{100 * gbs / a.peak:8.0f}%')
    text = '\n'.join(out)
    print(text)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')


if __name__ == '__main__':
    main()
