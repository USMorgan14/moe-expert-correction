"""Bandwidth of llama.cpp's one-token matrix kernels per weight type, from `test-backend-ops perf` output.

    test-backend-ops perf -b Vulkan0 -o MUL_MAT_ID -p "n=1," > mmid.txt
    py -3.13 -I tools/vk_kernel_bw.py mmid.txt [--peak 456]

In one-token cases (n=1) the weights are nearly all a kernel reads: m x k of them for MUL_MAT, and m x k for each of
the n_used experts for MUL_MAT_ID. Prints the bandwidth each case reaches, grouped by shape, fastest type first.
"""
import argparse
import re
from collections import defaultdict

BPW = {'f32': 4, 'f16': 2, 'bf16': 2, 'q4_0': 18 / 32, 'q4_1': 20 / 32, 'q5_0': 22 / 32, 'q5_1': 24 / 32,
       'q8_0': 34 / 32, 'q2_K': 84 / 256, 'q3_K': 110 / 256, 'q4_K': 144 / 256, 'q5_K': 176 / 256, 'q6_K': 210 / 256,
       'iq2_xxs': 66 / 256, 'iq2_xs': 74 / 256, 'iq2_s': 82 / 256, 'iq3_xxs': 98 / 256, 'iq3_s': 110 / 256,
       'iq1_s': 50 / 256, 'iq1_m': 56 / 256, 'iq4_nl': 18 / 32, 'iq4_xs': 136 / 256, 'mxfp4': 17 / 32,
       'tq1_0': 54 / 256, 'tq2_0': 66 / 256}
ANSI = re.compile(r'\x1b\[[0-9;]*m')
LINE = re.compile(r'^\s*(?P<op>MUL_MAT(?:_ID)?)\((?P<params>.*)\):\s+(?P<runs>\d+) runs -\s+(?P<us>[\d.]+) us/run')
PARAM = re.compile(r'(\w+)=(\[[^\]]*\]|[^,]*)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--peak', type=float, default=456.0)
    a = ap.parse_args()
    groups = defaultdict(list)
    for path in a.files:
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                mt = LINE.match(ANSI.sub('', line))
                if not mt:
                    continue
                p = dict(PARAM.findall(mt.group('params')))
                t = p.get('type_a')
                if t not in BPW or p.get('n') != '1':
                    continue
                m, k = int(p['m']), int(p['k'])
                weights = m * k * (int(p['n_used']) if mt.group('op') == 'MUL_MAT_ID' else 1)
                us = float(mt.group('us'))
                gbs = weights * BPW[t] / (us * 1e3)
                shape = (f"{mt.group('op')} m={m} k={k}" +
                         (f" experts={p['n_mats']} used={p['n_used']}" if mt.group('op') == 'MUL_MAT_ID' else ''))
                groups[shape].append((t, us, weights * BPW[t] / 1e6, gbs))
    for shape, rows in groups.items():
        print(f'\n{shape}')
        print(f'  {"type":<9}{"bits/weight":>12}{"us":>9}{"MB read":>9}{"GB/s":>7}{"of peak":>9}')
        for t, us, mb, gbs in sorted(rows, key=lambda r: r[3], reverse=True):
            print(f'  {t:<9}{8 * BPW[t]:12.2f}{us:9.2f}{mb:9.2f}{gbs:7.0f}{100 * gbs / a.peak:8.0f}%')


if __name__ == '__main__':
    main()
