"""Calibration text for llama-imatrix from files already on this PC: English documentation, Python and C++.

    py -3.13 -I tools/make_calib.py OUT.txt [--chars 240000] [--llama E:/llama.cpp-killtests]

Takes llama.cpp's Markdown documentation, Python's standard library and llama.cpp's C++ sources, cuts each file into
pieces of about 2,000 characters and interleaves the three kinds (half documentation, a quarter each of code), so
every 512-token chunk llama-imatrix reads sees a mix. Deterministic: files are taken in sorted order. No benchmark
data is used, so MMLU-Pro stays out of the calibration.
"""
import argparse
import glob
import os
import sysconfig

PIECE = 2000


def pieces(paths, limit):
    out, total = [], 0
    for path in paths:
        try:
            with open(path, encoding='utf-8') as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        text = '\n'.join(line.rstrip() for line in text.splitlines())
        for i in range(0, len(text), PIECE):
            chunk = text[i:i + PIECE].strip()
            if len(chunk) < 200:
                continue
            out.append(chunk)
            total += len(chunk)
            if total >= limit:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--chars', type=int, default=240000)
    ap.add_argument('--llama', default='E:/llama.cpp-killtests')
    a = ap.parse_args()
    docs = sorted(glob.glob(os.path.join(a.llama, 'docs', '**', '*.md'), recursive=True))
    docs.insert(0, os.path.join(a.llama, 'README.md'))
    stdlib = sysconfig.get_paths()['stdlib']
    py = sorted(p for p in glob.glob(os.path.join(stdlib, '*.py')) if not os.path.basename(p).startswith(('test', '_')))
    cpp = sorted(glob.glob(os.path.join(a.llama, 'src', '*.cpp')))
    kinds = [pieces(docs, a.chars // 2), pieces(py, a.chars // 4), pieces(cpp, a.chars // 4)]
    order = []
    while any(kinds):
        for k, n in zip(kinds, (2, 1, 1)):  # documentation twice as often as each kind of code
            for _ in range(n):
                if k:
                    order.append(k.pop(0))
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n\n'.join(order) + '\n')
    print(f'{len(order)} pieces, {sum(map(len, order)):,} characters -> {a.out}')


if __name__ == '__main__':
    main()
