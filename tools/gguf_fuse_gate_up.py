"""Merge pairs of same-input weights into one tensor each, so llama.cpp runs one matrix product instead of two.

    py -3.13 -I tools/gguf_fuse_gate_up.py IN.gguf OUT.gguf [--gguf-py E:/llama.cpp-killtests/gguf-py]

Merged per layer, where both halves exist (first half first):
  ffn_gate_exps  + ffn_up_exps   -> ffn_gate_up_exps    (llama.cpp's MoE code already supports it)
  ffn_gate_shexp + ffn_up_shexp  -> ffn_gate_up_shexp   (the fork's qwen35moe.cpp)
  ssm_beta       + ssm_alpha     -> ssm_beta_alpha      (qwen35.cpp upstream; the fork's qwen35moe.cpp)
The two halves must have the same type and row length; their quantized rows are concatenated byte for byte (per
expert for the 3D expert tensors), so nothing is requantized. Everything else is copied unchanged, in the same order,
with the merged tensor where its first half was.
"""
import argparse
import re
import sys
import types

import numpy as np

PAIRS = [('ffn_gate_exps', 'ffn_up_exps', 'ffn_gate_up_exps'),
         ('ffn_gate_shexp', 'ffn_up_shexp', 'ffn_gate_up_shexp'),
         ('ssm_beta', 'ssm_alpha', 'ssm_beta_alpha')]


def load_gguf(path):
    sys.path.insert(0, path)
    sys.modules.setdefault('yaml', types.ModuleType('yaml'))
    import gguf
    return gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--gguf-py', default='E:/llama.cpp-killtests/gguf-py')
    a = ap.parse_args()
    gguf = load_gguf(a.gguf_py)
    r = gguf.GGUFReader(a.src)
    by_name = {t.name: t for t in r.tensors}

    w = gguf.GGUFWriter(a.out, arch=r.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=r.endianess)
    align = r.fields.get(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        w.data_alignment = align.contents()
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)

    firsts = {p[0]: p for p in PAIRS}
    seconds = {p[1]: p for p in PAIRS}
    plan, merged = [], {}
    for t in r.tensors:
        m = re.fullmatch(r'blk\.(\d+)\.(\w+)\.weight', t.name)
        kind = m.group(2) if m else None
        if kind in seconds and f'blk.{m.group(1)}.{seconds[kind][0]}.weight' in by_name:
            continue  # emitted with its first half
        if kind in firsts:
            other = by_name.get(f'blk.{m.group(1)}.{firsts[kind][1]}.weight')
            if other is not None:
                if other.tensor_type != t.tensor_type or other.data.shape[-1] != t.data.shape[-1] or other.data.shape[:-2] != t.data.shape[:-2]:
                    sys.exit(f'{t.name}: {t.tensor_type.name} {list(t.data.shape)} against {other.name}: {other.tensor_type.name} {list(other.data.shape)}')
                plan.append((f'blk.{m.group(1)}.{firsts[kind][2]}.weight', [t, other]))  # a list: reader tensors are tuples
                merged[firsts[kind][2]] = merged.get(firsts[kind][2], 0) + 1
                continue
        plan.append((t.name, t))

    for name, src in plan:
        if isinstance(src, list):
            g, u = src
            shape = list(g.data.shape)
            shape[-2] += u.data.shape[-2]  # rows: [..., rows, row bytes or elements]
            w.add_tensor_info(name, tuple(shape), g.data.dtype, g.data.nbytes + u.data.nbytes, g.tensor_type)
        else:
            w.add_tensor_info(name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for name, src in plan:
        if isinstance(src, list):
            w.write_tensor_data(np.concatenate([src[0].data, src[1].data], axis=-2), tensor_endianess=r.endianess)
        else:
            w.write_tensor_data(src.data, tensor_endianess=r.endianess)
    w.close()
    print(', '.join(f'{n} x{c}' for n, c in merged.items()) or 'nothing to merge', f'-> {a.out}')


if __name__ == '__main__':
    main()
