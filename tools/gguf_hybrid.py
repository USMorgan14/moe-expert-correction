"""Write a hybrid GGUF: the routed experts (ffn_*_exps) from LOW, every other tensor from HIGH where HIGH stores it
in a different type.

    py -3.13 -I tools/gguf_hybrid.py LOW.gguf HIGH.gguf OUT.gguf [--gguf-py E:/llama.cpp-qwen4/gguf-py]

For the expert correction the routed experts live on the GPU at 2 bits and are corrected from the Q4 file; nothing
corrects the other weights, so a low-bit file's attention, hyper-connection, output and embedding precision sets a floor
under KL. Taking those from the Q4_K_M file lowers it (Qwen4-35B-A3B, 4 Dec: KL 0.082 -> 0.071 at r = 3, see LAB-NOTES,
"Qwen4-35B-A3B"). Keeps LOW's metadata, tensor order and alignment and adds general.kt_hybrid. Tensors must have the
same name and shape in both files. For a split model pass part 1 of each, and give OUT the same -0000N-of-0000M
suffix; the other parts are unchanged, so copy or hard-link them beside OUT under the matching names.
Uses llama.cpp's gguf-py from --gguf-py (its optional yaml import is stubbed).
"""
import argparse
import os
import re
import sys
import types

EXPERT = re.compile(r'\.ffn_(gate|up|down|gate_up)_exps\.')


def load_gguf(path):
    sys.path.insert(0, path)
    sys.modules.setdefault('yaml', types.ModuleType('yaml'))
    import gguf
    return gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('low', help='the low-bit file whose routed experts are kept')
    ap.add_argument('high', help='the higher-precision file for everything else (e.g. Q4_K_M)')
    ap.add_argument('out')
    ap.add_argument('--gguf-py', default='E:/llama.cpp-qwen4/gguf-py')
    a = ap.parse_args()
    gguf = load_gguf(a.gguf_py)

    low = gguf.GGUFReader(a.low)
    high = {t.name: t for t in gguf.GGUFReader(a.high).tensors}
    arch = low.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(a.out, arch=arch, endianess=low.endianess)
    align = low.fields.get(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        writer.data_alignment = int(align.contents())
    for field in low.fields.values():
        # GGUFWriter writes the architecture and the GGUF.* header fields itself
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vtype, sub_type=sub)
    writer.add_key_value('general.kt_hybrid', 'routed experts from %s; other tensors from %s'
                         % (os.path.basename(a.low), os.path.basename(a.high)), gguf.GGUFValueType.STRING)

    chosen, swapped, delta = [], 0, 0
    low_names = set()
    for t in low.tensors:
        low_names.add(t.name)
        src = t
        h = high.get(t.name)
        if not EXPERT.search(t.name) and h is not None:
            if [int(x) for x in h.shape] != [int(x) for x in t.shape]:
                sys.exit(f'{t.name}: shape {list(h.shape)} in {a.high}, {list(t.shape)} in {a.low}')
            if h.tensor_type != t.tensor_type:
                src = h
                swapped += 1
                delta += int(h.n_bytes) - int(t.n_bytes)
        chosen.append(src)
        writer.add_tensor_info(t.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
    only_high = [n for n in high if n not in low_names]
    if only_high:
        print(f'warning: {len(only_high)} tensors of {a.high} are not in {a.low} (e.g. {only_high[0]}); '
              'pass matching parts of split files')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for src in chosen:
        writer.write_tensor_data(src.data, tensor_endianess=low.endianess)
    writer.close()
    print(f'{swapped} tensors from {a.high} ({delta / 1e9:+.3f} GB), {len(chosen) - swapped} kept; wrote {a.out}')


if __name__ == '__main__':
    main()
