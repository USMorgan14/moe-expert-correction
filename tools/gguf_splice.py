"""Write a GGUF that is BASE everywhere except the tensors whose names match --match, which come from DONOR.

    py -3.13 -I tools/gguf_splice.py BASE.gguf --list [--match REGEX]
    py -3.13 -I tools/gguf_splice.py BASE.gguf --donor DONOR.gguf --match ffn_down_exps --out OUT.gguf

Keeps BASE's metadata, tensor order and alignment. A replaced tensor must have the same name and shape in DONOR; its
type may differ, which is the point. Uses llama.cpp's gguf-py from --gguf-py (its optional yaml import is stubbed).
"""
import argparse
import re
import sys
import types


def load_gguf(path):
    sys.path.insert(0, path)
    sys.modules.setdefault('yaml', types.ModuleType('yaml'))
    import gguf
    return gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('--donor')
    ap.add_argument('--match', default='')
    ap.add_argument('--out')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--gguf-py', default='E:/llama.cpp-killtests/gguf-py')
    a = ap.parse_args()
    gguf = load_gguf(a.gguf_py)
    pat = re.compile(a.match) if a.match else None
    base = gguf.GGUFReader(a.base)

    if a.list:
        for t in base.tensors:
            if pat is None or pat.search(t.name):
                print(f'{t.name:<36} {t.tensor_type.name:<8} {[int(x) for x in t.shape]} {t.n_bytes:,}')
        return
    if not (a.donor and a.out and pat):
        sys.exit('--donor, --match and --out are needed')

    donor = {t.name: t for t in gguf.GGUFReader(a.donor).tensors}
    arch = base.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(a.out, arch=arch, endianess=base.endianess)
    align = base.fields.get(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        writer.data_alignment = align.contents()
    for field in base.fields.values():
        # GGUFWriter writes the architecture and the GGUF.* header fields itself
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vtype, sub_type=sub)

    chosen, replaced, before, after = [], 0, 0, 0
    for t in base.tensors:
        src = t
        if pat.search(t.name):
            d = donor.get(t.name)
            if d is None:
                sys.exit(f'{t.name} is missing from the donor')
            if [int(x) for x in d.shape] != [int(x) for x in t.shape]:
                sys.exit(f'{t.name}: shape {list(d.shape)} in the donor, {list(t.shape)} in the base')
            src = d
            replaced += 1
            before += t.n_bytes
            after += d.n_bytes
        chosen.append(src)
        writer.add_tensor_info(t.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for src in chosen:
        writer.write_tensor_data(src.data, tensor_endianess=base.endianess)
    writer.close()
    print(f'{replaced} tensors replaced ({before / 1e9:.3f} GB -> {after / 1e9:.3f} GB); wrote {a.out}')


if __name__ == '__main__':
    main()
