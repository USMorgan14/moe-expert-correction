"""Print a GGUF file's architecture, block count and tensor names as JSON.

No dependencies. Usage:
    python gguf_info.py MODEL.gguf [--match REGEX]
With --match, also reports how many tensor names the regex finds (re.search,
the same semantics as llama.cpp's -ot / --override-tensor patterns).
"""
import json
import os
import re
import struct
import sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read(f, fmt):
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise EOFError("truncated GGUF header")
    return struct.unpack(fmt, data)[0]


def read_str(f):
    n = read(f, "<Q")
    return f.read(n).decode("utf-8", errors="replace")


def read_value(f, vtype):
    if vtype in SCALAR:
        return read(f, SCALAR[vtype])
    if vtype == 8:
        return read_str(f)
    if vtype == 9:
        etype = read(f, "<I")
        count = read(f, "<Q")
        if etype in SCALAR:
            f.seek(struct.calcsize(SCALAR[etype]) * count, 1)
        elif etype == 8:
            for _ in range(count):
                f.seek(read(f, "<Q"), 1)
        else:
            for _ in range(count):
                read_value(f, etype)
        return f"<array of {count}>"
    raise ValueError(f"unknown GGUF value type {vtype}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    pattern = None
    if "--match" in sys.argv:
        pattern = re.compile(sys.argv[sys.argv.index("--match") + 1])
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file: " + path)
        version = read(f, "<I")
        n_tensors = read(f, "<Q")
        n_kv = read(f, "<Q")
        meta = {}
        for _ in range(n_kv):
            key = read_str(f)
            vtype = read(f, "<I")
            meta[key] = read_value(f, vtype)
        names = []
        offsets = []
        for _ in range(n_tensors):
            name = read_str(f)
            n_dims = read(f, "<I")
            f.seek(8 * n_dims + 4, 1)  # dims, type
            offsets.append(read(f, "<Q"))
            names.append(name)
        align = meta.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
        file_size = os.fstat(f.fileno()).st_size
    # Tensor sizes from consecutive data offsets (includes alignment padding, which is negligible).
    order = sorted(range(n_tensors), key=lambda i: offsets[i])
    sizes = [0] * n_tensors
    for k, i in enumerate(order):
        end = offsets[order[k + 1]] if k + 1 < len(order) else file_size - data_start
        sizes[i] = end - offsets[i]
    arch = meta.get("general.architecture", "")
    block_re = re.compile(r"^blk\.(\d+)\.")
    # Blocks holding multi-token-prediction ("nextn") tensors do not run during normal decoding.
    mtp_blocks = sorted({int(block_re.match(n).group(1)) for n in names if ".nextn." in n and block_re.match(n)})
    block_count = meta.get(f"{arch}.block_count", 0)
    expert_count = meta.get(f"{arch}.expert_count", 0) or 0
    expert_used = meta.get(f"{arch}.expert_used_count", 0) or 0

    def in_mtp(n):
        m = block_re.match(n)
        return bool(m) and int(m.group(1)) in mtp_blocks

    # Weight bytes read per decoded token: everything except the embedding lookup table and the
    # MTP head, with routed-expert tensors scaled by the fraction of experts each token uses.
    per_token = 0.0
    for n, s in zip(names, sizes):
        if n.startswith("token_embd") or in_mtp(n):
            continue
        if "_exps" in n and expert_count:
            per_token += s * expert_used / expert_count
        else:
            per_token += s
    out = {
        "version": version,
        "arch": arch,
        "name": meta.get("general.name", ""),
        "block_count": block_count,
        "mtp_blocks": mtp_blocks,
        "main_layers": block_count - len(mtp_blocks),
        "expert_count": expert_count,
        "expert_used_count": expert_used,
        "n_tensors": n_tensors,
        "file_bytes": file_size,
        "bytes_per_token": int(per_token),
    }
    if pattern is not None:
        matched = [n for n in names if pattern.search(n)]
        out["match_count"] = len(matched)
        out["match_count_main"] = sum(1 for n in matched if not in_mtp(n))
        out["matched_bytes"] = sum(s for n, s in zip(names, sizes) if pattern.search(n))
        out["matched_example"] = matched[:4]
    else:
        out["tensors"] = names
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
