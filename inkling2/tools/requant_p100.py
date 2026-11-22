#!/usr/bin/env python3
"""requant_p100.py SRC.gguf DST.gguf MODE [GGUF_PY_DIR]

Rewrites Inkling-2-Mini UD-Q8_K_XL for the P100 port. Every tensor is copied byte for byte except:
  MODE coda : the BF16 routed experts (layers 20-23: ffn_gate_up_exps / ffn_down_exps) -> Q8_0, so the engine can
              keep them in its VRAM expert cache and its GPU and AVX2 kernels take them (it caches no BF16 expert).
  MODE attn : the same, and the big attention matrices (attn_q / attn_gate / attn_k / attn_v / attn_output /
              attn_rel) and the head (output.weight) -> Q8_0: they are read 48 times a token (the looped core), and
              in BF16 they were most of the bytes a decode step reads.  The small BF16 matrices (attn_sink_proj, the
              k/v conv projections, the loop controllers) and token_embd stay BF16.
  MODE all  : the same, and every other BF16 matrix (attention, loop controllers, the head) -> Q8_0 as well.
              token_embd stays BF16 (the engine reads its rows on the host).
Q8_0 is gguf-py's quantizer: llama.cpp's own rounding (per 32 values: d = max|x| / 127, q = round(x / d)).
"""
import sys, time, pathlib
src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
if len(sys.argv) > 4: sys.path.insert(0, sys.argv[4])
import numpy as np
import gguf
from gguf import quants
assert mode in ("coda", "attn", "all")
ATTN = ("attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "attn_rel.weight")
Q8 = gguf.GGMLQuantizationType.Q8_0
BF16 = gguf.GGMLQuantizationType.BF16

r = gguf.GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = gguf.GGUFWriter(dst, arch=arch, endianess=r.endianess)
for f in r.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
w.add_key_value("general.p100_requant", f"{mode}: BF16 -> Q8_0 by requant_p100.py from {pathlib.Path(src).name}",
                gguf.GGUFValueType.STRING)

def elems(t):   # GGUFReader hands BF16 as bytes: (..., 2 * n_in) uint8 -> (..., n_in) uint16
    return np.asarray(t.data).view(np.uint16)

def target(t):
    if t.tensor_type != BF16 or t.data.ndim < 2 or (t.data.shape[-1] // 2) % 32 != 0:
        return None
    if "_exps.weight" in t.name:
        return Q8
    if mode == "all" and t.name != "token_embd.weight":
        return Q8
    if mode == "attn" and (t.name.split(".", 2)[-1] in ATTN or t.name == "output.weight"):
        return Q8
    return None

plan, n_conv, before, after = [], 0, 0, 0
for t in r.tensors:
    q = target(t)
    before += t.n_bytes
    if q is None:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        plan.append((t, None, None))
        after += t.n_bytes
    else:
        shape = list(elems(t).shape)
        bshape = shape[:-1] + [shape[-1] // 32 * 34]
        nb = int(np.prod(bshape))
        w.add_tensor_info(t.name, bshape, np.uint8, nb, q)
        plan.append((t, q, bshape))
        n_conv += 1
        after += nb
print(f"{len(plan)} tensors, {n_conv} to Q8_0: {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB", flush=True)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
t0 = time.time()
for i, (t, q, bshape) in enumerate(plan):
    if q is None:
        w.write_tensor_data(t.data)
        continue
    e = elems(t)
    a = e.reshape(-1, e.shape[-1])                                 # uint16 rows of BF16
    out = np.empty((a.shape[0], a.shape[1] // 32 * 34), dtype=np.uint8)
    step = max(1, (64 << 20) // (a.shape[1] * 4))                  # ~64 MB of floats at a time
    for j in range(0, a.shape[0], step):
        f32 = (a[j:j + step].astype(np.uint32) << 16).view(np.float32)
        out[j:j + step] = quants.quantize(f32, Q8)
    w.write_tensor_data(out.reshape(bshape))
    print(f"  {t.name}: {list(e.shape)} BF16 -> Q8_0 ({time.time() - t0:.0f} s)", flush=True)
w.close()
print(f"done in {time.time() - t0:.0f} s: {dst}")
