#!/usr/bin/env python3
"""fix_dflash2_vocab.py SRC.gguf VOCAB_FROM.gguf DST.gguf: Inkling-2-Mini DFlash2 for llama.cpp with the real
vocabulary.  convert_hf_to_gguf.py takes the padded 201,024-entry vocabulary from the Hugging Face tokenizer; the
target GGUF and the DSpark draft use the 200,058 real tokens, and llama.cpp's DFlash head keeps vocab.n_tokens()
rows, so the draft proposed padding ids (200256) that the target cannot take.  Here: tokenizer.* from VOCAB_FROM,
the selector codebooks cut to the first n_vocab rows (padding rows, never valid picks); everything else as it is."""
import sys
import numpy as np
sys.path.insert(0, "/home/test/Inkling2-P100/src/llama.cpp-df2/gguf-py")
import gguf
src, voc, dst = sys.argv[1:4]
r, v = gguf.GGUFReader(src), gguf.GGUFReader(voc)
n_vocab = len(v.fields["tokenizer.ggml.tokens"].data)
arch = r.fields["general.architecture"].contents()
w = gguf.GGUFWriter(dst, arch)
def copy_field(f):
    if f.name.startswith("GGUF.") or f.name == "general.architecture": return
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        w.add_key_value(f.name, f.contents(), t, sub_type=f.types[-1])
    else:
        w.add_key_value(f.name, f.contents(), t)
KEEP = ("tokenizer.ggml.mask_token_id",)   # DFlash2's own (200056); DSpark's file has 0 there
for f in r.fields.values():
    if not f.name.startswith("tokenizer.") or f.name in KEEP: copy_field(f)
for f in v.fields.values():
    if f.name.startswith("tokenizer.") and f.name not in KEEP: copy_field(f)
for t in r.tensors:
    data = t.data
    shape = [int(x) for x in t.shape]
    if t.name.startswith("selector_predecessor") or t.name.startswith("selector_successor"):
        assert shape[1] > n_vocab, shape
        data = data[:n_vocab]
        shape = [shape[0], n_vocab]
    w.add_tensor(t.name, np.ascontiguousarray(data), raw_shape=list(reversed(shape)) if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16) else None, raw_dtype=t.tensor_type)
# Inkling normalizes its token embeddings (token_embd_norm): the draft file carries the target's norm, as the DSpark file does
for t in v.tensors:
    if t.name == "token_embd_norm.weight" and not any(x.name == t.name for x in r.tensors):
        w.add_tensor(t.name, np.ascontiguousarray(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("vocab", n_vocab, "->", dst)
