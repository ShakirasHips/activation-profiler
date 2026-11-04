"""Qwen3.5's multi-token prediction head (the checkpoint's mtp.*) as a page file of its own, for the chat to draft
the token after next and check it with the model (speculative decoding; docs/chat.md, *Drafting the token after next*).

    runs/tts-venv312/bin/python -I scripts/mtp_export.py <page model file> <out folder> [draft tokens, default 16384]

Writes <out folder>/<model>-mtp-<hash>.bin (the page file's model, such as qwen3.5-0.8b) in the page model file's format (TNYG, a JSON header, the blobs):

- the head's one decoder layer (gated attention: q and its output gate apart, as the page stores them, k, v, o, the
  query and key norms; the FFN's gate, up and down; its two norms), fc [hidden, 2 hidden], and its three norms
  (embedding, hidden, final), every matrix at 8 bits (rounded to nearest, an f32 scale per row: the page's i8; or 4,
  MTP_BITS=4, the page's q4, a scale per 32 at f16) and every zero-centred norm as 1 + w, as `chat_web.rs` stores
  the model's;
- a draft output layer: the tied embedding's rows of the most frequent tokens of the teacher's answers (every domain,
  600 conversations a file), at 4 bits, and their page ids (`draft_ids`), since the full output layer (94 MB at 8
  bits) would cost a draft as much as two of the model's layers' worth of reading. The 16,384 most frequent cover
  97.8% of the answers' tokens.

The head is the original checkpoint's (the page's edited model leaves it as it is). Its input is the model's final
hidden state after the final norm and the next token's embedding, concatenated embedding first.
"""
import collections
import glob
import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen35_reference as ref  # noqa: E402

# The page model's checkpoint (its file's `model`), set in main.
MODEL = "Qwen/Qwen3.5-0.8B"
# The bits of the head's layer and fc (MTP_BITS=4 or 8; the draft output layer is always 4): rounded to nearest at 4,
# its drafts were kept 7 points less often than in f32 (56.6% against 63.5% on six replies); at 8, as often.
BITS = int(os.environ.get("MTP_BITS", "8"))


def q4(w):
    """A matrix [rows, cols] (cols a multiple of 32) at the page's 4 bits: per group of 32 a scale (largest magnitude
    / 7, at f16) and values rounded to nearest in -8..7 + 8, byte j of a group holding value j low and j + 16 high."""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    g = w.reshape(rows, cols // 32, 32)
    s = (np.abs(g).max(-1) / 7).astype(np.float16)
    sf = s.astype(np.float32)
    q = np.where(sf[..., None] > 0, np.rint(g / np.where(sf > 0, sf, 1)[..., None]), 0)
    q = (np.clip(q, -8, 7) + 8).astype(np.uint8)
    packed = q[..., :16] | (q[..., 16:] << 4)
    return packed.reshape(rows, cols // 2).tobytes(), s.tobytes()


def i8(w):
    """A matrix [rows, cols] at the page's 8 bits: values rounded to nearest in -127..127 and an f32 scale per row
    (largest magnitude / 127)."""
    w = np.asarray(w, np.float32)
    s = np.abs(w).max(1) / 127
    q = np.where(s[:, None] > 0, np.rint(w / np.where(s > 0, s, 1)[:, None]), 0)
    return np.clip(q, -127, 127).astype(np.int8).tobytes(), s.astype("<f4").tobytes()


def draft_tokens(keep, k):
    """The page ids of the k tokens most frequent in the teacher's answers."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    to_page = {int(o): i for i, o in enumerate(keep)}
    cnt = collections.Counter()
    for f in sorted(glob.glob("data/teacher*/*/train.jsonl")):
        with open(f) as fh:
            for i, line in enumerate(fh):
                if i >= 600:
                    break
                for t in json.loads(line)["messages"]:
                    if t["role"] == "assistant":
                        cnt.update(to_page[x] for x in tok(t["content"])["input_ids"] if x in to_page)
    total = sum(cnt.values())
    top = [t for t, _ in cnt.most_common(k)]
    # Fill up with the page's lowest ids (single bytes and the most common merges) if the answers had fewer.
    seen = set(top)
    top += [t for t in range(len(keep)) if t not in seen][: k - len(top)]
    print(f"draft vocabulary: {k} tokens, {sum(cnt[t] for t in top) / total:.4f} of the answers' {total} tokens")
    return np.array(top, np.uint32)


def main():
    page_path, out_dir = sys.argv[1:3]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
    meta, _ = ref.read_page(page_path)
    keep = meta["original_ids"]
    global MODEL
    MODEL = meta["model"]
    cfg = AutoConfig.from_pretrained(MODEL).text_config
    h, nh, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim
    d = snapshot_download(MODEL)
    mtp, embed = {}, None
    for f in glob.glob(f"{d}/*.safetensors"):
        with safe_open(f, "pt") as s:
            for name in s.keys():
                if name.startswith("mtp."):
                    mtp[name[4:]] = s.get_tensor(name).float().numpy()
                elif name == "model.language_model.embed_tokens.weight":
                    embed = s.get_tensor(name).float().numpy()
    blobs = []

    def put(name, dtype, shape, data):
        blobs.append((name, dtype, list(shape), data))

    def vec(name, w, centred=True):
        put(name, "f32", w.shape, (np.asarray(w, np.float32) + (1 if centred else 0)).astype("<f4").tobytes())

    def mat(name, w, bits=BITS):
        if bits == 8:
            q, s = i8(w)
            put(name, "i8", w.shape, q)
            put(f"{name}.scale", "f32", (w.shape[0],), s)
        else:
            q, s = q4(w)
            put(name, "q4", w.shape, q)
            put(f"{name}.scale", "f16", (w.shape[0], w.shape[1] // 32), s)

    p = "layers.0."
    qg = mtp[p + "self_attn.q_proj.weight"].reshape(nh, 2, hd, h)
    mat("mtp.self_attn.q_proj.weight", qg[:, 0].reshape(nh * hd, h))
    mat("mtp.self_attn.gate_proj.weight", qg[:, 1].reshape(nh * hd, h))
    for n in ["k_proj", "v_proj", "o_proj"]:
        mat(f"mtp.self_attn.{n}.weight", mtp[p + f"self_attn.{n}.weight"])
    for n in ["q_norm", "k_norm"]:
        vec(f"mtp.self_attn.{n}.weight", mtp[p + f"self_attn.{n}.weight"])
    for n in ["gate_proj", "up_proj", "down_proj"]:
        mat(f"mtp.mlp.{n}.weight", mtp[p + f"mlp.{n}.weight"])
    vec("mtp.input_layernorm.weight", mtp[p + "input_layernorm.weight"])
    vec("mtp.post_attention_layernorm.weight", mtp[p + "post_attention_layernorm.weight"])
    mat("mtp.fc.weight", mtp["fc.weight"])
    for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"]:
        vec(f"mtp.{n}.weight", mtp[f"{n}.weight"])
    ids = draft_tokens(keep, k)
    mat("mtp.draft_head.weight", embed[keep[ids]], 4)
    put("mtp.draft_ids", "u32", ids.shape, ids.astype("<u4").tobytes())

    # As guesser.js's writeFile: each blob at a multiple of 8 after the header.
    header_blobs, offset, data = [], 0, []
    for name, dtype, shape, b in blobs:
        offset = (offset + 7) // 8 * 8
        header_blobs.append({"name": name, "dtype": dtype, "shape": shape, "offset": offset, "bytes": len(b)})
        data.append((offset, b))
        offset += len(b)
    m = {"kind": "mtp", "model": MODEL, "for": os.path.basename(page_path), "draft_tokens": int(k), "bits": BITS,
         "config": {"hidden_size": h, "num_attention_heads": nh, "num_key_value_heads": cfg.num_key_value_heads,
                    "head_dim": hd, "intermediate_size": cfg.intermediate_size, "rms_norm_eps": cfg.rms_norm_eps}}
    header = json.dumps({"meta": m, "blobs": header_blobs}).encode()
    base = (8 + len(header) + 7) // 8 * 8
    out = bytearray(b" " * (base + offset))
    out[:4] = b"TNYG"
    struct.pack_into("<I", out, 4, len(header))
    out[8 : 8 + len(header)] = header
    for o, b in data:
        out[base + o : base + o + len(b)] = b
    digest = hashlib.sha256(out).hexdigest()[:8]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{MODEL.rsplit('/', 1)[-1].lower()}-mtp-{digest}.bin")
    with open(path, "wb") as f:
        f.write(out)
    print(f"wrote {path} ({len(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    with torch.no_grad():
        main()
