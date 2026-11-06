"""The browser chat's Qwen3.5 model, as PyTorch (transformers) runs it on the weights the page stores: adds the
last position's logits and 12 greedy tokens to each case of the self-test `activation-profiler chat-export` wrote
for a Qwen3.5 model (Rust doesn't run its DeltaNet layers), and says what the page's 4 bits cost against the
original weights on the same prompts. Run with the voice venv's PyTorch (transformers 5):

    runs/tts-venv312/bin/python -I scripts/qwen35_reference.py Qwen/Qwen3.5-0.8B \
        runs/site-q35/models/qwen3.5-0.8b-<hash>.bin front-end/chat/chat-selftest-qwen3.5-0.8b.json

The page's file (`chat_web.rs`'s `export_hybrid`) stores the zero-centred norms as 1 + w, each attention layer's
q_proj split into its queries and gate, A_log as -exp(A_log) and the embedding cut to the tokenizer's vocabulary;
this undoes each, so the model here computes with exactly the page's matrices.

More uses:

    ... qwen35_reference.py inputs8 Qwen/Qwen3.5-0.8B <page file> <self-test file>
        adds `logits8` and `greedy8` to each case: the page's model with every 4-bit matrix's input rounded to 8 bits
        in groups of 32 as guesser-wasm's relaxed-SIMD build does (`quantize8`), which chat-selftest.mjs checks that
        build against

    ... qwen35_reference.py stats Qwen/Qwen3.5-0.8B runs/build/qwen35-stats.safetensors
        the mean square of each layer matrix's input per column on teacher conversations (their training halves),
        named as the page names its matrices, for `chat-export --input-stats` to choose 4-bit scales by
    ... qwen35_reference.py gptq Qwen/Qwen3.5-0.8B runs/build/qwen35-gptq.safetensors
        every layer matrix rounded to the page's 4 bits by GPTQ (Frantar et al., 2022: column by column, each
        column's rounding error spread over the columns not yet rounded, by the inverse of its inputs' second
        moments on teacher conversations), as values and f16 group scales, for `chat-export --rounded`
    ... qwen35_reference.py vocab Qwen/Qwen3.5-0.8B runs/build/qwen35-vocab.json
        the tokens to keep for an English chat (`chat-export --keep-tokens`): every token the project's English
        text uses (teacher and domain conversations, data/*.txt, 4,000 Wikipedia articles), every token without
        letters (emoji, symbols, digits), every single character, the special tokens, and the two parts of every
        kept token's merge, so the tokenizer, with the other merges dropped, still writes any text
    ... qwen35_reference.py eval Qwen/Qwen3.5-0.8B <page file>
        what the page's rounding costs: KL from the original model and how often its likeliest token is the same,
        over the assistant tokens of held-out teacher conversations (3 a domain; or 10 each of the domains given
        after the file, e.g. writing,tech,smalltalk, which neither stats nor gptq read)
"""
import glob
import json
import os
import struct
import sys
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

GREEDY = 12
# Where the models compute (Q35_DEVICE=cuda for the 2B and 4B: the 0.8B's CPU path takes hours on them). The
# original's tensors are read in the checkpoint's bf16 and widened to f32 on the device, so a 4B holds 8 GB of RAM
# and 16 GB of the GPU at a time. Q35_HESS=cpu keeps GPTQ's input moments in RAM (16 GB for the 4B).
DEV = torch.device(os.environ.get("Q35_DEVICE", "cpu"))
HESS = torch.device(os.environ.get("Q35_HESS", str(DEV)))


def ids_t(ids):
    return torch.tensor([ids], device=DEV)


def q4_scales(raw, name, rows, cols):
    """A 4-bit matrix's f32 scales [rows, cols / 32]: f16 each, or (chat-export --scale-bits 8, 2026-11-06) a byte
    each into the matrix's table of 256 f32 (`name.table`)."""
    b, buf = raw[f"{name}.scale"]
    if b["dtype"] == "u8":
        table = np.frombuffer(raw[f"{name}.table"][1], "<f4")
        return table[np.frombuffer(buf, "u1")].reshape(rows, cols // 32)
    return np.frombuffer(buf, "<f2").astype(np.float32).reshape(rows, cols // 32)


def read_page(path):
    """The page file's metadata and its tensors as float32 numpy arrays (matrices dequantized as the page reads them)."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"TNYG", "not a page model file"
    n = struct.unpack_from("<I", data, 4)[0]
    header = json.loads(data[8 : 8 + n])
    base = (8 + n + 7) // 8 * 8
    raw = {}
    for b in header["blobs"]:
        raw[b["name"]] = (b, data[base + b["offset"] : base + b["offset"] + b["bytes"]])
    out = {}
    for name, (b, buf) in raw.items():
        if name.endswith((".scale", ".table")) or name.startswith("tok."):
            continue
        shape, dtype = b["shape"], b["dtype"]
        if dtype == "f32":
            out[name] = np.frombuffer(buf, "<f4").reshape(shape).copy()
        elif dtype == "i8":
            s = np.frombuffer(raw[f"{name}.scale"][1], "<f4")
            out[name] = np.frombuffer(buf, "i1").reshape(shape).astype(np.float32) * s[:, None]
        elif dtype == "q4":
            rows, cols = shape
            s = q4_scales(raw, name, rows, cols)
            p = np.frombuffer(buf, "u1").reshape(rows, cols // 32, 16)
            # Within a group of 32: byte j holds weight j (low nibble) and weight j + 16 (high nibble), + 8.
            lo, hi = (p & 15).astype(np.float32) - 8, (p >> 4).astype(np.float32) - 8
            out[name] = (np.concatenate([lo, hi], axis=2) * s[:, :, None]).reshape(rows, cols)
        else:
            raise ValueError(f"{name}: {dtype}")
    meta = header["meta"]
    # Each page token's id in the model's own tokenizer (a cut vocabulary, `chat-export --keep-tokens`).
    if "tok.original_ids" in raw:
        meta["original_ids"] = np.frombuffer(raw["tok.original_ids"][1], "<u4").astype(np.int64)
    else:
        meta["original_ids"] = np.arange(meta["config"]["vocab_size"])
    return meta, out


def original(model_id):
    """The checkpoint's text-model tensors, renamed as Qwen3_5ForCausalLM names them (a Hugging Face id, or a folder
    holding the checkpoint's files, such as an edited copy)."""
    d = model_id if os.path.isdir(model_id) else snapshot_download(model_id)
    out = {}
    for f in glob.glob(f"{d}/*.safetensors"):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.startswith("model.language_model."):
                    out["model." + k[len("model.language_model.") :]] = s.get_tensor(k)
    return out


def page_state(meta, page):
    """Qwen3_5ForCausalLM's state dict from the page's tensors, each transform of the export undone."""
    c = meta["config"]
    nh, hd, h = c["num_attention_heads"], c["head_dim"], c["hidden_size"]
    t = lambda name: torch.from_numpy(page[name])
    sd = {"model.embed_tokens.weight": t("model.embed_tokens.weight"), "model.norm.weight": t("model.norm.weight") - 1}
    for l, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{l}."
        for n in ["input_layernorm.weight", "post_attention_layernorm.weight"]:
            sd[p + n] = t(p + n) - 1
        for n in ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]:
            sd[p + n] = t(p + n)
        if kind == "full_attention":
            q, g = t(p + "self_attn.q_proj.weight").reshape(nh, hd, h), t(p + "self_attn.gate_proj.weight").reshape(nh, hd, h)
            sd[p + "self_attn.q_proj.weight"] = torch.stack([q, g], dim=1).reshape(nh * 2 * hd, h)
            for n in ["k_proj", "v_proj", "o_proj"]:
                sd[p + f"self_attn.{n}.weight"] = t(p + f"self_attn.{n}.weight")
            for n in ["q_norm", "k_norm"]:
                sd[p + f"self_attn.{n}.weight"] = t(p + f"self_attn.{n}.weight") - 1
        else:
            a = p + "linear_attn."
            for n, page_name in [("in_proj_qkv", "qkv_proj"), ("in_proj_z", "z_proj"), ("out_proj", "out_proj"), ("in_proj_b", "in_b"), ("in_proj_a", "in_a")]:
                sd[f"{a}{n}.weight"] = t(f"{a}{page_name}.weight")
            sd[a + "conv1d.weight"] = t(a + "conv1d.weight").reshape(-1, 1, c["linear_conv_kernel_dim"])
            sd[a + "A_log"] = torch.log(-t(a + "neg_a"))
            sd[a + "dt_bias"] = t(a + "dt_bias")
            sd[a + "norm.weight"] = t(a + "norm.weight")
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return sd


def build(model_id, vocab, sd):
    cfg = AutoConfig.from_pretrained(model_id).text_config
    cfg.vocab_size = vocab
    cfg._attn_implementation = "eager"
    # Built on the device and filled a tensor at a time, so the given tensors (bf16, or the page's f32) are the only
    # copy in RAM: a 4B is 16 GB in f32.
    with torch.device(DEV):
        m = Qwen3_5ForCausalLM(cfg).float().eval()
    own = m.state_dict()
    unexpected = [k for k in sd if k not in own]
    missing = [k for k in own if k not in sd and k != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v)
    m.tie_weights()
    return m


@torch.no_grad()
def last_logits(m, ids):
    return m(input_ids=ids_t(ids)).logits[0, -1].float().cpu()


@torch.no_grad()
def greedy(m, ids, n, keep=None):
    """n tokens written greedily; with `keep` (page id → the model's id), m is the original model, read and
    written in page ids, choosing among the kept tokens only."""
    to = (lambda t: t) if keep is None else (lambda t: int(keep[t]))
    out, past, x = [], None, ids_t([to(t) for t in ids])
    for _ in range(n):
        r = m(input_ids=x, past_key_values=past, use_cache=True)
        past = r.past_key_values
        logits = r.logits[0, -1] if keep is None else r.logits[0, -1, torch.from_numpy(keep)]
        t = int(logits.argmax())
        out.append(t)
        x = ids_t([to(t)])
    return out


DOMAINS = ["law", "cooking", "finance", "fitness", "travel", "pets", "cars", "parenting", "gardening", "diy"]


def conversations(tok, split, per, limit, domains=None):
    """(ids, where the answer starts) of teacher conversations, as the page's prompt writes them."""
    out = []
    for d in domains or DOMAINS:
        with open(f"data/teacher/{d}/{split}.jsonl") as f:
            lines = f.readlines()[:per]
        for line in lines:
            m = json.loads(line)["messages"]
            p = f"<|im_start|>user\n{m[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tok(p + m[1]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"][:limit]
            out.append((ids, len(tok(p, add_special_tokens=False)["input_ids"])))
    return out


def original_model(model_id, vocab):
    orig = original(model_id)
    orig["model.embed_tokens.weight"] = orig["model.embed_tokens.weight"][:vocab].contiguous()
    orig["lm_head.weight"] = orig["model.embed_tokens.weight"]
    return build(model_id, vocab, orig)


def stats(model_id, out_path):
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    m = original_model(model_id, len(tok))
    sq, n = {}, {}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            sq[name] = sq.get(name, 0) + (x * x).sum(0).cpu()
            n[name] = n.get(name, 0) + x.shape[0]
        return f

    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers."):
            mod.register_forward_hook(hook(name))
    with torch.no_grad():
        for ids, _ in conversations(tok, "train", 4, 512):
            m(input_ids=ids_t(ids))
    page_names = {"in_proj_qkv": ["qkv_proj"], "in_proj_z": ["z_proj"], "q_proj": ["q_proj", "gate_proj"]}
    out = {}
    for name, s in sq.items():
        prefix, last = name.rsplit(".", 1)
        if last in ("in_proj_b", "in_proj_a"):
            continue
        for p in page_names.get(last, [last]):
            out[f"{prefix}.{p}.weight"] = (s / n[name]).contiguous()
    save_file(out, out_path)
    print(f"wrote {len(out)} matrices' input statistics to {out_path}")


ALPHAS = torch.linspace(1.0, 0.5, 21)


def group_scale(w, levels=7):
    """The f16 scale of each row's group of 32 (w [rows, 32]) among largest / levels · α, by the squared error it
    leaves (levels 7: the page's 4 bits, −7 to 7; 3: 3 bits)."""
    amax = w.abs().amax(1, keepdim=True)
    best, best_e = None, None
    for a in ALPHAS:
        s = (amax * a / levels).half().float().clamp(min=1e-30)
        e = ((torch.clamp(torch.round(w / s), -levels, levels) * s - w) ** 2).sum(1, keepdim=True)
        if best is None:
            best, best_e = s, e
        else:
            take = e < best_e
            best, best_e = torch.where(take, s, best), torch.where(take, e, best_e)
    return best


def gptq(w, h, block=128, damp=0.01, levels=7):
    """GPTQ rounding of w [rows, cols] (f32) to 4 bits (`levels` 7; 3 at 3 bits) in groups of 32 along each row, with
    h [cols, cols] = Σ x xᵀ of its inputs. Returns the rounded values and the scales [rows, cols / 32]."""
    w = w.to(DEV).clone()
    rows, cols = w.shape
    h = h.to(DEV).clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    h += damp * torch.mean(torch.diag(h)) * torch.eye(cols, device=DEV)
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    q = torch.zeros_like(w)
    scales = torch.zeros(rows, cols // 32, device=DEV)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        h1 = hinv[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            if (i1 + i) % 32 == 0:
                s = group_scale(w1[:, i : i + 32], levels)
                scales[:, (i1 + i) // 32] = s[:, 0]
            col = w1[:, i]
            qc = torch.clamp(torch.round(col / s[:, 0]), -levels, levels) * s[:, 0]
            q[:, i1 + i] = qc
            e = (col - qc) / h1[i, i]
            w1[:, i:] -= e[:, None] * h1[i, i:][None, :]
            err1[:, i] = e
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    return q.cpu(), scales.cpu()


@torch.no_grad()
def gptq_all(model_id, out_path, levels_for=None):
    """Every layer matrix rounded by GPTQ at 4 bits, stored as codes; with `levels_for` (a matrix's name -> levels),
    at those levels and stored as values (a study: the page has no 3-bit path)."""
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    m = original_model(model_id, len(tok))
    hs = {}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            hs[name] = hs.get(name, 0) + (x.T @ x).to(HESS)
        return f

    linears = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and n.startswith("model.layers.")}
    for n, mod in linears.items():
        if not n.endswith(("in_proj_b", "in_proj_a")):
            mod.register_forward_hook(hook(n))
    calib = conversations(tok, "train", 8, 512)
    for i, (ids, _) in enumerate(calib):
        m(input_ids=ids_t(ids))
    print(f"inputs of {len(hs)} matrices from {len(calib)} conversations", flush=True)
    nh, hd = m.config.num_attention_heads, m.config.head_dim
    out = {}
    for n, mod in linears.items():
        if n not in hs:
            continue
        q, sc = gptq(mod.weight.float(), hs.pop(n), levels=7 if levels_for is None else levels_for(n))
        # Stored as the page's codes (value / scale + 8: 1 to 15 at 4 bits, 5 to 11 at 3) with the f16 scales: a
        # quarter of the f32 values (a 4B's were 14 GB, more than the machine holds beside the input moments).
        q = (torch.round(q / sc.repeat_interleave(32, 1).clamp(min=1e-30)) + 8).to(torch.uint8)
        prefix, last = n.rsplit(".", 1)
        if last == "q_proj":
            # Each head's rows: its queries, then its gate (the page's q_proj and gate_proj).
            cols = q.shape[1]
            qh, sh = q.reshape(nh, 2, hd, cols), sc.reshape(nh, 2, hd, -1)
            for j, page in enumerate(["q_proj", "gate_proj"]):
                out[f"{prefix}.{page}.weight"] = qh[:, j].reshape(nh * hd, cols).contiguous()
                out[f"{prefix}.{page}.weight.scale"] = sh[:, j].reshape(nh * hd, -1).half().contiguous()
            continue
        page = {"in_proj_qkv": "qkv_proj", "in_proj_z": "z_proj"}.get(last, last)
        out[f"{prefix}.{page}.weight"] = q.contiguous()
        out[f"{prefix}.{page}.weight.scale"] = sc.half().contiguous()
        print(f"  {prefix}.{page}", flush=True)
    save_file(out, out_path)
    print(f"wrote {len(out) // 2} matrices rounded by GPTQ to {out_path}")


@torch.no_grad()
def gptq_embed(model_id, out_path, merge_with=None):
    """The embedding (tied to the output layer) rounded by GPTQ at 4 bits for its use as the output layer: the final
    hidden states' moments as its inputs, codes and f16 scales as `gptq_all` stores them, under the embedding's
    name (chat-export --embed-bits 4 --rounded takes them, selecting the kept tokens' rows). With `merge_with`, a
    file of layer matrices from `gptq_all`, the output holds both (2026-11-06: rounded to nearest in groups of 32
    the 2B's embedding cost KL 0.0485 -> 0.0676)."""
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    m = original_model(model_id, len(tok))
    hs = {}

    def hook(mod, inp, out):
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        hs["h"] = hs.get("h", 0) + (x.T @ x).to(HESS)

    m.lm_head.register_forward_hook(hook)
    calib = conversations(tok, "train", 8, 512)
    for ids, _ in calib:
        m(input_ids=ids_t(ids))
    print(f"the output layer's inputs from {len(calib)} conversations", flush=True)
    q, sc = gptq(m.lm_head.weight.float(), hs.pop("h"))
    q = (torch.round(q / sc.repeat_interleave(32, 1).clamp(min=1e-30)) + 8).to(torch.uint8)
    out = load_file(merge_with) if merge_with else {}
    out["model.embed_tokens.weight"] = q.contiguous()
    out["model.embed_tokens.weight.scale"] = sc.half().contiguous()
    save_file(out, out_path)
    print(f"wrote the embedding rounded by GPTQ ({tuple(q.shape)}){' with ' + merge_with if merge_with else ''} to {out_path}")


def byte_alphabet():
    """GPT-2's byte-level alphabet: the character standing for each byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def keep_tokens(model_id, out_path, ascii_too="ascii"):
    """With `ascii_too` (the default): every token whose text is printable ASCII as well, 127,733, so any English or
    code is written in the tokens the model learnt (2026-11-05: the texts' tokens alone left out `ctx` at a line's
    start, `.arc`, `.beginPath`, `.lineTo` and `.PI`, and the 4B drew its circles with fillRect, unable to say arc).
    "text" keeps only the texts' tokens."""
    import collections
    import unicodedata

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(model_id, "tokenizer.json")
    tok, tj = Tokenizer.from_file(path), json.load(open(path))
    v = tj["model"]["vocab"]
    merges = [m.split(" ") if isinstance(m, str) else m for m in tj["model"]["merges"]]
    parents = {v[a + b]: (v[a], v[b]) for a, b in merges}

    def texts():
        # Every teacher's answers (teacher, teacher-if, teacher-web2, teacher-web4: the web ones' HTML, CSS and JavaScript
        # were left out until 2026-11-05, so DOCTYPE, .getElementById and addEventListener weren't kept, and a model
        # without a web package wrote pages as "<!Dive into the physics world!>") and the forum conversations.
        for f in sorted(glob.glob("data/teacher*/*/*.jsonl") + glob.glob("data/domains/*/*.jsonl")):
            for line in open(f):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                for x in m.get("messages", []):
                    if isinstance(x.get("content"), str):
                        yield x["content"]
        for f in sorted(glob.glob("data/*.txt")) + sorted(glob.glob("data/wiki/*/*.txt"))[:4000]:
            yield open(f, errors="ignore").read()

    counts, batch = collections.Counter(), []
    for t in texts():
        batch.append(t[:20000])
        if len(batch) == 2000:
            for e in tok.encode_batch(batch, add_special_tokens=False):
                counts.update(e.ids)
            batch = []
    for e in tok.encode_batch(batch, add_special_tokens=False):
        counts.update(e.ids)
    back = byte_alphabet()
    letterless = set()
    for t, i in v.items():
        text = bytes(back[c] for c in t).decode("utf-8", errors="replace")
        if "\ufffd" not in text and not any(unicodedata.category(ch)[0] in "LM" for ch in text):
            letterless.add(i)
    keep = set(counts) | letterless | {i for t, i in v.items() if len(t) == 1}
    if ascii_too == "ascii":
        for t, i in v.items():
            text = bytes(back[c] for c in t).decode("utf-8", errors="replace")
            if text and all(32 <= ord(ch) < 127 or ch in "\n\t" for ch in text):
                keep.add(i)
    stack = list(keep)
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p not in keep:
                keep.add(p)
                stack.append(p)
    keep |= {a["id"] for a in tj["added_tokens"]}
    json.dump({"model": model_id, "keep": sorted(keep)}, open(out_path, "w"))
    print(f"{sum(counts.values()) / 1e6:.1f}M tokens of text use {len(counts)} tokens; with {len(letterless)} without letters, "
          f"single characters, merge parts and special tokens, {len(keep)} of {tok.get_vocab_size(True)} kept -> {out_path}")


@torch.no_grad()
def evaluate(model_id, page_path, domains=None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    meta, page = read_page(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    kl, same, n, nll_o, nll_p, cut, skipped = 0.0, 0, 0, 0.0, 0.0, 0.0, 0
    test = [c for c in conversations(tok, "eval", 3 if domains is None else 10, 400, domains and domains.split(",")) if all(i in to_page for i in c[0])]
    # The original first (its log-probabilities over the page's tokens kept, f32 in RAM), then the page's model, so
    # one model at a time is on the device (a 4B is 16 GB in f32).
    om = original_model(model_id, len(tok))
    keep_t = torch.from_numpy(keep).to(DEV)
    los = []
    for ids, s in test:
        full = torch.log_softmax(om(input_ids=ids_t(ids)).logits[0, s - 1 : -1].float(), -1)
        # The original's distribution over the page's tokens (what it puts on the others is reported).
        cut += (1 - full[:, keep_t].exp().sum(-1)).sum().item()
        los.append(torch.log_softmax(full[:, keep_t], -1).cpu())
    del om
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    pm = build(model_id, vocab, page_state(meta, page))
    del page
    for (ids, s), lo in zip(test, los):
        ids = [to_page[i] for i in ids]
        lp = torch.log_softmax(pm(input_ids=ids_t(ids)).logits[0, s - 1 : -1].float(), -1).cpu()
        kl += (lo.exp() * (lo - lp)).sum().item()
        same += (lo.argmax(-1) == lp.argmax(-1)).sum().item()
        y = torch.tensor(ids[s:])
        nll_o -= lo.gather(1, y[:, None]).sum().item()
        nll_p -= lp.gather(1, y[:, None]).sum().item()
        n += lo.shape[0]
    print(f"{page_path}: on {n} assistant tokens of {len(test)} held-out teacher conversations, KL from the original {kl / n:.4f}, "
          f"the same likeliest token {same / n:.1%}, perplexity of the answers {np.exp(nll_o / n):.2f} -> {np.exp(nll_p / n):.2f}"
          + (f"; the original's chance on tokens the page leaves out {cut / n:.2e}" if len(keep) < len(tok) else "")
          )


def inputs8(model_id, page_path, test_path):
    """Each case's last logits and greedy tokens with the 4-bit matrices' inputs at 8 bits, as `quantize8` rounds them:
    groups of 32, x · (127 / largest) in f32, half away from zero. The 8-bit matrices (the output layer and each
    DeltaNet layer's b and a) keep their inputs, as the page's 16-bit inputs are within 2e-5 of them."""
    torch.set_num_threads(8)
    meta, page = read_page(page_path)
    vocab = meta["config"]["vocab_size"]
    pm = build(model_id, vocab, page_state(meta, page))
    del page

    def rounded(mod, args):
        x = args[0].float()
        g = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
        top = g.abs().amax(-1, keepdim=True)
        inv = torch.where(top > 0, 127.0 / torch.where(top > 0, top, torch.ones_like(top)), torch.zeros_like(top))
        v = g * inv
        q = torch.sign(v) * torch.floor(v.abs() + 0.5)
        s = top / 127.0
        return ((q * s).reshape(x.shape).to(args[0].dtype),) + args[1:]

    for name, mod in pm.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head" and not name.endswith(("in_proj_b", "in_proj_a")):
            mod.register_forward_pre_hook(rounded)
    test = json.load(open(test_path))
    for i, c in enumerate(test["cases"]):
        lp = last_logits(pm, c["ids"])
        c["logits8"] = [round(float(x), 5) for x in lp]
        c["greedy8"] = greedy(pm, c["ids"], GREEDY)
        same = sum(a == b for a, b in zip(c["greedy8"], c["greedy"]))
        print(f"case {i + 1}: 8-bit inputs against 16: largest logit difference {max(abs(a - b) for a, b in zip(c['logits8'], c['logits'])):.3f}, greedy the same for {same}/{GREEDY}")
    json.dump(test, open(test_path, "w"))
    print(f"wrote {test_path}")


def main():
    if sys.argv[1] == "inputs8":
        return inputs8(*sys.argv[2:5])
    if sys.argv[1] == "stats":
        return stats(*sys.argv[2:4])
    if sys.argv[1] == "eval":
        return evaluate(*sys.argv[2:5])
    if sys.argv[1] == "vocab":
        return keep_tokens(*sys.argv[2:5])
    if sys.argv[1] == "gptq":
        torch.set_num_threads(16)
        return gptq_all(*sys.argv[2:4])
    if sys.argv[1] == "gptq-embed":
        torch.set_num_threads(16)
        return gptq_embed(*sys.argv[2:5])
    model_id, page_path, test_path = sys.argv[1:4]
    torch.set_num_threads(8)
    meta, page = read_page(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    test = json.load(open(test_path))
    # The page's model first, then the original, so one is on the device at a time (a 4B is 16 GB in f32).
    pm = build(model_id, vocab, page_state(meta, page))
    del page
    lps = []
    for c in test["cases"]:
        t0 = time.time()
        lp = last_logits(pm, c["ids"])
        c["logits"] = [round(float(x), 5) for x in lp]
        c["greedy"] = greedy(pm, c["ids"], GREEDY)
        lps.append((lp, time.time() - t0))
    del pm
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    om = original_model(model_id, int(keep.max()) + 1)
    for i, (c, (lp, took)) in enumerate(zip(test["cases"], lps)):
        t0 = time.time()
        lo = last_logits(om, [int(keep[t]) for t in c["ids"]])[torch.from_numpy(keep)]
        g0 = greedy(om, c["ids"], GREEDY, keep)
        kl = torch.sum(torch.softmax(lo, 0) * (torch.log_softmax(lo, 0) - torch.log_softmax(lp, 0))).item()
        same = sum(a == b for a, b in zip(c["greedy"], g0))
        print(f"case {i + 1}: {len(c['ids'])} tokens; 4-bit page against the original: KL {kl:.4f}, top-1 {'same' if lp.argmax() == lo.argmax() else 'differs'}, "
              f"greedy agrees on {same}/{GREEDY} ({took + time.time() - t0:.1f} s)")
    json.dump(test, open(test_path, "w"))
    print(f"wrote {test_path}")


if __name__ == "__main__":
    main()
