"""Studies of the page's compression of a Qwen3.5 model, on top of scripts/qwen35_reference.py (run with the voice
venv's PyTorch; Q35_DEVICE=cuda runs the models on the GPU):

    runs/tts-venv312/bin/python -I scripts/qwen35_study.py scales8 <original> <page file> [log256|lloyd256|e4m3]
        the page's 4-bit matrices with each group's f16 scale replaced by an 8-bit one: an index into a table of 256
        scales per matrix, spaced evenly in the log (log256) or fitted to the scales (lloyd256: Lloyd's algorithm in
        the log), or the e4m3 8-bit float; says what it costs (KL from the original, as `eval`) and saves

    ... qwen35_study.py gptq3 <original> <out.safetensors> <kinds>
        GPTQ rounding with the matrices of `kinds` (attn, delta, ffn, or several with commas) at 3 bits (−3 to 3 in
        groups of 32) and the rest at 4, stored as values (the page has no 3-bit path); then
    ... qwen35_study.py eval-rounded <original> <page file> <rounded.safetensors>
        the page's model with those matrices in place of its own, and what it costs

    ... qwen35_study.py heal <original> <page file> <out.safetensors> [steps] [lr]
        heals the page's 4-bit matrices: their values train through their rounding (straight-through, each group's
        scale as the page's) to match the original's next-token distribution on teacher conversations, and the
        healed codes are written in `gptq`'s format for `chat-export --rounded`

    ... qwen35_study.py recover <original> <page file> <out.safetensors> [rank] [steps] [lr] [conversations a domain]
        a package that is always on and only undoes the rounding: rank `rank` beside every layer matrix of the page's
        frozen 4-bit model, trained to the original's next-token distributions; says the KL from the original on
        held-out conversations without it and with it

    ... qwen35_study.py cq-ref <original> <page file> <cq file> <selftest in> <selftest out>
        the page's model with a cq file's matrices in place of its own: what it costs, and chat-selftest's cases as
        it answers them, for the file `activation-profiler dict-pack --page` makes of the same integers

<original> is the Hugging Face id or the checkpoint folder the page was made from (the edited model's folder for
the live 0.8B).

    ... qwen35_study.py littlebit <original> <page file> <bits> [itq: 1|0] [steps] [lr] [conversations a domain]
        LittleBit-2 (arXiv 2603.00042) in place of the page's 4-bit matrices: each as two paths of sign matrices of
        low rank with three scale vectors, `bits` a weight, started from the original's SVD (rotated to the signs by
        Joint-ITQ unless itq is 0), then trained through the signs to the original's next-token distributions and
        hidden states; says the cost before and after the training

    ... qwen35_study.py cq <original> <page file> <bits,bits,...> [steps] [heal steps] [heal lr]
        continuous quantisation (~/continuous-quantisation, SPEC.md) in place of the page's 4-bit matrices: integers
        times a step per row (Fisher) and per column (the inputs' Hessian), rounded with error feedback, their
        entropy `bits` a weight with the scales counted; with `steps`, each matrix's share of the bits is learnt
        first by noise training (and with Q35_CQ_SAVE=<folder>, the integers, row steps and column steps are kept
        there as cq-<bits>.safetensors, which `activation-profiler dict-pack` packs as the page holds them). With
        `heal steps` (one `bits` only), the rounded weights then train through their rounding, steps fixed, to the
        original's next-token distributions and hidden states, and the integers' entropy is counted again. Says what each costs beside the page's own rounding"""
import json
import os
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen35_reference as ref  # noqa: E402

DEV = ref.DEV


def read_page_raw(path):
    """The page file's metadata, its tensors dequantized (as `read_page`) and, for the 4-bit matrices, their codes
    [rows, cols] (−8 to 7 as stored, so value = code · scale) and f32 scales [rows, cols / 32]."""
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 4)[0]
    header = json.loads(data[8 : 8 + n])
    base = (8 + n + 7) // 8 * 8
    raw = {b["name"]: (b, data[base + b["offset"] : base + b["offset"] + b["bytes"]]) for b in header["blobs"]}
    q4 = {}
    for name, (b, buf) in raw.items():
        if b["dtype"] == "q4":
            rows, cols = b["shape"]
            s = ref.q4_scales(raw, name, rows, cols)
            p = np.frombuffer(buf, "u1").reshape(rows, cols // 32, 16)
            lo, hi = (p & 15).astype(np.int8) - 8, (p >> 4).astype(np.int8) - 8
            q4[name] = (np.concatenate([lo, hi], axis=2).reshape(rows, cols), s)
    meta, page = ref.read_page(path)
    return meta, page, q4


def evaluate_state(model_id, meta, page, label, domains=None, pm=None):
    """`ref.evaluate`'s measure for a page state already in memory (its tensors replaced by a study)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    test = [c for c in ref.conversations(tok, "eval", 3 if domains is None else 10, 400, domains) if all(i in to_page for i in c[0])]
    om = ref.original_model(model_id, len(tok))
    keep_t = torch.from_numpy(keep).to(DEV)
    los = []
    with torch.no_grad():
        for ids, s in test:
            full = torch.log_softmax(om(input_ids=ref.ids_t(ids)).logits[0, s - 1 : -1].float(), -1)
            los.append(torch.log_softmax(full[:, keep_t], -1).cpu())
    del om
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    given = pm is not None
    if not given:
        pm = ref.build(model_id, vocab, ref.page_state(meta, page))
    kl, same, n, nll_o, nll_p = 0.0, 0, 0, 0.0, 0.0
    with torch.no_grad():
        for (ids, s), lo in zip(test, los):
            ids = [to_page[i] for i in ids]
            lp = torch.log_softmax(pm(input_ids=ref.ids_t(ids)).logits[0, s - 1 : -1].float(), -1).cpu()
            kl += (lo.exp() * (lo - lp)).sum().item()
            same += (lo.argmax(-1) == lp.argmax(-1)).sum().item()
            y = torch.tensor(ids[s:])
            nll_o -= lo.gather(1, y[:, None]).sum().item()
            nll_p -= lp.gather(1, y[:, None]).sum().item()
            n += lo.shape[0]
    r = {"label": label, "tokens": n, "conversations": len(test), "kl": kl / n, "top1": same / n, "ppl_original": float(np.exp(nll_o / n)), "ppl": float(np.exp(nll_p / n))}
    print(f"{label}: on {n} assistant tokens of {len(test)} held-out teacher conversations, KL from the original {r['kl']:.4f}, "
          f"the same likeliest token {r['top1']:.1%}, perplexity of the answers {r['ppl_original']:.2f} -> {r['ppl']:.2f}", flush=True)
    if given:
        return r
    del pm
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    return r


def e4m3(x):
    """x rounded to the nearest e4m3 float (4 exponent bits, 3 of mantissa, bias 7: 2^-6 · 1.125 to 448)."""
    x = x.clone()
    e = torch.floor(torch.log2(x.clamp(min=2**-9)))
    e = e.clamp(-6, 8)
    step = 2.0**e / 8
    return (torch.round(x / step) * step).clamp(max=448)


def scales8(model_id, page_path, how="log256"):
    meta, page, q4 = read_page_raw(page_path)
    err, count, worst = 0.0, 0, 0.0
    for name, (codes, s) in q4.items():
        st = torch.from_numpy(s)
        pos = st[st > 0]
        if how == "e4m3":
            # Scales are small (1e-4 to 1e-1): scaled by a power of two per matrix so the largest is near 448.
            shift = 2.0 ** torch.floor(torch.log2(448 / pos.max()))
            new = e4m3(st * shift) / shift
        else:
            lo, hi = pos.min().log(), pos.max().log()
            table = torch.linspace(lo, hi, 256)
            if how == "lloyd256":
                x = pos.log()
                for _ in range(30):
                    idx = torch.bucketize(x, (table[1:] + table[:-1]) / 2)
                    sums = torch.zeros(256).index_add_(0, idx, x)
                    cnt = torch.zeros(256).index_add_(0, idx, torch.ones_like(x))
                    table = torch.where(cnt > 0, sums / cnt.clamp(min=1), table)
                    table, _ = table.sort()
            idx = torch.bucketize(st.log(), (table[1:] + table[:-1]) / 2)
            new = torch.where(st > 0, table[idx].exp(), st)
        rel = ((new - st).abs() / st.clamp(min=1e-30))[st > 0]
        err += rel.sum().item()
        count += rel.numel()
        worst = max(worst, rel.max().item())
        page[name] = (torch.from_numpy(codes).float() * new.repeat_interleave(32, 1)).numpy()
    saved = sum(s.size for _, s in q4.values())
    print(f"{how}: {count} scales replaced, mean relative change {err / count:.4%}, worst {worst:.2%}; {saved / 1e6:.1f} MB saved (an f16 scale -> a byte)", flush=True)
    r = evaluate_state(model_id, meta, page, f"scales {how}")
    r.update({"scales": how, "saved_bytes": saved, "mean_rel": err / count, "worst_rel": worst})
    return r


KINDS = {
    "attn": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    "delta": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"),
    "ffn": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
}


def gptq3(model_id, out_path, kinds):
    names = sum((KINDS[k] for k in kinds.split(",")), ())
    three = lambda n: 3 if any(n.endswith(x) for x in names) else 7
    torch.set_num_threads(16)
    ref.gptq_all(model_id, out_path, levels_for=three)


def eval_rounded(model_id, page_path, rounded_path, label=None):
    from safetensors import safe_open

    meta, page = ref.read_page(page_path)
    n, bits3 = 0, 0
    with safe_open(rounded_path, "pt") as f:
        for k in f.keys():
            if k.endswith(".scale"):
                continue
            v = f.get_tensor(k)
            if v.dtype == torch.uint8:
                s = f.get_tensor(k + ".scale").float()
                v = (v.float() - 8) * s.repeat_interleave(32, 1)
            page[k] = v.float().numpy()
            n += 1
    return evaluate_state(model_id, meta, page, label or f"rounded {os.path.basename(rounded_path)}")


class Quant(torch.nn.Module):
    """A linear layer whose weight is rounded to the page's 4 bits on the way (fixed group scales), training
    straight through the rounding."""

    def __init__(self, lin, scales):
        super().__init__()
        self.weight = torch.nn.Parameter(lin.weight.detach().clone())
        self.register_buffer("scale", scales.repeat_interleave(32, 1).clamp(min=1e-30))

    def rounded(self):
        w = self.weight
        q = torch.clamp(torch.round(w / self.scale), -7, 7) * self.scale
        return w + (q - w).detach()

    def forward(self, x):
        return torch.nn.functional.linear(x, self.rounded())


def heal(model_id, page_path, out_path, steps=300, lr=2e-5, per=40, limit=512):
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    steps, lr, per = int(steps), float(lr), int(per)
    tok = AutoTokenizer.from_pretrained(model_id)
    meta, page, q4 = read_page_raw(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    keep_t = torch.from_numpy(keep).to(DEV)
    nh, hd = meta["config"]["num_attention_heads"], meta["config"]["head_dim"]
    # The page's model with every 4-bit matrix as a Quant: its scales from the page (q_proj's and gate_proj's
    # interleaved per head, as page_state joins them).
    pm = ref.build(model_id, vocab, ref.page_state(meta, page))
    del page
    for p in pm.parameters():
        p.requires_grad_(False)
    quants = {}
    for name, mod in list(pm.named_modules()):
        if not (isinstance(mod, torch.nn.Linear) and name.startswith("model.layers.")):
            continue
        prefix, last = name.rsplit(".", 1)
        if last == "q_proj":
            q, g = q4[f"{prefix}.q_proj.weight"][1], q4[f"{prefix}.gate_proj.weight"][1]
            s = torch.stack([torch.from_numpy(q).reshape(nh, hd, -1), torch.from_numpy(g).reshape(nh, hd, -1)], 1).reshape(nh * 2 * hd, -1)
        else:
            page_name = {"in_proj_qkv": "qkv_proj", "in_proj_z": "z_proj"}.get(last, last)
            if f"{prefix}.{page_name}.weight" not in q4:
                continue
            s = torch.from_numpy(q4[f"{prefix}.{page_name}.weight"][1])
        qm = Quant(mod, s.to(DEV))
        parent = pm.get_submodule(prefix)
        setattr(parent, last, qm)
        quants[name] = qm
    params = [q.weight for q in quants.values()]
    print(f"{len(quants)} matrices train through their rounding, {sum(p.numel() for p in params) / 1e6:.0f}M weights", flush=True)
    om = ref.original_model(model_id, len(tok))
    for p in om.parameters():
        p.requires_grad_(False)
    # Training text: teacher conversations from the training halves, after the ones GPTQ calibrated on.
    convs = ref.conversations(tok, "train", per, limit)
    convs = [(ids, s) for ids, s in convs if all(i in to_page for i in ids)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 20) * max(0.0, 1 - i / steps))
    rng = np.random.default_rng(0)
    t0, smooth = time.time(), None
    pm.train()
    for step in range(steps):
        ids, s = convs[rng.integers(len(convs))]
        with torch.no_grad():
            lo = torch.log_softmax(om(input_ids=ref.ids_t(ids)).logits[0, s - 1 : -1].float()[:, keep_t], -1)
        lp = torch.log_softmax(pm(input_ids=ref.ids_t([to_page[i] for i in ids])).logits[0, s - 1 : -1].float(), -1)
        loss = (lo.exp() * (lo - lp)).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        smooth = loss.item() if smooth is None else 0.95 * smooth + 0.05 * loss.item()
        if (step + 1) % 20 == 0:
            print(f"step {step + 1}: KL {smooth:.4f} ({time.time() - t0:.0f} s)", flush=True)
    pm.eval()
    # The healed codes, in gptq's format (the page's names; q_proj's rows split back into queries and gate).
    out = {}
    with torch.no_grad():
        for name, qm in quants.items():
            prefix, last = name.rsplit(".", 1)
            w = qm.rounded().cpu()
            sc = qm.scale[:, ::32].cpu()
            codes = (torch.round(w / sc.repeat_interleave(32, 1)) + 8).to(torch.uint8)
            if last == "q_proj":
                cols = codes.shape[1]
                ch, sh = codes.reshape(nh, 2, hd, cols), sc.reshape(nh, 2, hd, -1)
                for j, pg in enumerate(["q_proj", "gate_proj"]):
                    out[f"{prefix}.{pg}.weight"] = ch[:, j].reshape(nh * hd, cols).contiguous()
                    out[f"{prefix}.{pg}.weight.scale"] = sh[:, j].reshape(nh * hd, -1).half().contiguous()
                continue
            pg = {"in_proj_qkv": "qkv_proj", "in_proj_z": "z_proj"}.get(last, last)
            out[f"{prefix}.{pg}.weight"] = codes.contiguous()
            out[f"{prefix}.{pg}.weight.scale"] = sc.half().contiguous()
    save_file(out, out_path)
    print(f"wrote {len(out) // 2} healed matrices to {out_path}", flush=True)
    del om, pm
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    return eval_rounded(model_id, page_path, out_path, f"healed {steps} steps at lr {lr}")


class Lora(torch.nn.Module):
    """A frozen linear layer with a low-rank update beside it, as the page adds a package: W x + scale * B (A x)."""

    def __init__(self, lin, rank, scale=2.0):
        super().__init__()
        self.lin, self.scale = lin, scale
        self.a = torch.nn.Parameter(torch.randn(rank, lin.in_features, device=lin.weight.device) / lin.in_features**0.5)
        self.b = torch.nn.Parameter(torch.zeros(lin.out_features, rank, device=lin.weight.device))
        self.on = True

    def forward(self, x):
        y = self.lin(x)
        return y + self.scale * ((x.to(self.a.dtype) @ self.a.T) @ self.b.T).to(y.dtype) if self.on else y


def recover(model_id, page_path, out_path, rank=2, steps=3000, lr=1e-4, per=400, limit=512):
    """A package that is always on and only undoes the 4-bit rounding (Edge0's "recovery LoRA", 2026-11-13): rank
    `rank` on every layer matrix of the page's frozen 4-bit model, trained to give the original model's next-token
    distributions on the teacher's conversations. Reports the KL from the original on held-out conversations with
    and without it. (`heal`, which moved the 4-bit weights themselves, got 0.0597 -> 0.0540.)"""
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    rank, steps, lr, per, limit = int(rank), int(steps), float(lr), int(per), int(limit)
    tok = AutoTokenizer.from_pretrained(model_id)
    meta, page, _ = read_page_raw(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    keep_t = torch.from_numpy(keep).to(DEV)
    pm = ref.build(model_id, vocab, ref.page_state(meta, page))
    del page
    for q in pm.parameters():
        q.requires_grad_(False)
    loras = {}
    for name, mod in list(pm.named_modules()):
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers."):
            prefix, last = name.rsplit(".", 1)
            loras[name] = Lora(mod, rank)
            setattr(pm.get_submodule(prefix), last, loras[name])
    params = [q for l in loras.values() for q in (l.a, l.b)]
    count = sum(q.numel() for q in params)
    print(f"rank {rank} beside {len(loras)} matrices: {count / 1e6:.2f}M weights, about {count / 2 / 1e6:.2f} MB at 4 bits", flush=True)
    om = ref.original_model(model_id, len(tok))
    for q in om.parameters():
        q.requires_grad_(False)

    def teacher(ids, s):
        return torch.log_softmax(om(input_ids=ref.ids_t(ids)).logits[0, s - 1 : -1].float()[:, keep_t], -1)

    def student(ids, s):
        return torch.log_softmax(pm(input_ids=ref.ids_t([to_page[i] for i in ids])).logits[0, s - 1 : -1].float(), -1)

    held = [c for c in ref.conversations(tok, "eval", 10, 400) if all(i in to_page for i in c[0])]

    def measure(on, label):
        for l in loras.values():
            l.on = on
        kl, same, n = 0.0, 0, 0
        with torch.no_grad():
            for ids, s in held:
                lo, lp = teacher(ids, s), student(ids, s)
                kl += (lo.exp() * (lo - lp)).sum().item()
                same += (lo.argmax(-1) == lp.argmax(-1)).sum().item()
                n += lo.shape[0]
        for l in loras.values():
            l.on = True
        print(f"{label}: on {n} assistant tokens of {len(held)} held-out conversations, KL from the original {kl / n:.4f}, the same likeliest token {same / n:.1%}", flush=True)
        return kl / n, same / n

    before = measure(False, "the 4-bit model")
    convs = [(ids, s) for ids, s in ref.conversations(tok, "train", per, limit) if all(i in to_page for i in ids) and len(ids) > s + 1]
    print(f"{len(convs)} training conversations", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 50) * max(0.0, 1 - i / steps))
    rng = np.random.default_rng(0)
    t0, smooth, curve = time.time(), None, []
    for step in range(steps):
        ids, s = convs[rng.integers(len(convs))]
        with torch.no_grad():
            lo = teacher(ids, s)
        loss = (lo.exp() * (lo - student(ids, s))).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        smooth = loss.item() if smooth is None else 0.98 * smooth + 0.02 * loss.item()
        if (step + 1) % 200 == 0:
            print(f"step {step + 1}: KL {smooth:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if (step + 1) % max(1, steps // 4) == 0 and step + 1 < steps:
            curve.append((step + 1, measure(True, f"with the recovery package at step {step + 1}")[0]))
    after = measure(True, "with the recovery package")
    save_file({f"{name}.{k}": getattr(l, k).detach().cpu().contiguous() for name, l in loras.items() for k in ("a", "b")}, out_path)
    return {"rank": rank, "steps": steps, "weights": count, "kl_before": before[0], "kl": after[0], "top1_before": before[1], "top1": after[1], "curve": curve, "seconds": time.time() - t0}


class SmoothSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x < 0, -1.0, 1.0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * 100 * (1 - torch.tanh(100 * x) ** 2)


def rank_one(m):
    u, s, vt = torch.svd_lowrank(m, q=1)
    return (u[:, 0] * s[0].sqrt()).abs(), (vt[:, 0] * s[0].sqrt()).abs()


def littlebit_path(w, r, itq, iters=50):
    """One LittleBit path for w [out, in]: latents U [out, r] and V [in, r], scales h [out], l [r], g [in]."""
    u, s, vt = torch.linalg.svd(w, full_matrices=False)
    U, V = u[:, :r] * s[:r].sqrt(), vt[:r].T * s[:r].sqrt()
    if itq:
        z = torch.cat([U, V])
        rot = torch.linalg.qr(torch.randn(r, r, device=w.device))[0]
        for _ in range(iters):
            p, _, qt = torch.linalg.svd(torch.sign(z @ rot).T @ z)
            rot = qt.T @ p.T
        U, V = U @ rot, V @ rot
    h, lu = rank_one(U.abs())
    g, lv = rank_one(V.abs())
    return U, V, h, lu * lv, g


class LittleBit(torch.nn.Module):
    """A linear layer as LittleBit stores it: two paths of diag(h) sign(U) diag(l) sign(V)ᵀ diag(g), the second
    started from what the first leaves of the weight."""

    def __init__(self, lin, bits, itq):
        super().__init__()
        w = lin.weight.detach().float()
        a, b = w.shape
        r = int((bits * a * b - 32 * (a + b)) // (2 * (a + b + 16)))
        self.rank = max(8, min(r // 8 * 8, a, b))
        self.bits = (2 * self.rank * (a + b + 16) + 32 * (a + b)) / (a * b)
        self.paths = torch.nn.ParameterList()
        rest = w
        for _ in range(2):
            path = littlebit_path(rest, self.rank, itq)
            self.paths.extend(torch.nn.Parameter(t.contiguous()) for t in path)
            rest = w - self.weight().detach()
        self.error = (rest.norm() / w.norm()).item()

    def weight(self):
        out = 0
        for i in range(0, len(self.paths), 5):
            U, V, h, l, g = self.paths[i : i + 5]
            out = out + (h[:, None] * SmoothSign.apply(U) * l) @ (SmoothSign.apply(V).T * g)
        return out

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight().to(x.dtype))


def littlebit(model_id, page_path, bits, itq=1, steps=0, lr=4e-5, per=400, limit=512):
    from transformers import AutoTokenizer

    bits, itq, steps, lr, per = float(bits), int(itq), int(steps), float(lr), int(per)
    tok = AutoTokenizer.from_pretrained(model_id)
    meta, page, q4 = read_page_raw(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    keep_t = torch.from_numpy(keep).to(DEV)
    # The original's weights everywhere but the embedding, which stays the page's (its own rounding isn't in question).
    sd = ref.original(model_id)
    sd["model.embed_tokens.weight"] = torch.from_numpy(page["model.embed_tokens.weight"])
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    pm = ref.build(model_id, vocab, sd)
    del page, sd
    for p in pm.parameters():
        p.requires_grad_(False)
    mods, was, now, t0 = {}, 0, 0, time.time()
    for name, mod in list(pm.named_modules()):
        if not (isinstance(mod, torch.nn.Linear) and name.startswith("model.layers.")):
            continue
        prefix, last = name.rsplit(".", 1)
        page_name = {"in_proj_qkv": "qkv_proj", "in_proj_z": "z_proj"}.get(last, last)
        if f"{prefix}.{page_name}.weight" not in q4:
            continue
        lb = LittleBit(mod, bits, itq)
        setattr(pm.get_submodule(prefix), last, lb)
        mods[name] = lb
        n = mod.weight.numel()
        was, now = was + n * 4.25, now + n * lb.bits
    err = float(np.mean([m.error for m in mods.values()]))
    label = f"LittleBit{'-2' if itq else ''} at {bits:g} bits"
    print(f"{len(mods)} matrices in {time.time() - t0:.0f} s: {was / 8e6:.0f} MB at 4 bits with scales -> {now / 8e6:.0f} MB "
          f"({now / (was / 4.25):.2f} bits a weight), {err:.3f} of a matrix's norm lost on average", flush=True)
    pm.eval()
    r = {"start": evaluate_state(model_id, meta, None, f"{label}, untrained", pm=pm), "error": err, "mb": now / 8e6}
    if not steps:
        return r
    om = ref.original_model(model_id, len(tok))
    for p in om.parameters():
        p.requires_grad_(False)
    convs = [(ids, s) for ids, s in ref.conversations(tok, "train", per, limit) if all(i in to_page for i in ids)]
    params = [p for m in mods.values() for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / (0.02 * steps)) * 0.5 * (1 + np.cos(np.pi * i / steps)))
    rng = np.random.default_rng(0)
    t0, smooth = time.time(), None
    for step in range(steps):
        ids, s = convs[rng.integers(len(convs))]
        with torch.no_grad():
            o = om(input_ids=ref.ids_t(ids), output_hidden_states=True)
            lo = torch.log_softmax(o.logits[0].float()[:, keep_t], -1)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            q = pm(input_ids=ref.ids_t([to_page[i] for i in ids]), output_hidden_states=True)
        lp = torch.log_softmax(q.logits[0].float(), -1)
        kl = (lo.exp() * (lo - lp)).sum(-1).mean()
        hid = sum(torch.nn.functional.mse_loss(x.float(), y.float()) for x, y in zip(q.hidden_states[1:], o.hidden_states[1:]))
        (kl + 10 * hid).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        smooth = kl.item() if smooth is None else 0.98 * smooth + 0.02 * kl.item()
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}: KL {smooth:.4f}, hidden {hid.item():.4f} ({time.time() - t0:.0f} s)", flush=True)
    del om
    pm.eval()
    r["trained"] = evaluate_state(model_id, meta, None, f"{label}, {steps} steps at lr {lr:g}", pm=pm)
    return r


def entropy(k):
    _, c = torch.unique(k, return_counts=True)
    p = c.double() / c.sum()
    return float(-(p * p.log2()).sum())


def cq_round(w, u, col, row, c, feedback=True, block=128, clip=None):
    """w [out, in] as integers times c · rms(w) · row · col, each column's error passed on to the columns after it
    through u = cholesky(H⁻¹). Returns the stored values and the integers' entropy."""
    w = w.clone()
    base = c * float(w.pow(2).mean().sqrt())
    if not feedback:
        st = base * row[:, None] * col[None, :]
        k = torch.round(w / st)
        if clip:
            k.clamp_(-clip, clip)
        return k * st, entropy(k.long()), k
    n = w.shape[1]
    K, Q = torch.empty_like(w), torch.empty_like(w)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        wb, E = w[:, i1:i2].clone(), torch.empty_like(w[:, i1:i2])
        for j in range(i2 - i1):
            st = (base * col[i1 + j]) * row
            kk = torch.round(wb[:, j] / st)
            if clip:
                kk.clamp_(-clip, clip)
            K[:, i1 + j], Q[:, i1 + j] = kk, kk * st
            e = (wb[:, j] - kk * st) / u[i1 + j, i1 + j]
            E[:, j] = e
            wb[:, j + 1 :] -= e[:, None] * u[i1 + j, i1 + j + 1 : i2][None, :]
        w[:, i2:] -= E @ u[i1:i2, i2:]
    return Q, entropy(K.long()), K


def vq_book(k, g, size):
    """The `size` commonest groups of `g` integers along k's rows, as [size, g] (zeros where k has fewer)."""
    n, d = k.shape
    t = (k[:, : d // g * g].clamp(-127, 127).long() + 128).view(n, -1, g)
    key = torch.zeros(t.shape[:2], dtype=torch.long, device=k.device)
    for i in range(g):
        key = key * 256 + t[:, :, i]
    u, c = torch.unique(key, return_counts=True)
    u = u[c.argsort(descending=True)[:size]]
    book = torch.zeros(size, g, device=k.device)
    for i in reversed(range(g)):
        book[: len(u), i] = (u % 256 - 128).float()
        u = u // 256
    return book


def vq_nearest(t, book, chunk=16384):
    """Each row of t [m, r] as the nearest of the book's entries (their first r values)."""
    b = book[:, : t.shape[1]]
    out = torch.empty_like(t)
    for i in range(0, len(t), chunk):
        out[i : i + chunk] = b[torch.cdist(t[i : i + chunk], b).argmin(1)]
    return out


def vq_round(w, u, col, row, c, g, book, block=120):
    """cq_round with every `g` integers along a row one of the book's groups (a code of fixed size for a fixed
    number of weights): a group is chosen whole, the nearest to what the errors so far ask of it."""
    w = w.clone()
    base = c * float(w.pow(2).mean().sqrt())
    n = w.shape[1]
    K, Q = torch.empty_like(w), torch.empty_like(w)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        wb, E = w[:, i1:i2].clone(), torch.empty_like(w[:, i1:i2])
        for j in range(0, i2 - i1, g):
            r = min(g, i2 - i1 - j)
            st = base * row[:, None] * col[i1 + j : i1 + j + r][None, :]
            kk = vq_nearest(wb[:, j : j + r] / st, book)
            K[:, i1 + j : i1 + j + r], Q[:, i1 + j : i1 + j + r] = kk, kk * st
            for t in range(r):
                e = (wb[:, j + t] - kk[:, t] * st[:, t]) / u[i1 + j + t, i1 + j + t]
                E[:, j + t] = e
                wb[:, j + t + 1 :] -= e[:, None] * u[i1 + j + t, i1 + j + t + 1 : i2][None, :]
        w[:, i2:] -= E @ u[i1:i2, i2:]
    return Q, K


def vq_index(t, book, chunk=16384):
    out = torch.empty(len(t), dtype=torch.int32, device=t.device)
    b = book[:, : t.shape[1]]
    for i in range(0, len(t), chunk):
        out[i : i + chunk] = torch.cdist(t[i : i + chunk], b).argmin(1)
    return out


def vq_kmeans(v, size, iters=12, sample=1 << 20):
    """A book of `size` groups fitted to the rows of v [m, g] (Lloyd's k-means on a sample): where the groups are
    dense the entries are close together and where they are rare far apart, so every code is used about as often
    as any other and codes of one size waste nothing."""
    if len(v) > sample:
        v = v[torch.randperm(len(v), device=v.device)[:sample]]
    book = v[torch.randperm(len(v), device=v.device)[:size]].clone()
    for _ in range(iters):
        idx = vq_index(v, book).long()
        s = torch.zeros_like(book).index_add_(0, idx, v)
        c = torch.zeros(size, device=v.device).index_add_(0, idx, torch.ones(len(v), device=v.device))
        book = torch.where(c[:, None] > 0, s / c[:, None].clamp(min=1), v[torch.randint(len(v), (size,), device=v.device)])
    return book


class Booked(torch.nn.Module):
    """A linear layer whose weight is book[code] x row x col, a code of fixed size for every `g` weights along a
    row: the codes stay, the book and the row steps train."""

    def __init__(self, idx, book, row, col, g, d):
        super().__init__()
        self.book = torch.nn.Parameter(book.clone())
        self.gain = torch.nn.Parameter(torch.ones_like(row))
        self.idx, self.row, self.col, self.g, self.d = idx, row, col, g, d

    def weight_now(self):
        w = self.book[self.idx.long().view(-1)].view(len(self.row), -1)[:, : self.d]
        return w * (self.row * self.gain)[:, None] * self.col[None, :]

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight_now())


class Coded(torch.nn.Module):
    """Stepped, with every `g` integers along a row one of the book's groups: a group whose rounding moved is given
    the nearest of the book's again."""

    def __init__(self, q, row, col, g, book, k):
        super().__init__()
        self.weight = torch.nn.Parameter(q)
        self.row, self.col, self.g, self.book = row, col, g, book
        self.raw, self.k = k.to(torch.int8), k.to(torch.int8)

    def integers(self):
        g, (n, d) = self.g, self.weight.shape
        full = d // g * g
        with torch.no_grad():
            raw = torch.round(self.weight / self.row[:, None] / self.col[None, :]).clamp(-127, 127).to(torch.int8)
            moved = (raw[:, :full] != self.raw[:, :full]).view(n, -1, g).any(2).nonzero()
            if len(moved):
                k = self.k[:, :full].view(n, -1, g)
                k[moved[:, 0], moved[:, 1]] = vq_nearest(raw[:, :full].view(n, -1, g)[moved[:, 0], moved[:, 1]].float(), self.book).to(torch.int8)
            if full < d:
                self.k[:, full:] = vq_nearest(raw[:, full:].float(), self.book).to(torch.int8)
            self.raw = raw
        return self.k.float()

    def forward(self, x):
        w = self.weight
        q = self.integers() * self.row[:, None] * self.col[None, :]
        return torch.nn.functional.linear(x, w + (q - w).detach())


class Stepped(torch.nn.Module):
    """A linear layer whose weight is rounded to whole numbers of its steps (row x col) on the way, training
    straight through the rounding."""

    def __init__(self, q, row, col, clip=None):
        super().__init__()
        self.weight = torch.nn.Parameter(q)
        self.row, self.col, self.clip = row, col, clip

    def integers(self):
        k = torch.round(self.weight / self.row[:, None] / self.col[None, :])
        return k if self.clip is None or (not torch.is_tensor(self.clip) and not self.clip) else torch.clamp(k, -self.clip, self.clip) if torch.is_tensor(self.clip) else k.clamp(-self.clip, self.clip)

    def forward(self, x):
        w = self.weight
        q = self.integers() * self.row[:, None] * self.col[None, :]
        return torch.nn.functional.linear(x, w + (q - w).detach())


class Noisy(torch.nn.Module):
    """A linear layer with fresh uniform noise on its weight at the level exp(a) of its rms, shaped by row and column."""

    def __init__(self, lin, row, col, a):
        super().__init__()
        self.lin, self.row, self.col = lin, row, col
        self.rms = float(lin.weight.pow(2).mean().sqrt())
        self.a = torch.nn.Parameter(torch.tensor(a, device=lin.weight.device))
        self.m = (lin.weight.pow(2).mean(1).sqrt() / self.rms).log()[:, None] - row.log()[:, None] - col.log()[None, :]

    def forward(self, x):
        w = self.lin.weight
        n = (self.a.exp() * self.rms * 12**0.5) * self.row[:, None] * self.col[None, :] * (torch.rand_like(w) - 0.5)
        return torch.nn.functional.linear(x, w + n)


def cq(model_id, page_path, targets="3.0", steps=0, heal_steps=0, heal_lr=2e-5):
    from transformers import AutoTokenizer

    targets, steps, heal_steps, heal_lr = [float(t) for t in targets.split(",")], int(steps), int(heal_steps), float(heal_lr)
    assert not heal_steps or (steps and len(targets) == 1)
    keep_t = torch.from_numpy(read_page_raw(page_path)[0]["original_ids"]).to(DEV) if heal_steps else None
    tok = AutoTokenizer.from_pretrained(model_id)
    meta, page, q4 = read_page_raw(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    sd = ref.original(model_id)
    sd["model.embed_tokens.weight"] = torch.from_numpy(page["model.embed_tokens.weight"])
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    pm = ref.build(model_id, vocab, sd)
    del page, sd
    for p in pm.parameters():
        p.requires_grad_(False)
    mods = {}
    for name, mod in pm.named_modules():
        prefix, last = name.rsplit(".", 1) if "." in name else ("", name)
        page_name = {"in_proj_qkv": "qkv_proj", "in_proj_z": "z_proj"}.get(last, last)
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers.") and f"{prefix}.{page_name}.weight" in q4:
            mods[name] = mod
    W0 = {n: m.weight.detach().clone() for n, m in mods.items()}
    NW = sum(w.numel() for w in W0.values())
    convs = [[to_page[i] for i in ids] for ids, _ in ref.conversations(tok, "train", 26, 512) if all(i in to_page for i in ids)]
    t0 = time.time()
    H = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, n=n: H.__setitem__(n, H.get(n, 0) + (lambda x: x.T @ x)(inp[0].detach().reshape(-1, inp[0].shape[-1]).double()))) for n, m in mods.items()]
    with torch.no_grad():
        for ids in convs:
            pm(input_ids=ref.ids_t(ids))
    for h in hooks:
        h.remove()
    U, COL = {}, {}
    for n in list(H):
        h = H.pop(n)
        h = h + 0.01 * h.diag().mean() * torch.eye(len(h), dtype=torch.float64, device=DEV)
        U[n] = torch.linalg.cholesky(torch.linalg.inv(h), upper=True).float()
        d = U[n].diag()
        COL[n] = d / d.log().mean().exp()
    for m in mods.values():
        m.weight.requires_grad_(True)
    F2 = {n: torch.zeros_like(w) for n, w in W0.items()}
    for ids in convs[:96]:
        x = ref.ids_t(ids)
        lg = pm(input_ids=x).logits[0].float()
        torch.nn.functional.cross_entropy(lg[:-1], x[0, 1:], reduction="sum").backward()
        for n, m in mods.items():
            F2[n] += m.weight.grad**2
            m.weight.grad = None
    ROW = {}
    for n, m in mods.items():
        m.weight.requires_grad_(False)
        lf = (F2.pop(n) + 1e-30).log()
        ROW[n] = torch.exp(-(lf.mean(1) - lf.mean()) / 2).clamp(0.25, 4.0)
    print(f"{len(mods)} matrices, {NW / 1e6:.0f}M weights: input and row statistics from {len(convs)} and 96 conversations in {time.time() - t0:.0f} s", flush=True)

    def side(n):
        return 8 * sum(W0[n].shape) / W0[n].numel()

    # Q35_CQ_LEVELS=3: every integer kept within ±3 (a fixed 3 bits; 7: 4 bits, 1: 2 bits), each matrix's step the one
    # that loses least, and the bits counted as stored, not by entropy.
    LEVELS = int(os.environ.get("Q35_CQ_LEVELS", 0))
    # Q35_CQ_CLIP=127: integers kept within int8 (the GPU holds them unpacked as int8), still counted by entropy.
    CLIP = int(os.environ.get("Q35_CQ_CLIP", 0))
    fixed_bits = float(np.ceil(np.log2(2 * LEVELS + 1))) if LEVELS else 0

    # Q35_CQ_VQ=12: for healing, every matrix as codes of 12 bits, each for a fixed 2, 3, 4 or 6 of its integers
    # (6, 4, 3 or 2 bits a weight, the nearest to the matrix's learnt bits) out of a book of its 4,096 commonest
    # groups; its step the one of a few coarser ones that loses least.
    VQ = int(os.environ.get("Q35_CQ_VQ", 0))
    VQG = [int(x) for x in os.environ.get("Q35_CQ_VQG", "2,3,4,6").split(",")]
    # Q35_CQ_KMEANS=1: the books fitted by k-means to the weights (every code about as likely as another), and
    # healing trains the books and the row steps with the codes fixed.
    KMEANS = os.environ.get("Q35_CQ_KMEANS") == "1"
    books = {}

    def rounded(target, label, save=None, stepped=None):
        t1, tot, kept = time.time(), 0.0, {}
        for n, m in mods.items():
            tg = (target[n] if isinstance(target, dict) else target) - side(n)
            c = 4.13 * 2.0**-tg
            if VQ and stepped is not None:
                g = min(VQG, key=lambda g: abs(VQ / g - tg))
                if KMEANS:
                    # Books fitted to the weights themselves (in units of their steps), no rounding first.
                    rs = c * float(W0[n].pow(2).mean().sqrt()) * ROW[n]
                    t = W0[n] / rs[:, None] / COL[n][None, :]
                    full = t.shape[1] // g * g
                    book = vq_kmeans(t[:, :full].reshape(-1, g), 2**VQ)
                    q, k = vq_round(W0[n], U[n], COL[n], ROW[n], c, g, book)
                    pad = torch.nn.functional.pad(k, (0, (-k.shape[1]) % g))
                    idx = vq_index(pad.view(-1, g), book).view(k.shape[0], -1)
                    books[n] = (idx, book, rs, COL[n], g, k.shape[1])
                    m.weight.copy_(q)
                    stepped[n] = (q.clone(), rs)
                    tot += (VQ / g + 16 * book.numel() / W0[n].numel() + side(n)) * W0[n].numel()
                    vq_said.append((n, g, 0.0, 1.0))
                    continue
                rows = torch.randperm(W0[n].shape[0], device=DEV)[:256]
                best = None
                for under in (0.0, 0.2, 0.4, 0.6):
                    cc = 4.13 * 2.0 ** -(VQ / g - under)
                    for it in range(3):
                        _, bits, k = cq_round(W0[n], None, COL[n], ROW[n], cc, feedback=False)
                        cc *= 2.0 ** (bits - (VQ / g - under))
                    _, _, k = cq_round(W0[n], None, COL[n], ROW[n], cc, feedback=False)
                    book = vq_book(k, g, 2**VQ)
                    t = (W0[n][rows] / (cc * float(W0[n].pow(2).mean().sqrt()) * ROW[n][rows, None] * COL[n][None, :]))
                    t = t[:, : t.shape[1] // g * g].reshape(-1, g)
                    err = cc * cc * float((t - vq_nearest(t, book)).pow(2).mean())
                    if best is None or err < best[0]:
                        best = (err, cc, under)
                c = best[1]
                _, _, k = cq_round(W0[n], U[n], COL[n], ROW[n], c)
                book = vq_book(k, g, 2**VQ)
                fits = float((vq_nearest(k[:, : k.shape[1] // g * g].reshape(-1, g), book) == k[:, : k.shape[1] // g * g].reshape(-1, g)).all(1).float().mean())
                q, k = vq_round(W0[n], U[n], COL[n], ROW[n], c, g, book)
                bits = VQ / g + 8 * book.numel() / W0[n].numel()
                books[n] = (g, book, k)
                m.weight.copy_(q)
                stepped[n] = (q.clone(), c * float(W0[n].pow(2).mean().sqrt()) * ROW[n])
                tot += (bits + side(n)) * W0[n].numel()
                vq_said.append((n, g, best[2], fits))
                continue
            if LEVELS:
                shape = ROW[n][:, None] * COL[n][None, :]
                cands = [4.13 * 2.0**-t for t in np.linspace(1.0, 5.0, 17)]
                errs = [float((((cq_round(W0[n], None, COL[n], ROW[n], cc, feedback=False, clip=LEVELS)[0] - W0[n]) / shape) ** 2).sum()) for cc in cands]
                c = cands[int(np.argmin(errs))]
                q, _, k = cq_round(W0[n], U[n], COL[n], ROW[n], c, clip=LEVELS)
                bits = fixed_bits
            for it in range(0 if LEVELS else 3):
                q, bits, k = cq_round(W0[n], U[n], COL[n], ROW[n], c, clip=CLIP)
                if abs(bits - tg) < 0.03 or it == 2:
                    break
                c *= 2.0 ** (bits - tg)
            m.weight.copy_(q)
            if stepped is not None:
                stepped[n] = (q.clone(), c * float(W0[n].pow(2).mean().sqrt()) * ROW[n])
            if save:
                assert float(k.abs().max()) < 32768
                kept[n + ".k"] = k.to(torch.int16).cpu()
                kept[n + ".row"] = (c * float(W0[n].pow(2).mean().sqrt()) * ROW[n]).float().cpu()
                kept[n + ".col"] = COL[n].float().cpu()
            tot += (bits + side(n)) * W0[n].numel()
        label = f"{label}: {tot / NW:.3f} bits a weight ({tot / 8e6:.0f} MB)"
        print(f"rounded in {time.time() - t1:.0f} s", flush=True)
        if save:
            from safetensors.torch import save_file

            save_file(kept, save)
            print(f"wrote the integers and steps to {save}", flush=True)
            del kept
        r = evaluate_state(model_id, meta, None, label, pm=pm)
        r["bits"] = tot / NW
        for n, m in mods.items():
            m.weight.copy_(W0[n])
        return r

    vq_said = []
    out = {"equal": [rounded(t, f"continuous, equal bits, target {t:g}") for t in targets if not VQ]}
    if not steps:
        return out
    out["learned"] = []
    train = convs[96:]
    for target in targets:
        noisy = {}
        for n, m in mods.items():
            prefix, last = n.rsplit(".", 1)
            noisy[n] = Noisy(m, ROW[n], COL[n], -(target - 0.254) * np.log(2))
            setattr(pm.get_submodule(prefix), last, noisy[n])
        A = [z.a for z in noisy.values()]
        opt = torch.optim.Adam(A, lr=0.05, betas=(0.9, 0.99))
        rng, beta, t1 = np.random.default_rng(0), None, time.time()
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = 0.05 * (0.5 + 0.5 * np.cos(np.pi * step / steps)) + 0.002
            kls = 0.0
            for _ in range(2):
                x = ref.ids_t(train[rng.integers(len(train))])
                with torch.no_grad():
                    saved = {n: z.a.data.clone() for n, z in noisy.items()}
                    for z in noisy.values():
                        z.a.data.fill_(-30.0)
                    lo = torch.log_softmax(pm(input_ids=x).logits[0].float(), -1)
                    for n, z in noisy.items():
                        z.a.data.copy_(saved[n])
                lp = torch.log_softmax(pm(input_ids=x).logits[0].float(), -1)
                kl = (lo.exp() * (lo - lp)).sum(-1).mean() / 2
                kl.backward()
                kls += kl.item()
            with torch.no_grad():
                rate, cnt, gsum, na = 0.0, 0.0, 0.0, {}
                for n, z in noisy.items():
                    M = z.m - z.a
                    act = M > 0
                    rate += float(M[act].sum())
                    na[n] = float(act.sum())
                    cnt += na[n]
                    gsum += float(z.a.grad)
                bits = rate / NW / np.log(2) + 0.254
                beta = max(gsum / cnt, 1e-12) if beta is None else beta * float(np.exp(0.03 * (bits - target)))
                for n, z in noisy.items():
                    z.a.grad -= beta * na[n]
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for a in A:
                    a.clamp_(-8, 2)
            if step % 50 == 0 or step == steps - 1:
                print(f"step {step}: KL {kls:.4f}, the noise's rate {bits:.3f} bits a weight, beta {beta:.3g} ({time.time() - t1:.0f} s)", flush=True)
        level = {n: float(z.a) for n, z in noisy.items()}
        for n, m in mods.items():
            prefix, last = n.rsplit(".", 1)
            setattr(pm.get_submodule(prefix), last, m)
        delta = 0.0
        for _ in range(8):
            per = {n: cq_round(W0[n], None, COL[n], ROW[n], 12**0.5 * np.exp(level[n]) * 2.0**delta, feedback=False)[1] + side(n) for n in mods}
            mean = sum(per[n] * W0[n].numel() for n in mods) / NW
            if abs(mean - target) < 0.005:
                break
            delta += mean - target
        kinds = {}
        for n, b in per.items():
            kinds.setdefault(n.rsplit(".", 1)[1], []).append(b)
        print("bits by kind: " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in sorted(kinds.items(), key=lambda kv: np.mean(kv[1]))), flush=True)
        keep = os.environ.get("Q35_CQ_SAVE")
        r = rounded(per, f"continuous, learnt bits, target {target:g}", keep and f"{keep}/cq-{target:g}.safetensors")
        r["by_kind"] = {k: float(np.mean(v)) for k, v in kinds.items()}
        out["learned"].append(r)
        if not heal_steps:
            continue
        held = {}
        rounded(per, f"continuous, learnt bits, target {target:g}, again", stepped=held)
        sides, numel = {n: side(n) for n in mods}, {n: W0[n].numel() for n in mods}
        del U
        W0.clear()
        mods2, row_bits, cut = {}, {}, [0.0]
        ROWS = [int(x) for x in os.environ.get("Q35_CQ_ROWS", "").split(",") if x]
        ROWPEN = float(os.environ.get("Q35_CQ_ROWPEN", 32))
        for n, m in mods.items():
            prefix, last = n.rsplit(".", 1)
            q, rowstep = held.pop(n)
            lim = LEVELS or CLIP
            if ROWS:
                # A fixed width a row, the cheapest of ROWS counting ROWPEN bits for each integer it would cut.
                ka = torch.round(q / rowstep[:, None] / COL[n][None, :]).abs()
                cost = torch.stack([w * ka.shape[1] + ROWPEN * (ka > 2 ** (w - 1) - 1).sum(1) for w in ROWS])
                wide = torch.tensor(ROWS, device=q.device)[cost.argmin(0)]
                lim = (2.0 ** (wide - 1) - 1)[:, None]
                row_bits[n] = float(wide.float().mean())
                cut[0] += float((ka > lim).sum())
                del ka, cost
            mods2[n] = Booked(*books.pop(n)) if KMEANS else Coded(q, rowstep, COL[n], *books.pop(n)) if VQ else Stepped(q, rowstep, COL[n], lim)
            setattr(pm.get_submodule(prefix), last, mods2[n])
            m.weight = None
        torch.cuda.empty_cache()
        if ROWS:
            print(f"rows of {ROWS} bits: {sum(row_bits[n] * numel[n] for n in mods2) / NW:.3f} bits a weight held, {100 * cut[0] / NW:.2f}% of the integers cut", flush=True)
        om = ref.original_model(model_id, len(tok)).to(torch.bfloat16)
        for p in om.parameters():
            p.requires_grad_(False)
        # (Q35_CQ_HEAL_PER: conversations a domain to heal on; 400 was short of text at 3,000 steps.)
        text = [(ids, s) for ids, s in ref.conversations(tok, "train", int(os.environ.get("Q35_CQ_HEAL_PER", 400)), 512) if all(i in to_page for i in ids)]
        print(f"healing on {len(text)} conversations", flush=True)
        params = [p for m in mods2.values() for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=heal_lr, weight_decay=0.0, betas=(0.9, 0.99), foreach=False)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 50) * 0.5 * (1 + np.cos(np.pi * i / heal_steps)))
        rng, t1, smooth = np.random.default_rng(0), time.time(), None

        vq_bits = {n: VQ / m.g + (16 if KMEANS else 8) * m.book.numel() / numel[n] for n, m in mods2.items()} if VQ else {}
        if VQ:
            by = {}
            for n, g, under, fits in vq_said:
                by.setdefault(g, []).append((numel[n], under, fits))
            for g, v in sorted(by.items()):
                w = sum(x[0] for x in v)
                print(f"codes of {VQ} bits for {g} weights: {len(v)} matrices, {w / 1e6:.0f}M weights, steps {sum(x[0] * x[1] for x in v) / w:.2f} bits coarser, {100 * sum(x[0] * x[2] for x in v) / w:.1f}% of groups in the book as rounded", flush=True)

        def bits_now():
            if VQ:
                return sum((vq_bits[n] + sides[n]) * numel[n] for n in mods2) / NW
            with torch.no_grad():
                return sum(((fixed_bits if LEVELS else entropy(m.integers().long())) + sides[n]) * numel[n] for n, m in mods2.items()) / NW

        for step in range(heal_steps):
            ids, s0 = text[rng.integers(len(text))]
            with torch.no_grad():
                o = om(input_ids=ref.ids_t(ids), output_hidden_states=True)
                lo = torch.log_softmax(o.logits[0].float()[:, keep_t], -1)
            q = pm(input_ids=ref.ids_t([to_page[i] for i in ids]), output_hidden_states=True)
            lp = torch.log_softmax(q.logits[0].float(), -1)
            kl = (lo.exp() * (lo - lp)).sum(-1).mean()
            hid = sum(torch.nn.functional.mse_loss(x.float(), y.float()) for x, y in zip(q.hidden_states[1:], o.hidden_states[1:]))
            (kl + hid).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            smooth = kl.item() if smooth is None else 0.98 * smooth + 0.02 * kl.item()
            if (step + 1) % 250 == 0:
                print(f"heal step {step + 1}: KL {smooth:.4f}, hidden {hid.item():.4f}, {bits_now():.3f} bits a weight ({time.time() - t1:.0f} s)", flush=True)
        del om
        torch.cuda.empty_cache()
        bits = bits_now()
        pm.eval()
        r = evaluate_state(model_id, meta, None, f"continuous, learnt bits, target {target:g}, healed {heal_steps} steps at lr {heal_lr:g}: {bits:.3f} bits a weight ({bits * NW / 8e6:.0f} MB)", pm=pm)
        r["bits"] = bits
        out["healed"] = r
        if keep:
            from safetensors.torch import save_file

            kept = {}
            with torch.no_grad():
                for n, m in mods2.items() if not KMEANS else []:
                    kept[n + ".k"], kept[n + ".row"], kept[n + ".col"] = m.integers().to(torch.int16).cpu(), m.row.float().cpu(), m.col.float().cpu()
                    if VQ:
                        kept[n + ".book"] = m.book.to(torch.int8).cpu()
            name = f"{keep}/cq-{target:g}-healed{'-rows' + '-'.join(map(str, ROWS)) if ROWS else ''}{f'-vq{VQ}' if VQ else ''}.safetensors"
            save_file(kept, name)
            print(f"wrote the healed integers and steps to {name}", flush=True)
    return out


def cq_ref(model_id, page_path, cq_path, test_in, test_out, model_file=None):
    """The page's model with the matrices of a `cq` file (integers times row and column steps) in place of its own:
    what it costs, and chat-selftest's cases answered by it (`test_in` -> `test_out`, as qwen35_reference.py writes
    them) for the page's file made from the same integers (`dict-pack --page`)."""
    from safetensors import safe_open

    meta, page = ref.read_page(page_path)
    vocab = meta["config"]["vocab_size"]
    sd = ref.page_state(meta, page)
    with safe_open(cq_path, "pt") as f:
        for key in f.keys():
            if key.endswith(".k"):
                n = key[:-2]
                assert n + ".weight" in sd, n
                sd[n + ".weight"] = f.get_tensor(key).float() * f.get_tensor(n + ".row")[:, None] * f.get_tensor(n + ".col")[None, :]
    pm = ref.build(model_id, vocab, sd)
    del sd
    r = evaluate_state(model_id, meta, None, f"the page's model with {os.path.basename(cq_path)}", pm=pm)
    test = json.load(open(test_in))
    for c in test["cases"]:
        c["logits"] = [round(float(x), 5) for x in ref.last_logits(pm, c["ids"])]
        c["greedy"] = ref.greedy(pm, c["ids"], ref.GREEDY)
        c.pop("logits8", None)
        c.pop("greedy8", None)
    if model_file:
        test["model"] = model_file
    json.dump(test, open(test_out, "w"))
    print(f"wrote {test_out}")
    return r


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "scales8":
        r = scales8(*args[:3])
    elif cmd == "gptq3":
        return gptq3(*args[:3])
    elif cmd == "eval-rounded":
        r = eval_rounded(*args[:3])
    elif cmd == "heal":
        r = heal(*args[:5])
    elif cmd == "littlebit":
        r = littlebit(*args[:7])
    elif cmd == "cq-ref":
        r = cq_ref(*args[:6])
    elif cmd == "cq":
        r = cq(*args[:6])
    elif cmd == "recover":
        r = recover(*args[:8])
    else:
        raise SystemExit(__doc__)
    if os.environ.get("Q35_RESULTS"):
        with open(os.environ["Q35_RESULTS"], "a") as f:
            f.write(json.dumps({"cmd": cmd, "args": args, **r}) + "\n")


if __name__ == "__main__":
    main()
