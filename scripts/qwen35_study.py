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
        # (Q35_CQ_HEAL_BROAD=1: `broad`'s text, a random 512 tokens of a piece a step.)
        BROAD_ON = os.environ.get("Q35_CQ_HEAL_BROAD") == "1"
        if BROAD_ON:
            kinds = broad(tok, "train", to_page)
            page_of = torch.from_numpy(np.asarray(meta["original_ids"]))
            own_text = [(ids, 0) for ids in kinds.pop("own", [])]
            text = [(ids, 0) for v in kinds.values() for ids in v]
            if own_text:
                print(f"and on {len(own_text)} pieces of the model's own replies, a third of the steps", flush=True)
            print("healing on " + ", ".join(f"{len(v)} of {k}" for k, v in kinds.items()), flush=True)
        else:
            text = [(ids, s) for ids, s in ref.conversations(tok, "train", int(os.environ.get("Q35_CQ_HEAL_PER", 400)), 512) if all(i in to_page for i in ids)]
        print(f"healing on {len(text)} conversations", flush=True)
        params = [p for m in mods2.values() for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=heal_lr, weight_decay=0.0, betas=(0.9, 0.99), foreach=False)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 50) * 0.5 * (1 + np.cos(np.pi * i / heal_steps)))
        rng, t1, smooth = np.random.default_rng(0), time.time(), None
        # Q35_CQ_EVEN=token|data: a penalty on how unevenly an FFN's neurons contribute (|activation| x the norm of
        # the neuron's output column), within a token or over a conversation's tokens; its weight Q35_CQ_EVEN_W of
        # the first step's KL. Printed either way: the share of neurons taking part (participation ratio / n).
        EVEN, EVEN_W = os.environ.get("Q35_CQ_EVEN", ""), float(os.environ.get("Q35_CQ_EVEN_W", 0.2))
        seen, seen_o, even_l, part = [], [], [None], np.zeros(4)

        def uneven(x, w, grad=False):
            # (Every fourth token: the penalty's graph over all of them ran the card out of memory.)
            with torch.set_grad_enabled(grad):
                c = x[0, ::4].float().abs() * w.detach().float().norm(dim=0)
                u = c.mean(0)
                return c.shape[1] * (torch.linalg.vector_norm(c, dim=1) ** 2 / c.sum(1) ** 2).mean(), c.shape[1] * (u * u).sum() / u.sum() ** 2

        for n, m in mods2.items():
            if n.endswith("mlp.down_proj"):
                m.register_forward_pre_hook(lambda mod, inp: seen.append(uneven(inp[0], mod.weight, bool(EVEN))))
                om.get_submodule(n).register_forward_pre_hook(lambda mod, inp: seen_o.append(uneven(inp[0], mod.weight)))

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
            pool = own_text if BROAD_ON and own_text and rng.random() < 1 / 3 else text
            ids, s0 = pool[rng.integers(len(pool))]
            if BROAD_ON:
                at = int(rng.integers(max(1, len(ids) - 511)))
                pg = ids[at : at + 512]
                ids = page_of[pg].tolist()
            else:
                pg = [to_page[i] for i in ids]
            seen.clear(), seen_o.clear()
            with torch.no_grad():
                o = om(input_ids=ref.ids_t(ids), output_hidden_states=True)
                lo = torch.log_softmax(o.logits[0].float()[:, keep_t], -1)
            q = pm(input_ids=ref.ids_t(pg), output_hidden_states=True)
            lp = torch.log_softmax(q.logits[0].float(), -1)
            kl = (lo.exp() * (lo - lp)).sum(-1).mean()
            hid = sum(torch.nn.functional.mse_loss(x.float(), y.float()) for x, y in zip(q.hidden_states[1:], o.hidden_states[1:]))
            loss = kl + hid
            if seen:
                tk, dt = torch.stack([a for a, _ in seen]), torch.stack([b for _, b in seen])
                part += [float((1 / tk).mean()), float((1 / dt).mean()), float(np.mean([1 / float(a) for a, _ in seen_o])), float(np.mean([1 / float(b) for _, b in seen_o]))]
                if EVEN:
                    pen = (tk if EVEN == "token" else dt).mean()
                    if even_l[0] is None:
                        even_l[0] = EVEN_W * kl.item() / pen.item()
                    loss = loss + even_l[0] * pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            smooth = kl.item() if smooth is None else 0.98 * smooth + 0.02 * kl.item()
            if (step + 1) % 250 == 0:
                print(f"heal step {step + 1}: KL {smooth:.4f}, hidden {hid.item():.4f}, {bits_now():.3f} bits a weight ({time.time() - t1:.0f} s)" + (f"; neurons taking part in a token {100 * part[0] / 250:.1f}% (the original {100 * part[2] / 250:.1f}%), over a conversation {100 * part[1] / 250:.1f}% ({100 * part[3] / 250:.1f}%)" if part[0] else ""), flush=True)
                part[:] = 0
        del om
        torch.cuda.empty_cache()
        bits = bits_now()
        pm.eval()
        r = evaluate_state(model_id, meta, None, f"continuous, learnt bits, target {target:g}, healed {heal_steps} steps at lr {heal_lr:g}: {bits:.3f} bits a weight ({bits * NW / 8e6:.0f} MB)", pm=pm)
        r["bits"] = bits
        if BROAD_ON:
            r["broad"] = broad_eval(model_id, meta, pm, "healed on broad text")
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


def page_light(path):
    """A page file's metadata, its vocabulary table and the names of its 4-bit matrices, nothing else dequantized."""
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 4)[0]
    header = json.loads(data[8 : 8 + n])
    base = (8 + n + 7) // 8 * 8
    blob = {b["name"]: b for b in header["blobs"]}
    get = lambda name: data[base + blob[name]["offset"] : base + blob[name]["offset"] + blob[name]["bytes"]]
    meta = header["meta"]
    meta["original_ids"] = np.frombuffer(get("tok.original_ids"), "<u4").astype(np.int64) if "tok.original_ids" in blob else np.arange(meta["config"]["vocab_size"])
    e = blob["model.embed_tokens.weight"]
    assert e["dtype"] == "i8", e["dtype"]
    emb = np.frombuffer(get(e["name"]), "i1").reshape(e["shape"]).astype(np.float32) * np.frombuffer(get(e["name"] + ".scale"), "<f4")[:, None]
    return meta, torch.from_numpy(emb), {k for k, b in blob.items() if b["dtype"] == "q4"}


def rotated(sd, q, table):
    """The model's weights with the residual stream turned by `q` (its columns the new axes) and every norm's gain
    folded into what reads it, so the norms are plain and the model computes what it did: readers W g Q, writers
    Q' W, the table's rows turned for the input and, with the last norm's gain, for the output (no longer one)."""
    q = q.to(DEV, torch.float32)
    turn = lambda w, g=None: ((w.to(DEV, torch.float32) * g if g is not None else w.to(DEV, torch.float32)) @ q).to(w.dtype).cpu()
    gain = lambda k: 1 + sd[k].to(DEV, torch.float32)
    readers = {"linear_attn.in_proj_a": "input", "linear_attn.in_proj_b": "input", "linear_attn.in_proj_qkv": "input", "linear_attn.in_proj_z": "input",
               "self_attn.q_proj": "input", "self_attn.k_proj": "input", "self_attn.v_proj": "input", "mlp.gate_proj": "post_attention", "mlp.up_proj": "post_attention"}
    writers = ("linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight")
    for k in list(sd):
        if not k.startswith("model.layers."):
            continue
        layer, rest = k.rsplit(".", k.count(".") - 2)[0], k.split(".", 3)[3]
        if rest[:-7] in readers:
            sd[k] = turn(sd[k], gain(f"{layer}.{readers[rest[:-7]]}_layernorm.weight")[None, :])
        elif rest in writers:
            sd[k] = (q.T @ sd[k].to(DEV, torch.float32)).to(sd[k].dtype).cpu()
    sd["lm_head.weight"] = turn(table, gain("model.norm.weight")[None, :])
    sd["model.embed_tokens.weight"] = turn(table)
    for k in sd:
        if k.endswith("_layernorm.weight") or k == "model.norm.weight":
            sd[k] = torch.zeros_like(sd[k])
    return sd


def rotation(d):
    """Q35_BIG_ROT: a `cq-rot` file, `random`, or `fold` (the gains folded, nothing turned); None without it."""
    how = os.environ.get("Q35_BIG_ROT")
    if not how:
        return None
    if how == "fold":
        return torch.eye(d)
    if how == "random":
        return torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(0)))[0]
    from safetensors.torch import load_file

    return load_file(how)["q"]


def build16(model_id, vocab, sd, tie=True):
    cfg = ref.AutoConfig.from_pretrained(model_id).text_config
    cfg.vocab_size = vocab
    cfg._attn_implementation = "eager"
    # (Made at 16 bits from the start: a 4B made at 32 first is 16 GB of the card.)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(DEV):
            m = ref.Qwen3_5ForCausalLM(cfg).eval()
    finally:
        torch.set_default_dtype(torch.float32)
    if not tie:
        m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone())
    own = m.state_dict()
    assert all(v.dtype == torch.bfloat16 for v in own.values() if v.is_floating_point())
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v)
    if tie:
        m.tie_weights()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class HealLin(torch.autograd.Function):
    """Held's product, whose way back makes the weight again and hands the weight's gradient straight to the
    layer's own optimiser step, so no weight, gradient or optimiser copy outlives one matrix."""

    @staticmethod
    def forward(ctx, x, anchor, mod):
        ctx.save_for_backward(x)
        ctx.mod = mod
        return torch.nn.functional.linear(x, mod.weight(x.dtype))

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        mod = ctx.mod
        gx = gy @ mod.weight(gy.dtype) if ctx.needs_input_grad[0] else None
        mod.step(gy.reshape(-1, gy.shape[-1]).float().T @ x.reshape(-1, x.shape[-1]).float())
        return gx, None, None


class Held(torch.nn.Module):
    """A linear layer kept as its latent weight in steps at 16 bits (rounded to whole steps each time it runs).
    With `lr` set it trains straight through the rounding as it goes back: Adafactor's second moment (a row and a
    column of squared gradients), no momentum, and the 16-bit store rounded at random so small moves survive."""

    def __init__(self, k, row, col):
        super().__init__()
        self.lat, self.row, self.col = k.half(), row, col
        self.lr, self.vr, self.vc, self.seen = None, None, None, 0
        self.slr, self.sv, self.shrink = 0.0, None, 0.0
        self.anchor = torch.zeros((), device=k.device, requires_grad=True)

    def integers(self):
        return torch.round(self.lat.float()).clamp_(-127, 127)

    def weight(self, dtype):
        return (self.integers() * self.row[:, None] * self.col[None, :]).to(dtype)

    def step(self, g):
        if self.slr:
            # (The row and column steps learn too, each by its own share of the weight's gradient, as a ratio.)
            gk = g * self.integers()
            d = [(gk @ self.col.float()) * self.row.float(), (self.row.float() @ gk) * self.col.float()]
            del gk
            self.sv = [x * x for x in d] if self.sv is None else [0.99 * v + 0.01 * x * x for v, x in zip(self.sv, d)]
            fix = 1 - 0.99 ** (self.seen + 1)
            self.row = (self.row.float() * torch.exp(-self.slr * d[0] / ((self.sv[0] / fix).sqrt() + 1e-30))).to(self.row.dtype)
            self.col = (self.col.float() * torch.exp(-self.slr * d[1] / ((self.sv[1] / fix).sqrt() + 1e-30))).to(self.col.dtype)
        # (Each gradient at unit norm: a step with a large gradient would otherwise own the second moment.)
        g /= g.norm() + 1e-30
        g2 = g * g
        r, c = g2.mean(1), g2.mean(0)
        del g2
        self.seen += 1
        self.vr = 0.01 * r if self.vr is None else 0.99 * self.vr + 0.01 * r
        self.vc = 0.01 * c if self.vc is None else 0.99 * self.vc + 0.01 * c
        g /= (torch.outer(self.vr, self.vc) / (self.vr.mean() * (1 - 0.99**self.seen))).sqrt_().add_(1e-12)
        if self.shrink:
            g += self.shrink * torch.sign(self.lat.float())
        g *= self.lr / self.row[:, None] / self.col[None, :]
        v = self.lat.float() - g
        del g
        h = v.half()
        up = torch.nextafter(h, torch.where(v > h.float(), 1.0, -1.0).to(h.dtype) * float("inf"))
        gap = (up.float() - h.float()).abs_().clamp_(min=1e-30)
        self.lat = torch.where(torch.rand_like(v) * gap < (v - h.float()).abs_(), up, h)

    def forward(self, x):
        if self.lr is None:
            return torch.nn.functional.linear(x, self.weight(x.dtype))
        return HealLin.apply(x, self.anchor, self)


class SeededNoise(torch.autograd.Function):
    """Noisy's product with the noise made again from its seed on the way back, so none of it is kept."""

    @staticmethod
    def noise(w, row, col, rms, seed):
        g = torch.Generator(device=w.device).manual_seed(seed)
        return (torch.rand(w.shape, generator=g, device=w.device, dtype=torch.float32) - 0.5) * (rms * 12**0.5) * row[:, None] * col[None, :]

    @staticmethod
    def forward(ctx, x, a, w, row, col, rms, seed):
        ctx.save_for_backward(x, a, w, row, col)
        ctx.rms, ctx.seed = rms, seed
        return torch.nn.functional.linear(x, (w.float() + a.exp() * SeededNoise.noise(w, row, col, rms, seed)).to(x.dtype))

    @staticmethod
    def backward(ctx, gy):
        x, a, w, row, col = ctx.saved_tensors
        n = SeededNoise.noise(w, row, col, ctx.rms, ctx.seed)
        gx = gy @ (w.float() + a.exp() * n).to(gy.dtype)
        ga = a.exp() * (gy.float() * torch.nn.functional.linear(x, n.to(x.dtype)).float()).sum()
        return gx, ga, None, None, None, None, None


class NoisyBig(torch.nn.Module):
    def __init__(self, lin, row, col, a, tag):
        super().__init__()
        self.lin, self.row, self.col = lin, row, col
        w = lin.weight.float()
        self.rms = float(w.pow(2).mean().sqrt())
        self.a = torch.nn.Parameter(torch.tensor(a, device=w.device))
        self.mr = (w.pow(2).mean(1).sqrt() / self.rms).log() - row.log()
        self.mc = -col.log()
        self.seed, self.tag = 0, tag

    def active(self):
        """How many weights stand above the noise, and the sum of how far (in nats)."""
        m = self.mr[:, None] + self.mc[None, :] - self.a.detach()
        act = m > 0
        return float(act.sum()), float(m[act].sum())

    def forward(self, x):
        self.seed += 1
        return SeededNoise.apply(x, self.a, self.lin.weight, self.row, self.col, self.rms, (self.tag * 100003 + self.seed) % 2**31)


def cq_big(model_id, page_path, target, steps=400, heal_steps=0, heal_lr=2e-5):
    """`cq` for a model whose weights and optimiser do not fit the card together: everything at 16 bits, the
    statistics and the rounding a few layers a pass, the bits learnt with noise made again from its seed, and
    healing through `Held`, on `broad`'s text with every kind as likely as another."""
    from transformers import AutoTokenizer

    target, steps, heal_steps, heal_lr = float(target), int(steps), int(heal_steps), float(heal_lr)
    tok = AutoTokenizer.from_pretrained(model_id)
    meta, emb, q4 = page_light(page_path)
    vocab, keep = meta["config"]["vocab_size"], torch.from_numpy(meta["original_ids"])
    to_page = {int(o): i for i, o in enumerate(meta["original_ids"])}
    sd = ref.original(model_id)
    emb_o = sd["model.embed_tokens.weight"][keep].contiguous()
    sd["model.embed_tokens.weight"] = emb
    sd["lm_head.weight"] = emb
    rot = rotation(emb.shape[1])
    if rot is not None:
        rotated(sd, rot, emb)
    pm = build16(model_id, vocab, sd, tie=rot is None)
    del sd
    mods = {}
    for name, mod in pm.named_modules():
        prefix, last = name.rsplit(".", 1) if "." in name else ("", name)
        page_name = {"in_proj_qkv": "qkv_proj", "in_proj_z": "z_proj"}.get(last, last)
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers.") and f"{prefix}.{page_name}.weight" in q4:
            mods[name] = mod
    numel = {n: m.weight.numel() for n, m in mods.items()}
    NW = sum(numel.values())
    layer_of = lambda n: int(n.split(".")[2])
    layers = sorted({layer_of(n) for n in mods})
    rng = np.random.default_rng(0)
    # (Q35_BIG_NARROW=1: `cq`'s advice conversations, to hold this against it.)
    kinds = {"teacher/advice": [[to_page[i] for i in ids] for ids, _ in ref.conversations(tok, "train", 4000, 512) if all(i in to_page for i in ids)]} if os.environ.get("Q35_BIG_NARROW") == "1" else broad(tok, "train", to_page)
    kinds.pop("own", None)
    pools = {}
    for k, v in kinds.items():
        pools.setdefault("advice" if k.startswith("teacher/") else "web code" if k.startswith("teacher-web4") else k, []).extend(v)
    names = sorted(pools)
    print(f"{len(mods)} matrices, {NW / 1e6:.0f}M weights; text: " + ", ".join(f"{len(pools[k])} of {k}" for k in names), flush=True)

    def piece():
        ids = pools[names[rng.integers(len(names))]]
        ids = ids[rng.integers(len(ids))]
        at = int(rng.integers(max(1, len(ids) - 511)))
        return ids[at : at + 512]

    calib = [piece() for _ in range(160)]
    start = os.environ.get("Q35_BIG_START")
    K, STEP, COL = {}, {}, {}
    if start:
        from safetensors import safe_open

        with safe_open(start, "pt", device=str(DEV)) as f:
            for n in mods:
                K[n], STEP[n], COL[n] = f.get_tensor(n + ".k").to(torch.int8), f.get_tensor(n + ".row"), f.get_tensor(n + ".col")
    else:
        t0, ROW = time.time(), {}
        for g0 in range(0, len(layers), 4):
            part = [n for n in mods if layer_of(n) in layers[g0 : g0 + 4]]
            for n in part:
                mods[n].weight.requires_grad_(True)
            F2 = {n: torch.zeros(mods[n].weight.shape, device=DEV) for n in part}
            for ids in calib[:96]:
                x = ref.ids_t(ids)
                lg = pm(input_ids=x).logits[0].float()
                torch.nn.functional.cross_entropy(lg[:-1], x[0, 1:], reduction="sum").backward()
                for n in part:
                    F2[n] += mods[n].weight.grad.float() ** 2
                    mods[n].weight.grad = None
            for n in part:
                mods[n].weight.requires_grad_(False)
                lf = (F2.pop(n) + 1e-30).log()
                ROW[n] = torch.exp(-(lf.mean(1) - lf.mean()) / 2).clamp(0.25, 4.0)
            torch.cuda.empty_cache()
        print(f"row statistics from 96 pieces in {time.time() - t0:.0f} s", flush=True)

        side = lambda n: 8 * sum(mods[n].weight.shape) / numel[n]
        K, STEP, COL, t0 = {}, {}, {}, time.time()

        def moments(g0):
            """cholesky(H⁻¹) of the inputs of four layers' matrices from `g0` on."""
            part = [n for n in mods if layer_of(n) in layers[g0 : g0 + 4]]
            H = {}
            hooks = [mods[n].register_forward_hook(lambda mod, inp, out, n=n: H.__setitem__(n, H.get(n, 0) + (lambda x: x.T @ x)(inp[0].detach().reshape(-1, inp[0].shape[-1]).double()))) for n in part]
            with torch.no_grad():
                for ids in calib:
                    pm(input_ids=ref.ids_t(ids))
            for h in hooks:
                h.remove()
            for n in part:
                h = H.pop(n)
                h = h + 0.01 * h.diag().mean() * torch.eye(len(h), dtype=torch.float64, device=DEV)
                yield n, torch.linalg.cholesky(torch.linalg.inv(h), upper=True).float()

        for g0 in range(0, len(layers), 4):
            for n, u in moments(g0):
                d = u.diag()
                COL[n] = d / d.log().mean().exp()
            torch.cuda.empty_cache()
        print(f"input statistics from {len(calib)} pieces in {time.time() - t0:.0f} s", flush=True)
        noisy = {}
        for n, m in mods.items():
            prefix, last = n.rsplit(".", 1)
            noisy[n] = NoisyBig(m, ROW[n], COL[n], -(target - 0.254) * np.log(2), len(noisy))
            setattr(pm.get_submodule(prefix), last, noisy[n])
        A = [z.a for z in noisy.values()]
        opt = torch.optim.Adam(A, lr=0.05, betas=(0.9, 0.99))
        beta, t1 = None, time.time()
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = 0.05 * (0.5 + 0.5 * np.cos(np.pi * step / steps)) + 0.002
            kls = 0.0
            for _ in range(2):
                x = ref.ids_t(piece())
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
                    na[n], r = z.active()
                    rate += r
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
                print(f"step {step}: KL {kls:.4f}, the noise's rate {bits:.3f} bits a weight, beta {beta:.3g} ({time.time() - t1:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
        level = {n: float(z.a) for n, z in noisy.items()}
        for n, m in mods.items():
            prefix, last = n.rsplit(".", 1)
            setattr(pm.get_submodule(prefix), last, m)
        del noisy, opt, A
        delta = 0.0
        for _ in range(8):
            per = {n: cq_round(mods[n].weight.float(), None, COL[n], ROW[n], 12**0.5 * np.exp(level[n]) * 2.0**delta, feedback=False, clip=127)[1] + side(n) for n in mods}
            mean = sum(per[n] * numel[n] for n in mods) / NW
            if abs(mean - target) < 0.005:
                break
            delta += mean - target
        by = {}
        for n, b in per.items():
            by.setdefault(n.rsplit(".", 1)[1], []).append(b)
        print("bits by kind: " + ", ".join(f"{k} {np.mean(v):.2f} ({min(v):.2f} to {max(v):.2f})" for k, v in sorted(by.items(), key=lambda kv: np.mean(kv[1]))), flush=True)
        bits_of, t0 = {}, time.time()
        for g0 in range(0, len(layers), 4):
            for n, u in moments(g0):
                w = mods[n].weight.float()
                c = 12**0.5 * np.exp(level[n]) * 2.0**delta
                _, bits, k = cq_round(w, u, COL[n], ROW[n], c, clip=127)
                K[n], STEP[n], bits_of[n] = k.to(torch.int8), c * float(w.pow(2).mean().sqrt()) * ROW[n], bits
                del u, w, k
            torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        print(f"rounded in {time.time() - t0:.0f} s", flush=True)
    cur = {}
    for n, m in mods.items():
        prefix, last = n.rsplit(".", 1)
        cur[n] = Held(K.pop(n), STEP[n], COL[n])
        setattr(pm.get_submodule(prefix), last, cur[n])
        m.weight = None
    del mods
    torch.cuda.empty_cache()
    sd = ref.original(model_id)
    sd["model.embed_tokens.weight"] = emb_o
    sd["lm_head.weight"] = emb_o
    if rot is not None:
        rotated(sd, rot, emb_o)
    om = build16(model_id, vocab, sd, tie=rot is None)
    del sd
    test = [([to_page[i] for i in ids], s) for ids, s in ref.conversations(tok, "eval", 3, 400) if all(i in to_page for i in ids)]

    def bits_now():
        return sum((entropy(m.integers().long()) + side_of[n]) * numel[n] for n, m in cur.items()) / NW

    def measure(label):
        kl, same, n, nll_o, nll_p = 0.0, 0, 0, 0.0, 0.0
        pm.eval()
        with torch.no_grad():
            for ids, s in test:
                x = ref.ids_t(ids)
                lo = torch.log_softmax(om(input_ids=x).logits[0, s - 1 : -1].float(), -1)
                lp = torch.log_softmax(pm(input_ids=x).logits[0, s - 1 : -1].float(), -1)
                kl += (lo.exp() * (lo - lp)).sum().item()
                same += (lo.argmax(-1) == lp.argmax(-1)).sum().item()
                y = x[0, s:]
                nll_o -= lo.gather(1, y[:, None]).sum().item()
                nll_p -= lp.gather(1, y[:, None]).sum().item()
                n += lo.shape[0]
        bits = bits_now()
        label = f"{label}: {bits:.3f} bits a weight ({bits * NW / 8e6:.0f} MB)"
        r = {"label": label, "bits": bits, "tokens": n, "kl": kl / n, "top1": same / n, "ppl_original": float(np.exp(nll_o / n)), "ppl": float(np.exp(nll_p / n))}
        print(f"{label}: on {n} assistant tokens of {len(test)} held-out teacher conversations, KL from the original {r['kl']:.4f}, "
              f"the same likeliest token {r['top1']:.1%}, perplexity of the answers {r['ppl_original']:.2f} -> {r['ppl']:.2f}", flush=True)
        r["broad"] = broad_eval(model_id, meta, pm, label, teacher=om)
        return r

    side_of = {n: 8 * sum(m.lat.shape) / numel[n] for n, m in cur.items()}
    out = {"rounded": measure(f"continuous, learnt bits, target {target:g}")}
    keep_dir = os.environ.get("Q35_CQ_SAVE")

    free = {}

    def save(name, dtype=torch.int16):
        from safetensors.torch import save_file

        kept = {}
        with torch.no_grad():
            for n, m in cur.items():
                kept[n + ".k"] = m.integers().to(dtype).cpu()
                kept[n + ".row"], kept[n + ".col"] = m.row.float().cpu(), m.col.float().cpu()
            for n, f in (free if heal_steps else {}).items():
                kept[n] = f[0].detach().float().cpu()
        save_file(kept, name)
        print(f"wrote the integers and steps to {name}", flush=True)

    if keep_dir and not heal_steps:
        save(f"{keep_dir}/cq-big-{target:g}.safetensors")
    if not heal_steps:
        return out
    if keep_dir and not start:
        save(f"{keep_dir}/cq-big-{target:g}-rounded.safetensors", torch.int8)
    torch.manual_seed(0)
    from torch.utils.checkpoint import checkpoint

    # (A layer's graph is made again on the way back: the 4B's whole graph beside both models overran 24 GB.)
    for layer in [] if os.environ.get("Q35_BIG_WHOLE") == "1" else pm.model.layers:
        layer.forward = lambda *a, _f=layer.forward, **kw: checkpoint(_f, *a, use_reentrant=False, **kw) if torch.is_grad_enabled() else _f(*a, **kw)
    # (Q35_BIG_OWN=<share>: that share of the pieces are the model's own writing after a real start, 8 written at a
    # time as they are needed, so the original says what should follow what the model itself wrote.)
    own, written, smooth_own = float(os.environ.get("Q35_BIG_OWN", 0)), [], None

    @torch.no_grad()
    def rollouts(n=8, more=192):
        for m in cur.values():
            m.lr = None
        p, temp = int(rng.integers(16, 257)), [0.1, 0.5, 1.0][rng.integers(3)]
        starts = []
        while len(starts) < n:
            ids = piece()
            if len(ids) >= p:
                starts.append(ids[:p])
        x, past, out = torch.tensor(starts, device=DEV), None, [list(s) for s in starts]
        for _ in range(more):
            r = pm(input_ids=x, past_key_values=past, use_cache=True)
            past = r.past_key_values
            top = torch.topk(torch.softmax(r.logits[:, -1].float() / temp, -1), 20)
            x = top.indices.gather(1, torch.multinomial(top.values, 1))
            for o, t in zip(out, x[:, 0].tolist()):
                o.append(t)
        return out

    # (Q35_BIG_FREE=1: what the file holds beside the matrices learns too, at no cost in size: the vocabulary table,
    # the norms' gains and each matrix's row and column steps.)
    free = {}
    if os.environ.get("Q35_BIG_FREE") == "1":
        assert pm.lm_head.weight is pm.model.embed_tokens.weight
        kept = {}
        if start:
            with safe_open(start, "pt", device=str(DEV)) as f:
                kept = {n: f.get_tensor(n) for n in f.keys() if not n.endswith((".k", ".row", ".col"))}
        for n, p in pm.named_parameters():
            if n == "model.embed_tokens.weight" or (p.ndim == 1 and "norm" in n):
                if n in kept:
                    p.data.copy_(kept[n])
                p.requires_grad_(True)
                free[n] = [p, p.detach().float().clone(), None, 2e-5 if p.ndim == 2 else 1e-4]
        print(f"learning too: {len(free)} tensors, {sum(f[0].numel() for f in free.values()) / 1e6:.0f}M numbers, and the steps", flush=True)

    def free_step(scale, seen):
        for f in free.values():
            p, master, v, flr = f
            if v is None:
                f[2] = v = torch.zeros_like(master)
            # (A piece of the table at a time: its gradient and moment at 32 bits whole are 3 GB more.)
            for a in range(0, len(master), 16384):
                g = p.grad[a : a + 16384].float()
                v[a : a + 16384].mul_(0.999).addcmul_(g, g, value=0.001)
                master[a : a + 16384].addcdiv_(g, (v[a : a + 16384] / (1 - 0.999 ** (seen + 1))).sqrt_().add_(1e-12), value=-flr * scale)
            p.grad = None
            p.data.copy_(master)

    def page_table():
        # The table as the page holds it: a byte a number and a scale a row.
        if free:
            w = free["model.embed_tokens.weight"][1]
            sc = w.abs().amax(1, keepdim=True).clamp_(min=1e-30) / 127
            pm.model.embed_tokens.weight.data.copy_(torch.round(w / sc) * sc)

    # (Q35_BIG_HOLD=1: a pull toward zero, turned up or down every 100 steps, keeps the bits where they started;
    # larger steps otherwise add to them.)
    hold, pull = bits_now() if os.environ.get("Q35_BIG_HOLD") == "1" else None, 0.02
    t1, smooth = time.time(), None
    for step in range(heal_steps):
        if hold and step % 100 == 0:
            now = bits_now()
            pull = min(4.0, pull * 1.4) if now > hold else max(1e-4, pull / 1.4)
            for m in cur.values():
                m.shrink = pull if now > hold - 0.01 else 0.0
        mine = own > 0 and rng.random() < own
        if mine and not written:
            written = rollouts()
        lr = heal_lr * min(1.0, (step + 1) / 50) * 0.5 * (1 + np.cos(np.pi * step / heal_steps))
        for m in cur.values():
            m.lr = lr
            m.slr = 3e-4 * lr / heal_lr if free else 0.0
        x = ref.ids_t(written.pop() if mine else piece())
        with torch.no_grad():
            o = om(input_ids=x, output_hidden_states=True)
            lo = torch.log_softmax(o.logits[0].float(), -1)
        q = pm(input_ids=x, output_hidden_states=True, use_cache=False)  # a cache would be filled twice by the layers run again
        lp = torch.log_softmax(q.logits[0].float(), -1)
        kl = (lo.exp() * (lo - lp)).sum(-1).mean()
        hid = sum(torch.nn.functional.mse_loss(a.float(), b.float()) for a, b in zip(q.hidden_states[1:], o.hidden_states[1:]))
        (kl + hid).backward()
        kl, hid = kl.item(), hid.item()
        del o, q, lo, lp
        free_step(lr / heal_lr, step)
        if mine:
            smooth_own = kl if smooth_own is None else 0.98 * smooth_own + 0.02 * kl
        else:
            smooth = kl if smooth is None else 0.98 * smooth + 0.02 * kl
        if (step + 1) % 250 == 0:
            print(f"heal step {step + 1}: KL {smooth:.4f}" + (f", {now:.3f} bits, pull {pull:.3g}" if hold else "") + (f", on its own writing {smooth_own:.4f}" if smooth_own is not None else "") + f", hidden {hid:.4f} ({time.time() - t1:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
        if keep_dir and (step + 1) % 5000 == 0 and step + 1 < heal_steps:
            for m in cur.values():
                m.lr = None
            save(f"{keep_dir}/cq-big-{target:g}-healed.safetensors")
    for m in cur.values():
        m.lr = None
    page_table()
    out["healed"] = measure(f"continuous, learnt bits, target {target:g}, healed {heal_steps} steps at lr {heal_lr:g}")
    if keep_dir:
        save(f"{keep_dir}/cq-big-{target:g}-healed.safetensors")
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
    # (Q35_REF_ALONE=1: a 4B at 32 bits leaves the card no room for the original beside it.)
    r = {} if os.environ.get("Q35_REF_ALONE") == "1" else evaluate_state(model_id, meta, None, f"the page's model with {os.path.basename(cq_path)}", pm=pm)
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


BROAD = [("data/teacher/" + d, 1500) for d in ref.DOMAINS + ["smalltalk", "tech", "writing", "ww2"]] + [("data/teacher-web4/" + d, 3000) for d in ["html", "css", "js"]] + [("data/domains/general", 6000), ("data/domains/chitchat", 3000)]


def broad(tok, split, to_page, per=None):
    """Text of many kinds for healing and for measuring, as {kind: [page ids]}: the teacher's answers on every
    domain, web code with its follow-ups, general requests, multi-turn chit-chat, the model's own thinking, and plain
    text. Where the page's vocabulary lacks a token the text is cut there, and pieces of 24 tokens or more kept."""
    def pieces(ids):
        out, run = [], []
        for i in ids[:4096] + [-1]:
            if i in to_page:
                run.append(to_page[i])
            else:
                if len(run) >= 24:
                    out.append(run)
                run = []
        return out

    def chat(m, think=""):
        t = ""
        for x in m:
            t += f"<|im_start|>{x['role']}\n" + (f"<think>\n{think}\n</think>\n\n" if x["role"] == "assistant" else "") + x["content"] + "<|im_end|>\n"
        return t[:-1]

    texts = {}
    for folder, n in BROAD:
        with open(f"{folder}/{split}.jsonl") as f:
            texts[folder.split("/", 1)[1]] = [chat(json.loads(l)["messages"]) for l in f.readlines()[: per or n]]
    th = []
    for name in sorted(os.listdir("runs/answers/wsp")):
        if "think" in name:
            for l in open(f"runs/answers/wsp/{name}"):
                r = json.loads(l)
                if r.get("think_closed") and r.get("thinking"):
                    th.append(chat([{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}], r["thinking"].strip()))
    cut = len(th) * 9 // 10
    texts["thinking"] = (th[:cut] if split == "train" else th[cut:])[: per or len(th)]
    # (Q35_CQ_HEAL_OWN=<folder>: the model's own replies, pack-answer's files, sampled at temperature 1.)
    own = os.environ.get("Q35_CQ_HEAL_OWN") if split == "train" else None
    if own:
        texts["own"] = [chat([{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}], (r.get("thinking") or "").strip())
                        for name in sorted(os.listdir(own)) for r in map(json.loads, open(f"{own}/{name}"))]
    if split == "train":
        with open("data/real_train.txt", errors="ignore") as f:
            raw = f.read(24_000_000)
        texts["plain text"] = [raw[i : i + 3000] for i in range(0, len(raw) - 3000, 3000)][: per or 6000]
    else:
        raw = "".join(open(f"data/{n}_eval.txt", errors="ignore").read() for n in ["general", "prose", "code"])
        texts["plain text"] = [raw[i : i + 3000] for i in range(0, len(raw) - 3000, len(raw) // (per or 30))][: per or 30]
    out = {}
    for kind, tt in texts.items():
        out[kind] = [p for ids in tok(tt, add_special_tokens=False)["input_ids"] for p in pieces(ids)]
    return out


def broad_eval(model_id, meta, pm, label, per=12, limit=400, teacher=None):
    """KL from the original at every position of held-out text of each of `broad`'s kinds (`teacher`: the original
    already built on the page's vocabulary)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    keep = meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    keep_t = torch.from_numpy(keep).to(DEV)
    sets = broad(tok, "eval", to_page, per)
    om = teacher or ref.original_model(model_id, len(tok))
    res, tot = {}, np.zeros(3)
    with torch.no_grad():
        for kind, convs in sets.items():
            a = np.zeros(3)
            for ids in convs[:per]:
                ids = ids[:limit]
                lo = torch.log_softmax(om(input_ids=ref.ids_t(ids)).logits[0].float() if teacher else om(input_ids=keep_t[torch.tensor(ids, device=DEV)][None]).logits[0].float()[:, keep_t], -1)
                lp = torch.log_softmax(pm(input_ids=ref.ids_t(ids)).logits[0].float(), -1)
                a += [(lo.exp() * (lo - lp)).sum().item(), (lo.argmax(-1) == lp.argmax(-1)).sum().item(), len(ids)]
            res[kind] = {"kl": a[0] / a[2], "top1": a[1] / a[2], "tokens": int(a[2])}
            tot += a
    del om
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    group = lambda pre: [v for k, v in res.items() if k.startswith(pre)]
    said = {"advice domains": [res["teacher/" + d] for d in ref.DOMAINS], "other topics": [res["teacher/" + d] for d in ["smalltalk", "tech", "writing", "ww2"]], "web code": group("teacher-web4"), "general requests": [res["domains/general"]], "chit-chat": [res["domains/chitchat"]], "thinking": [res["thinking"]], "plain text": [res["plain text"]]}
    line = "; ".join(f"{k} {np.mean([v['kl'] for v in vs]):.3f} ({100 * np.mean([v['top1'] for v in vs]):.1f}%)" for k, vs in said.items())
    print(f"{label}, broad text ({int(tot[2])} tokens): KL {tot[0] / tot[2]:.4f}, the same likeliest token {100 * tot[1] / tot[2]:.1f}%; by kind, KL (same token): {line}", flush=True)
    return {"kl": tot[0] / tot[2], "top1": tot[1] / tot[2], "kinds": res}


def cq_broad(model_id, page_path, cq_path):
    """A `cq` file's model (or, with `-`, the page's own) measured on the broad held-out text."""
    from safetensors import safe_open

    meta, page = ref.read_page(page_path)
    sd = ref.page_state(meta, page)
    if cq_path != "-":
        with safe_open(cq_path, "pt") as f:
            for key in f.keys():
                if key.endswith(".k"):
                    sd[key[:-2] + ".weight"] = f.get_tensor(key).float() * f.get_tensor(key[:-2] + ".row")[:, None] * f.get_tensor(key[:-2] + ".col")[None, :]
    pm = ref.build(model_id, meta["config"]["vocab_size"], sd)
    return broad_eval(model_id, meta, pm, os.path.basename(cq_path) if cq_path != "-" else "the page's 4-bit model")


def cq_embed(model_id, page_path, cq_path, targets="4,3,2"):
    """The vocabulary table (the embedding, which is also the output layer) as `cq` integers at each of `targets`
    bits a weight, in the page's model with a `cq` file's matrices: its columns' steps from the output layer's
    inputs, its rows' from the loss's sensitivity to each token's row. Not healed."""
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    meta, page = ref.read_page(page_path)
    vocab, keep = meta["config"]["vocab_size"], meta["original_ids"]
    to_page = {int(o): i for i, o in enumerate(keep)}
    sd = ref.page_state(meta, page)
    with safe_open(cq_path, "pt") as f:
        for key in f.keys():
            if key.endswith(".k"):
                n = key[:-2]
                sd[n + ".weight"] = f.get_tensor(key).float() * f.get_tensor(n + ".row")[:, None] * f.get_tensor(n + ".col")[None, :]
    pm = ref.build(model_id, vocab, sd)
    del sd
    for p in pm.parameters():
        p.requires_grad_(False)
    emb = pm.model.embed_tokens
    W = emb.weight.detach().clone()
    convs = [[to_page[i] for i in ids] for ids, _ in ref.conversations(tok, "train", 26, 512) if all(i in to_page for i in ids)][:96]
    H = [0]
    hook = pm.lm_head.register_forward_pre_hook(lambda mod, inp: H.__setitem__(0, H[0] + (lambda x: x.T @ x)(inp[0].detach().reshape(-1, inp[0].shape[-1]).double())))
    emb.weight.requires_grad_(True)
    F2 = torch.zeros_like(W)
    for ids in convs:
        x = ref.ids_t(ids)
        lg = pm(input_ids=x).logits[0].float()
        torch.nn.functional.cross_entropy(lg[:-1], x[0, 1:], reduction="sum").backward()
        F2 += emb.weight.grad**2
        emb.weight.grad = None
    hook.remove()
    emb.weight.requires_grad_(False)
    h = H[0] + 0.01 * H[0].diag().mean() * torch.eye(len(H[0]), dtype=torch.float64, device=DEV)
    U = torch.linalg.cholesky(torch.linalg.inv(h), upper=True).float()
    col = U.diag() / U.diag().log().mean().exp()
    lf = (F2 + 1e-30).log()
    row = torch.exp(-(lf.mean(1) - lf.mean()) / 2).clamp(0.25, 4.0)
    out = [evaluate_state(model_id, meta, None, f"{os.path.basename(cq_path)}, the vocabulary table as the page has it ({W.numel() / 1e6:.0f}M weights)", pm=pm)]
    for t in [float(t) for t in targets.split(",")]:
        lo, hi = 0.01, 64.0
        for _ in range(12):
            c = (lo * hi) ** 0.5
            lo, hi = (c, hi) if cq_round(W, U, col, row, c, feedback=False, clip=127)[1] > t else (lo, c)
        q, e, _ = cq_round(W, U, col, row, c, clip=127)
        emb.weight.copy_(q)
        pm.lm_head.weight.copy_(q)
        r = evaluate_state(model_id, meta, None, f"the vocabulary table at {e:.2f} bits a weight ({(e + 16 / W.shape[1]) * W.numel() / 8e6:.0f} MB)", pm=pm)
        r["bits"] = e
        out.append(r)
    return out


def cq_rot(model_id, page_path, out_path, pieces=96):
    """A rotation of the residual stream to the principal axes of what the layers read (each layer's input and the
    last one's output, normed, second moments pooled), and how much more the variance gathers there than in the
    model's own axes: half the log of the mean over the geometric mean, the bits a weight a transform code saves."""
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    meta, _, _ = page_light(page_path)
    keep = torch.from_numpy(meta["original_ids"])
    to_page = {int(o): i for i, o in enumerate(meta["original_ids"])}
    sd = ref.original(model_id)
    sd["model.embed_tokens.weight"] = sd["model.embed_tokens.weight"][keep].contiguous()
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    om = build16(model_id, len(keep), sd)
    del sd
    kinds = broad(tok, "train", to_page, 40)
    rng = np.random.default_rng(1)
    names = sorted(kinds)
    d = om.config.hidden_size
    c, n = torch.zeros(d, d, dtype=torch.float64, device=DEV), 0
    per = [torch.zeros(d, dtype=torch.float64, device=DEV) for _ in range(len(om.model.layers) + 1)]
    with torch.no_grad():
        for _ in range(int(pieces)):
            ids = kinds[names[rng.integers(len(names))]]
            ids = ids[rng.integers(len(ids))][:512]
            hs = om(input_ids=ref.ids_t(ids), output_hidden_states=True).hidden_states
            for i, h in enumerate(hs):
                x = h[0].double()
                x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                c += x.T @ x
                per[i] += x.pow(2).sum(0)
                n += len(x)
    c /= n
    ev, q = torch.linalg.eigh(c)
    ev, q = ev.flip(0).clamp_(min=1e-12), q.flip(1)
    gain = lambda v: 0.5 * float(torch.log2(v.mean() / v.log().mean().exp()))
    own, rot = gain(c.diagonal().clamp(min=1e-12)), gain(ev)
    top = [float(ev[:k].sum() / ev.sum()) for k in (1, 8, 64, d // 4)]
    print(f"{n} positions of {len(hs)} depths, width {d}: transform gain {own:.3f} bits a weight in the model's own axes, {rot:.3f} in the principal ones; "
          f"the variance in the top 1, 8, 64 and a quarter of the axes {top[0]:.1%}, {top[1]:.1%}, {top[2]:.1%}, {top[3]:.1%}", flush=True)
    save_file({"q": q.float().cpu().contiguous(), "ev": ev.float().cpu()}, out_path)
    return {"gain_own": own, "gain_rotated": rot, "top": top}


def cq_loop(model_id, page_path, cq_path, out_dir, n_prompts=120, max_new=400, temp=0.3):
    """The loop edit (direction_edit.py) on a `cq` file's model: its own replies without thinking, where they start
    repeating against the tokens before, the direction and the MLP neurons writing it at each layer, and whether the
    edit stops held-out prompts' replies repeating (the same seeds) and what it costs on the broad text."""
    import direction_edit as de
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    n_prompts, max_new, temp, W = int(n_prompts), int(max_new), float(temp), 64
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    meta, emb, _ = page_light(page_path)
    vocab, keep = meta["config"]["vocab_size"], torch.from_numpy(meta["original_ids"])
    to_page = {int(o): i for i, o in enumerate(meta["original_ids"])}
    sd = ref.original(model_id)
    emb_o = sd["model.embed_tokens.weight"][keep].contiguous()
    sd["model.embed_tokens.weight"] = emb
    sd["lm_head.weight"] = emb
    with safe_open(cq_path, "pt") as f:
        for key in f.keys():
            if key.endswith(".k"):
                n = key[:-2]
                assert n + ".weight" in sd, n
                sd[n + ".weight"] = (f.get_tensor(key).float() * f.get_tensor(n + ".row").float()[:, None] * f.get_tensor(n + ".col").float()[None, :]).to(torch.bfloat16)
            elif not key.endswith((".row", ".col")):
                sd[key] = f.get_tensor(key)
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    pm = build16(model_id, vocab, sd)
    del sd
    end = to_page[tok.convert_tokens_to_ids("<|im_end|>")]
    folders = ["teacher-web4/html", "teacher-web4/css", "teacher-web4/js", "domains/general", "teacher/tech", "teacher/cooking", "teacher/finance", "teacher/writing"]
    qs = []
    for i in range(n_prompts):
        fo = folders[i % len(folders)]
        m = json.loads(open(f"data/{fo}/eval.jsonl").readlines()[i // len(folders)])["messages"]
        q = next(x["content"] for x in m if x["role"] == "user")
        ids = tok(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]
        if len(ids) <= 300 and all(t in to_page for t in ids):
            qs.append({"kind": fo, "question": q, "prompt": [to_page[t] for t in ids], "test": len(qs) % 4 == 0})

    @torch.no_grad()
    def write(prompt, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        out, past, x = [], None, ref.ids_t(prompt)
        for _ in range(max_new):
            r = pm(input_ids=x, past_key_values=past, use_cache=True)
            past = r.past_key_values
            pr = torch.softmax(r.logits[0, -1].float() / temp, -1)
            top = torch.topk(pr, 20)
            t = int(top.indices[torch.multinomial(top.values, 1, generator=g)])
            if t == end:
                break
            out.append(t)
            x = ref.ids_t([t])
        return out

    def windows(ids):
        rep = de.repeats(ids)
        pref = np.concatenate([[0], np.cumsum(rep)])
        share = lambda a, b: (pref[b] - pref[a]) / max(1, b - a)
        for p in range(W, len(ids) - W):
            if share(p, p + W) >= 0.9:
                return (p - W, p) if share(p - W, p) <= 0.3 else None
        return None

    def told(replies):
        rs = [de.repeats(r) for r in replies]
        loop = sum(len(r) >= 2 * W and np.mean(r[-W - 8 : -8]) >= 0.5 for r in rs)
        ended = sum(len(r) < max_new for r in replies)
        return {"replies": len(replies), "end in a loop": int(loop), "end by themselves": int(ended), "repeated share": float(np.mean([np.mean(r) if r else 0 for r in rs])),
                "distinct": float(np.mean([len(set(r)) / max(1, len(r)) for r in replies]))}

    def generate(which, name):
        path = f"{out_dir}/{name}.jsonl"
        if not os.path.exists(path):
            with open(path, "w") as f:
                for k, q in enumerate(which):
                    ids = write(q["prompt"], k)
                    f.write(json.dumps({"kind": q["kind"], "question": q["question"], "test": q["test"], "ids": ids, "text": tok.decode(keep[ids])}) + "\n")
                    f.flush()
        return [json.loads(l)["ids"] for l in open(path)]

    t0 = time.time()
    base = generate(qs, "replies")
    out = {"prompts": len(qs), "all": told(base), "test before": told([r for r, q in zip(base, qs) if q["test"]])}
    print(f"{len(qs)} prompts, {time.time() - t0:.0f} s: {out['all']}; the held-out quarter {out['test before']}", flush=True)
    if os.environ.get("Q35_LOOP_ONLY") == "1":
        return out
    pairs = []
    for q, r in zip(qs, base):
        w = windows(r)
        if w:
            n0 = len(q["prompt"])
            pairs.append({"ids": q["prompt"] + r[: w[1] + W], "good": n0 + w[0], "bad": n0 + w[1], "test": q["test"]})
    fit, held = [p for p in pairs if not p["test"]], [p for p in pairs if p["test"]]
    print(f"{len(pairs)} replies start repeating after {W} tokens that don't: {len(fit)} to fit, {len(held)} held out", flush=True)
    rec = de.Recorder(pm)
    with torch.no_grad():
        for p in fit:
            rec.spans = {"good": (p["good"], p["good"] + W), "bad": (p["bad"], p["bad"] + W)}
            pm.model(input_ids=ref.ids_t(p["ids"]))
    rec.remove()
    tot, L, dirs, rows = W * len(fit), len(pm.model.layers), {}, []
    down = lambda i: pm.model.layers[i].mlp.down_proj
    for i in range(L):
        diff = (rec.res[(i, "bad")] - rec.res[(i, "good")]) / tot
        u = (diff / diff.norm()).float()
        dact = ((rec.act[(i, "bad")] - rec.act[(i, "good")]) / tot).float()
        contrib = (dact * (u @ down(i).weight.detach().float())).cpu()
        dirs[f"u.{i}"], dirs[f"contrib.{i}"] = u.cpu().contiguous(), contrib.contiguous()
        rows.append({"layer": i, "contrast": diff.norm().item(), "mlp_along": contrib.sum().item(), "top64_along": torch.topk(contrib, 64).values.sum().item()})
        print(f"layer {i:2d}: contrast {rows[-1]['contrast']:.3f}, MLP along u {rows[-1]['mlp_along']:.4f}, top 64 {rows[-1]['top64_along']:.4f}", flush=True)
    save_file(dirs, f"{out_dir}/directions.safetensors")
    out["layers"] = rows
    order = [r["layer"] for r in sorted(rows, key=lambda r: -r["top64_along"])]
    orig = {i: down(i).weight.detach().clone() for i in range(L)}

    def put(layers, k, alpha, seed=None):
        for i in range(L):
            down(i).weight.copy_(orig[i])
        if layers:
            for i, w in de.edits(dirs, layers, k, alpha, lambda i: orig[i].float().cpu(), random_seed=seed).items():
                down(i).weight.copy_(w.to(DEV, torch.bfloat16))

    def logp():
        g, b = [], []
        for p in held:
            lp = de.window_logp(pm, p["ids"], {"good": (p["good"], p["good"] + W), "bad": (p["bad"], p["bad"] + W)}, DEV)
            g.append(lp["good"])
            b.append(lp["bad"])
        return float(np.mean(g)), float(np.mean(b))

    sd = ref.original(model_id)
    sd["model.embed_tokens.weight"] = emb_o
    sd["lm_head.weight"] = emb_o
    om = build16(model_id, vocab, sd)
    del sd
    testq = [q for q in qs if q["test"]]
    g0, b0 = logp()
    out["broad"] = broad_eval(model_id, meta, pm, "unedited", teacher=om)
    out["edits"] = []
    with torch.no_grad():
        for name, layers, k, alpha, seed in [("top2-a4", order[:2], 64, 4, None), ("top2-a6", order[:2], 64, 6, None), ("top4-a4", order[:4], 64, 4, None), ("top2-all-a4", order[:2], 0, 4, None), ("random-a6", order[:2], 64, 6, 1)]:
            put(layers, k, alpha, seed)
            g, b = logp()
            r = {"name": name, "layers": layers, "k": k, "alpha": alpha, "productive": g - g0, "repetitive": b - b0, **told(generate(testq, f"replies-{name}"))}
            r["broad"] = broad_eval(model_id, meta, pm, name, teacher=om)
            print(json.dumps({k: v for k, v in r.items() if k != "broad"}), flush=True)
            out["edits"].append(r)
        put([], 0, 0)
    json.dump(out, open(f"{out_dir}/report.json", "w"), indent=1)
    return out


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
    elif cmd == "cq-broad":
        r = cq_broad(*args[:3])
    elif cmd == "cq-embed":
        r = cq_embed(*args[:4])
    elif cmd == "cq-ref":
        r = cq_ref(*args[:6])
    elif cmd == "cq":
        r = cq(*args[:6])
    elif cmd == "cq-rot":
        r = cq_rot(*args[:4])
    elif cmd == "cq-loop":
        r = cq_loop(*args[:7])
    elif cmd == "cq-big":
        r = cq_big(*args[:6])
    elif cmd == "recover":
        r = recover(*args[:8])
    else:
        raise SystemExit(__doc__)
    if os.environ.get("Q35_RESULTS"):
        with open(os.environ["Q35_RESULTS"], "a") as f:
            f.write(json.dumps({"cmd": cmd, "args": args, **r}) + "\n")


if __name__ == "__main__":
    main()
