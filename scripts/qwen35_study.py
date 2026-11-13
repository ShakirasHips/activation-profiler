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

<original> is the Hugging Face id or the checkpoint folder the page was made from (the edited model's folder for
the live 0.8B)."""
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


def evaluate_state(model_id, meta, page, label, domains=None):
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
    elif cmd == "recover":
        r = recover(*args[:8])
    else:
        raise SystemExit(__doc__)
    if os.environ.get("Q35_RESULTS"):
        with open(os.environ["Q35_RESULTS"], "a") as f:
            f.write(json.dumps({"cmd": cmd, "args": args, **r}) + "\n")


if __name__ == "__main__":
    main()
