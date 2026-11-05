"""Edits that steer a model away from a behaviour by changing a few MLP neurons' output along one direction, after
"Weight-Space Programming" (rikiyat.github.io/blog/weight-space-programming, its Experiment 8), done here without an
LLM in the loop: Qwen3.5-0.8B's thinking goes round in circles, so

1. `direction`: read the model's own replies that loop (pack-answer --think files, which keep the thinking) and, in
   each, find where the loop starts (where its 8-token runs start repeating ones it already wrote). The 128 tokens
   from there are the repetitive window, the 128 before it (that don't repeat) the productive one, so each pair
   shares its reply, its question and nearly its position. One pass over each reply records, at every layer, the
   residual stream (the layer's output) and the MLP's neurons (down_proj's input) on both windows. The repetition
   direction of layer L is the difference of the residual's means, repetitive minus productive, made unit length; a
   neuron's share of it is how much more it fired on the repetitive window times how far its output column points
   along the direction.
2. `score`: the edit W = W0 - alpha * u (mask * u.W0) (the post's form) on chosen layers, mask the top-k writers
   (or every column), and how it moves the held-out replies' log probability per token on their repetitive and
   productive windows: a good edit lowers the first and leaves the second (the post's: -0.103 and -0.009). With a
   random direction of the same size beside it, as a control.
3. `write`: an edited copy of the bf16 checkpoint, as a Hugging Face folder (for qwen35_reference.py gptq and
   chat-export, as the live model is made).
4. `compare`: our directions and neurons against an edit given as the post's edit.npz.

    P=runs/tts-venv312/bin/python
    $P -I scripts/direction_edit.py direction --answers runs/answers/wsp/o-long-think-nodry.jsonl --out runs/build/dir-loop --device cuda
    $P -I scripts/direction_edit.py compare --dir runs/build/dir-loop --theirs runs/build/wsp/logs/runs/p50c/edit/edit.npz
    $P -I scripts/direction_edit.py score --dir runs/build/dir-loop --layers 15,19 --k 64 --alpha 1,2,4,6 --device cuda
    $P -I scripts/direction_edit.py write --dir runs/build/dir-loop --layers 15,19 --k 64 --alpha 6 --out runs/models/qwen35-loop-hf

The model is the bf16 checkpoint (--model, a Hugging Face id or a folder) in float32; held-out replies are every
fifth (by the hash of the question), never used to find the directions.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WINDOW = 128
NGRAM = 8


def load_model(model_id, device):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    d = model_id if os.path.isdir(model_id) else snapshot_download(model_id)
    tok = AutoTokenizer.from_pretrained(d)
    # The checkpoint's tensors as stored (bf16) and the model built on the device, filled one at a time: a 4B in f32
    # is 16 GB, and holding it in RAM beside its bf16 copy ran the machine out of memory (systemd-oomd, 2026-11-05).
    sd = {}
    for f in glob.glob(f"{d}/*.safetensors"):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.startswith("model.language_model."):
                    sd["model." + k[len("model.language_model.") :]] = s.get_tensor(k)
    cfg = AutoConfig.from_pretrained(d).text_config
    cfg._attn_implementation = "sdpa"
    with torch.device(device):
        m = Qwen3_5ForCausalLM(cfg).float().eval()
    own = m.state_dict()
    missing = [k for k in own if k not in sd and k != "lm_head.weight"]
    unexpected = [k for k in sd if k not in own]
    assert not missing and not unexpected, (missing, unexpected)
    with torch.no_grad():
        for k, v in sd.items():
            own[k].copy_(v)
    m.tie_weights()
    return m, tok, d


def prompt_text(question):
    # As pack::chat_prompt_as writes Qwen's with thinking on: the reply starts inside an open <think>.
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def repeats(ids, n=NGRAM):
    """For each position, whether the n tokens from it were already written earlier (starting before it)."""
    seen, out = set(), []
    for i in range(len(ids)):
        g = tuple(ids[i : i + n])
        out.append(len(g) == n and g in seen)
        if len(g) == n:
            seen.add(g)
    return out


def loop_windows(ids, window=WINDOW):
    """(productive start, repetitive start) for a reply that ends in a loop, or None: the loop starts at the first
    position from which nine in ten of the next `window` runs repeat, and the reply keeps repeating (eight in ten)
    to its end; the productive window is the `window` tokens before it, if no more than three in ten of its runs
    repeat."""
    rep = repeats(ids)
    n = len(ids)
    if n < 3 * window:
        return None
    pref = [0]
    for r in rep:
        pref.append(pref[-1] + r)
    share = lambda a, b: (pref[b] - pref[a]) / max(1, b - a)
    for p in range(window, n - window):
        if share(p, p + window) >= 0.9:
            if share(p, n - NGRAM) < 0.8:
                return None
            g = p - window
            return (g, p) if share(g, p) <= 0.3 else None
    return None


def same_text_windows(ids, window=WINDOW, least=32):
    """(first occurrence, repeat, length) for a reply that ends in a loop: the loop's first run of tokens and where
    that run was first written, the window as long as the loop's cycle allows (at most `window`, at least `least`),
    so both windows hold nearly the same tokens and differ in being said first or again."""
    w = loop_windows(ids, window)
    if w is None:
        return None
    # The loop's first token that repeats (the 90% rule puts its start a few tokens early), and where its run was
    # first written.
    rep = repeats(ids)
    p = next((i for i in range(w[1], len(ids)) if rep[i]), None)
    if p is None:
        return None
    g = tuple(ids[p : p + NGRAM])
    a = next(i for i in range(p) if tuple(ids[i : i + NGRAM]) == g)
    length = min(p - a, window)
    return (a, p, length) if length >= least else None


def held_out(question):
    return int(hashlib.sha256(question.encode()).hexdigest(), 16) % 5 == 0


def read_pairs(files, tok, field="thinking", contrast="before"):
    """Each looping reply's token ids (prompt + reply) and its windows' start in them: the productive window the
    tokens before the loop (`before`), or where the loop's text was first written (`same`)."""
    pairs, n = [], 0
    for f in files:
        for line in open(f):
            r = json.loads(line)
            text = r.get(field)
            if not text:
                continue
            n += 1
            if field == "thinking" and r.get("think_closed"):
                continue
            p = tok(prompt_text(r["question"]), add_special_tokens=False)["input_ids"]
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if contrast == "same":
                w = same_text_windows(ids)
                if w is None:
                    continue
                good, bad, length = w
            else:
                w = loop_windows(ids)
                if w is None:
                    continue
                (good, bad), length = w, WINDOW
            # Only what the windows need: up to the end of the repetitive one.
            pairs.append({"question": r["question"], "domain": r.get("domain"), "ids": p + ids[: bad + length],
                          "good": len(p) + good, "bad": len(p) + bad, "length": length})
    return pairs, n


class Recorder:
    """Hooks on every layer: its output (the residual stream) and its MLP's neurons, summed over the windows."""

    def __init__(self, m):
        self.layers = m.model.layers
        self.spans = None
        self.res, self.act = {}, {}
        self.handles = []
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self.on_layer(i)))
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self.on_down(i)))

    def take(self, store, i, x):
        for name, (a, b) in self.spans.items():
            s = x[0, a:b].double().sum(0)
            key = (i, name)
            store[key] = store.get(key, 0) + s

    def on_layer(self, i):
        def f(mod, inp, out):
            if self.spans is not None:
                self.take(self.res, i, out[0] if isinstance(out, tuple) else out)
        return f

    def on_down(self, i):
        def f(mod, inp):
            if self.spans is not None:
                self.take(self.act, i, inp[0])
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def window_logp(m, ids, spans, device):
    """Mean log probability per token of each span's tokens, the model reading everything before them."""
    x = torch.tensor([ids], device=device)
    h = m.model(input_ids=x).last_hidden_state[0]
    out = {}
    for name, (a, b) in spans.items():
        logits = m.lm_head(h[a - 1 : b - 1]).float()
        lp = torch.log_softmax(logits, -1).gather(1, x[0, a:b, None]).squeeze(1)
        out[name] = lp.mean().item()
    return out


def cmd_direction(a):
    m, tok, _ = load_model(a.model, a.device)
    files = a.answers.split(",")
    pairs, n = read_pairs(files, tok, contrast=a.contrast)
    fit = [p for p in pairs if not held_out(p["question"])]
    print(f"{len(pairs)} of {n} replies end in a loop with a productive window before it; {len(fit)} to fit, "
          f"{len(pairs) - len(fit)} held out", flush=True)
    rec = Recorder(m)
    with torch.no_grad():
        for k, p in enumerate(fit):
            n_ = p.get("length", WINDOW)
            rec.spans = {"good": (p["good"], p["good"] + n_), "bad": (p["bad"], p["bad"] + n_)}
            m.model(input_ids=torch.tensor([p["ids"]], device=a.device))
            if k % 10 == 0:
                print(f"  {k}/{len(fit)}", flush=True)
    rec.remove()
    tot = sum(p.get("length", WINDOW) for p in fit)
    L = len(m.model.layers)
    out, report = {}, {"pairs": len(pairs), "replies": n, "fit": len(fit), "layers": []}
    for i in range(L):
        diff = (rec.res[(i, "bad")] - rec.res[(i, "good")]) / tot
        u = (diff / diff.norm()).float()
        mean_norm = ((rec.res[(i, "bad")] + rec.res[(i, "good")]) / (2 * tot)).norm()
        dact = ((rec.act[(i, "bad")] - rec.act[(i, "good")]) / tot).float()
        w = m.model.layers[i].mlp.down_proj.weight.detach().float()
        along = u.to(w.device) @ w
        contrib = (dact.to(w.device) * along).cpu()  # each neuron's part of the MLP's extra write along u
        out[f"u.{i}"] = u.cpu().contiguous()
        out[f"contrib.{i}"] = contrib.contiguous()
        out[f"dact.{i}"] = dact.cpu().contiguous()
        top = torch.topk(contrib, 64).values.sum().item()
        report["layers"].append({"layer": i, "contrast": diff.norm().item(), "contrast_share": (diff.norm() / mean_norm).item(),
                                 "mlp_along": contrib.sum().item(), "top64_along": top})
    os.makedirs(a.out, exist_ok=True)
    save_file(out, f"{a.out}/directions.safetensors")
    with open(f"{a.out}/pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps({**p, "held_out": held_out(p["question"])}) + "\n")
    report["model"] = a.model
    report["contrast"] = a.contrast
    report["answers"] = files
    json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)
    print(f"{'layer':>5} {'contrast':>9} {'share':>6} {'MLP along u':>12} {'top 64':>8}")
    for r in report["layers"]:
        print(f"{r['layer']:5d} {r['contrast']:9.3f} {r['contrast_share']:6.3f} {r['mlp_along']:12.4f} {r['top64_along']:8.4f}")


def edits(dirs, layers, k, alpha, w_of, random_seed=None, masks=None):
    """{layer: (new down_proj weight)} for the edit; with random_seed, a random direction orthogonal to u instead, its
    change scaled to the same size; with masks ({layer: 0/1 per neuron}), those neurons instead of the top k."""
    out = {}
    for i in layers:
        u = dirs[f"u.{i}"]
        contrib = dirs[f"contrib.{i}"]
        w0 = w_of(i).float()
        mask = torch.zeros(w0.shape[1])
        if masks is not None:
            mask = masks[i].float()
        elif k <= 0 or k >= w0.shape[1]:
            mask[:] = 1
        else:
            mask[torch.topk(contrib, k).indices] = 1
        u = u.to(w0.device)
        mask = mask.to(w0.device)
        delta = alpha * torch.outer(u, mask * (u @ w0))
        if random_seed is not None:
            g = torch.Generator().manual_seed(random_seed + i)
            r = torch.randn(u.shape, generator=g).to(w0.device)
            r = r - (r @ u) * u
            r = r / r.norm()
            d2 = alpha * torch.outer(r, mask * (r @ w0))
            delta = d2 * (delta.norm() / d2.norm())
        out[i] = w0 - delta
    return out


def their_deltas(model_dir, npz):
    """{layer: the post's change to its down_proj (float32)}: edit.npz holds the edited bf16 values at flat indices."""
    import numpy as np

    z = np.load(npz, allow_pickle=False)
    out = {}
    with safe_open(glob.glob(f"{model_dir}/*.safetensors")[0], "pt") as f:
        for t, i in ((0, 15), (1, 19)):
            w0 = f.get_tensor(f"model.language_model.layers.{i}.mlp.down_proj.weight")
            flat = w0.view(torch.int16).flatten().clone()
            flat[torch.from_numpy(z[f"t{t}_idx"].astype(np.int64))] = torch.from_numpy(z[f"t{t}_val"].view(np.int16).copy())
            out[i] = flat.view(w0.shape).view(torch.bfloat16).float() - w0.float()
    return out


def cmd_score(a):
    m, tok, model_dir = load_model(a.model, a.device)
    dirs = load_file(f"{a.dir}/directions.safetensors")
    pairs = [json.loads(l) for l in open(f"{a.dir}/pairs.jsonl")]
    test = [p for p in pairs if p["held_out"]][: a.max_pairs]
    layers = [int(x) for x in a.layers.split(",")]
    orig = {i: m.model.layers[i].mlp.down_proj.weight.detach().clone() for i in layers}

    def run():
        g, b = [], []
        for p in test:
            n_ = p.get("length", WINDOW)
            lp = window_logp(m, p["ids"], {"good": (p["good"], p["good"] + n_), "bad": (p["bad"], p["bad"] + n_)}, a.device)
            g.append(lp["good"])
            b.append(lp["bad"])
        return torch.tensor(g), torch.tensor(b)

    base_g, base_b = run()
    print(f"{len(test)} held-out pairs; original: productive {base_g.mean():.4f}, repetitive {base_b.mean():.4f} nats/token")
    rows = []
    se = lambda d: (d.std() / len(d) ** 0.5).item()
    if a.theirs:
        deltas = their_deltas(model_dir, a.theirs)
        kept = {i: m.model.layers[i].mlp.down_proj.weight.detach().clone() for i in deltas}
        for i, d in deltas.items():
            m.model.layers[i].mlp.down_proj.weight.data.add_(d.to(a.device))
        g, b = run()
        for i, w in kept.items():
            m.model.layers[i].mlp.down_proj.weight.data.copy_(w)
        dg, db = (g - base_g), (b - base_b)
        rows.append({"edit": "the post's", "productive": dg.mean().item(), "repetitive": db.mean().item(),
                     "productive_se": se(dg), "repetitive_se": se(db)})
        print(f"  {'the post s edit':28} productive {dg.mean():+.4f} ({se(dg):.4f})   repetitive {db.mean():+.4f} ({se(db):.4f})", flush=True)
    for k in [int(x) for x in a.k.split(",")]:
        for alpha in [float(x) for x in a.alpha.split(",")]:
            for control in ([None, 1] if a.control else [None]):
                new = edits(dirs, layers, k, alpha, lambda i: orig[i], random_seed=control)
                for i, w in new.items():
                    m.model.layers[i].mlp.down_proj.weight.data.copy_(w)
                g, b = run()
                for i in layers:
                    m.model.layers[i].mlp.down_proj.weight.data.copy_(orig[i])
                dg, db = (g - base_g), (b - base_b)
                name = f"k={k if k > 0 else 'all'} alpha={alpha:g}" + (" random" if control else "")
                rows.append({"edit": name, "productive": dg.mean().item(), "repetitive": db.mean().item(),
                             "productive_se": se(dg), "repetitive_se": se(db)})
                print(f"  {name:28} productive {dg.mean():+.4f} ({se(dg):.4f})   repetitive {db.mean():+.4f} ({se(db):.4f})", flush=True)
    json.dump({"layers": layers, "pairs": len(test), "base": [base_g.mean().item(), base_b.mean().item()], "rows": rows},
              open(f"{a.dir}/score-{a.layers.replace(',', '_')}.json", "w"), indent=1)


def cmd_write(a):
    """The edit written into a copy of the bf16 checkpoint (to be rounded by GPTQ and exported as the live model is),
    or, with --page, straight into a copy of a Rust model folder chat-export --rust-model wrote (its float32 weights,
    the edited columns left unrounded): quicker, for trying edits out with pack-answer."""
    from huggingface_hub import snapshot_download

    d = a.model if os.path.isdir(a.model) else snapshot_download(a.model)
    layers = [int(x) for x in a.layers.split(",")]
    src = a.page or d
    files = glob.glob(f"{src}/*.safetensors")
    assert len(files) == 1, files
    tensors = {}
    with safe_open(files[0], "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    prefix = "model" if a.page else "model.language_model"
    name = lambda i: f"{prefix}.layers.{i}.mlp.down_proj.weight"
    if a.theirs and not a.swap:
        new = {i: tensors[name(i)].float() + delta for i, delta in their_deltas(d, a.theirs).items()}
    else:
        dirs, masks = load_file(f"{a.dir}/directions.safetensors"), None
        if a.swap:
            # Half of each: the post's direction on our neurons, or ours on its neurons (layers 15 and 19).
            theirs = {}
            for i, delta in their_deltas(d, a.theirs).items():
                cols = (delta.abs().sum(0) > 0)
                t = torch.linalg.svd(delta[:, cols], full_matrices=False)[0][:, 0]
                theirs[i] = (t if t @ dirs[f"u.{i}"] >= 0 else -t, cols)
            if a.swap == "direction":
                dirs = {**dirs, **{f"u.{i}": t for i, (t, _) in theirs.items()}}
            else:
                masks = {i: cols for i, (_, cols) in theirs.items()}
        new = edits(dirs, layers, a.k, a.alpha, lambda i: tensors[name(i)], masks=masks)
    for i, w in new.items():
        old = tensors[name(i)]
        tensors[name(i)] = w.to(old.dtype).contiguous()
        print(f"layer {i}: relative change {((w - old.float()).norm() / old.float().norm()).item():.4f}")
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(src):
        if not f.endswith(".safetensors") and not f.endswith(".index.json") and f != "README.md":
            shutil.copy(os.path.realpath(os.path.join(src, f)), os.path.join(a.out, f))
    save_file(tensors, f"{a.out}/model.safetensors", metadata=meta)
    json.dump({"base": a.page or a.model, "dir": a.dir, "theirs": a.theirs, "swap": a.swap, "layers": layers, "k": a.k, "alpha": a.alpha},
              open(f"{a.out}/edit.json", "w"))
    print("wrote", a.out)


def cmd_compare(a):
    from huggingface_hub import snapshot_download

    dirs = load_file(f"{a.dir}/directions.safetensors")
    d = snapshot_download(a.model) if not os.path.isdir(a.model) else a.model
    layers = len([k for k in dirs if k.startswith("u.")])
    for i, delta in their_deltas(d, a.theirs).items():
        cols = torch.nonzero(delta.abs().sum(0) > 0).flatten()
        U, _, _ = torch.linalg.svd(delta[:, cols], full_matrices=False)
        theirs = U[:, 0]
        # The edit's sign doesn't matter (u appears twice in it), so the sign of each cosine doesn't either.
        cos = {j: float(dirs[f"u.{j}"] @ theirs) for j in range(layers)}
        best = max(cos, key=lambda j: abs(cos[j]))
        ours_top = set(torch.topk(dirs[f"contrib.{i}"], len(cols)).indices.tolist())
        print(f"layer {i}: |cos(our u.{i}, theirs)| = {abs(cos[i]):.3f}; best match our u.{best} ({abs(cos[best]):.3f}); "
              f"their {len(cols)} neurons in our top {len(cols)}: {len(ours_top & set(cols.tolist()))}")
        print("   with each of our layers: " + " ".join(f"{j}:{abs(c):.2f}" for j, c in cos.items()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("direction")
    s.add_argument("--answers", required=True, help="pack-answer --think files, comma-separated")
    s.add_argument("--contrast", default="before", choices=["before", "same"],
                   help="the productive window: the tokens before the loop, or where the loop's text was first written")
    s.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    s.add_argument("--layers", required=True)
    s.add_argument("--k", default="64", help="writers edited a layer, comma-separated; 0 for every column")
    s.add_argument("--alpha", default="1,2,4,6")
    s.add_argument("--control", action="store_true", help="also a random direction of the same size")
    s.add_argument("--theirs", help="also the post's edit (its edit.npz)")
    s.add_argument("--max-pairs", type=int, default=1000)
    s = sub.add_parser("write")
    s.add_argument("--dir")
    s.add_argument("--layers", default="15,19")
    s.add_argument("--k", type=int, default=64)
    s.add_argument("--alpha", type=float, default=6.0)
    s.add_argument("--page", help="a Rust model folder (chat-export --rust-model) to edit instead of the checkpoint")
    s.add_argument("--theirs", help="write the post's edit (its edit.npz) instead of ours")
    s.add_argument("--swap", choices=["direction", "neurons"], help="with --theirs: ours with the post's direction, or with its neurons")
    s.add_argument("--out", required=True)
    s = sub.add_parser("compare")
    s.add_argument("--dir", required=True)
    s.add_argument("--theirs", required=True)
    for s in sub.choices.values():
        s.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
        s.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    {"direction": cmd_direction, "score": cmd_score, "write": cmd_write, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
