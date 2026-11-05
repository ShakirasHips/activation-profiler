"""Do the repetition directions of different sizes mean the same thing? Each layer's direction (direction_edit.py's
`u.L`, in the model's own hidden size) is read through the model's unembedding as a score over the shared vocabulary
(the logit lens: the final norm's weights, then the tied embedding), so two models' directions can be compared as what
tokens they promote and demote. Prints, for each pair of models, the correlation of every layer with every layer
(over the whole vocabulary), the best match of each layer, and the top tokens of the layers asked for.

    runs/tts-venv312/bin/python -I scripts/loop_direction_compare.py \\
        0.8B=runs/build/dir-loop:runs/models/qwen35-wsp-hf 2B=runs/build/dir-loop-2b:Qwen/Qwen3.5-2B [4B=...] --show 15,19
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer


def unembed(model_id):
    d = model_id if os.path.isdir(model_id) else snapshot_download(model_id)
    e = n = None
    for f in glob.glob(f"{d}/*.safetensors"):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.endswith("language_model.embed_tokens.weight"):
                    e = s.get_tensor(k).float()
                elif k.endswith("language_model.norm.weight"):
                    n = s.get_tensor(k).float()
    return e, 1 + n  # Qwen3.5's zero-centred norm


def lens(dir_path, model_id):
    e, n = unembed(model_id)
    with safe_open(f"{dir_path}/directions.safetensors", "pt") as f:
        layers = sorted(int(k.split(".")[1]) for k in f.keys() if k.startswith("u."))
        out = []
        for l in layers:
            u = f.get_tensor(f"u.{l}").float()
            v = (u * n) @ e.T  # score of each token
            out.append((v - v.mean()) / (v.std() + 1e-9))
    return torch.stack(out)  # [layers, vocab]


def main():
    models, show = [], [15, 19]
    for a in sys.argv[1:]:
        if a == "--show":
            continue
        if a.replace(",", "").isdigit():
            show = [int(x) for x in a.split(",")]
            continue
        name, rest = a.split("=", 1)
        d, m = rest.split(":", 1)
        models.append((name, d, m))
    tok = AutoTokenizer.from_pretrained(models[0][2])
    L = {name: lens(d, m) for name, d, m in models}
    for name, _, _ in models:
        v = L[name]
        print(f"\n{name}: {v.shape[0]} layers; top tokens of layers {show} (promoted | demoted):")
        for l in show:
            if l >= v.shape[0]:
                continue
            top = torch.topk(v[l], 12).indices.tolist()
            bot = torch.topk(-v[l], 12).indices.tolist()
            print(f"  layer {l:2}: {[tok.decode([t]) for t in top]} | {[tok.decode([t]) for t in bot]}")
    names = [n for n, _, _ in models]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = L[a], L[b]
            c = (A @ B.T) / A.shape[1]  # correlation of standardised scores
            print(f"\n{a} against {b}: each layer's best-matching layer (correlation over {A.shape[1]} tokens)")
            for l in range(A.shape[0]):
                j = int(c[l].argmax())
                print(f"  {a} layer {l:2} ({l / A.shape[0]:.2f} deep) ~ {b} layer {j:2} ({j / B.shape[0]:.2f} deep): r={c[l, j]:.3f}; at the same depth r={c[l, round(l / A.shape[0] * B.shape[0])]:.3f}")
            print(f"  diagonal-by-depth mean r={np.mean([c[l, round(l / A.shape[0] * B.shape[0])].item() for l in range(A.shape[0])]):.3f}, best-match mean r={c.max(1).values.mean():.3f}")
            # The same on the tokens that matter: how many of each layer's 1,000 most promoted (and demoted) tokens
            # the other model's layer at the same depth shares (chance: 0.4% of 248K).
            K = 1000
            tops = lambda M: [set(torch.topk(M[l], K).indices.tolist()) for l in range(M.shape[0])]
            bots = lambda M: [set(torch.topk(-M[l], K).indices.tolist()) for l in range(M.shape[0])]
            ta, tb, ba, bb = tops(A), tops(B), bots(A), bots(B)
            print(f"  shared tokens of the {K} most promoted / demoted at the same depth:")
            for l in range(A.shape[0]):
                j = round(l / A.shape[0] * B.shape[0])
                best = max(range(B.shape[0]), key=lambda jj: len(ta[l] & tb[jj]))
                print(f"    {a} layer {l:2} ~ {b} layer {j:2}: promoted {len(ta[l] & tb[j]):4} demoted {len(ba[l] & bb[j]):4}; best {b} layer {best:2} shares {len(ta[l] & tb[best])}")


if __name__ == "__main__":
    main()
