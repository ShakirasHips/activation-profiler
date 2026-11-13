"""A Rust model folder with one more layer: a copy of layer L put straight after it, its feed-forward `down_proj` and
its mixer's output projection zeroed, so the model computes what it did (the new layer adds nothing) until a package
changes those matrices (pack-train --blocks <L+1> --block-mixer). docs/packages.md, "A layer the package owns".

    python -I scripts/add_layer.py <model folder> <L> <out folder>
"""
import json, os, re, shutil, sys
from safetensors.torch import load_file, save_file

src, at, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = json.load(open(f"{src}/config.json"))
n = cfg["num_hidden_layers"]
assert 0 <= at < n
t = load_file(f"{src}/model.safetensors")
new = {}
for k, v in t.items():
    m = re.match(r"model\.layers\.(\d+)\.(.*)", k)
    if not m:
        new[k] = v
        continue
    l, rest = int(m.group(1)), m.group(2)
    new[f"model.layers.{l + 1 if l > at else l}.{rest}"] = v
    if l == at:
        zero = rest in ("mlp.down_proj.weight", "linear_attn.out_proj.weight", "self_attn.o_proj.weight")
        new[f"model.layers.{at + 1}.{rest}"] = v.new_zeros(v.shape) if zero else v.clone()
cfg["num_hidden_layers"] = n + 1
types = cfg["hybrid"]["layer_types"]
cfg["hybrid"]["layer_types"] = types[: at + 1] + [types[at]] + types[at + 1 :]
cfg["added_layer"] = at + 1
cfg.pop("page_file", None)
os.makedirs(out, exist_ok=True)
save_file(new, f"{out}/model.safetensors")
json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
shutil.copy(f"{src}/tokenizer.json", f"{out}/tokenizer.json")
print(f"{out}: {n + 1} layers, layer {at + 1} a copy of {at} ({types[at]}) with its outputs zeroed")
