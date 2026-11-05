"""How often a small model's likeliest next token is a bigger model's, token by token over held-out teacher answers
(teacher-forced): the acceptance rate a draft model would get, roughly, if the big model drafted with it. Also the
chance the big model puts on the small one's pick (what sampling would accept it with).

    Q35_DEVICE=cuda runs/tts-venv312/bin/python -I scripts/draft_agreement.py <small> <big> [page file of the big, for its vocabulary]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen35_reference as ref  # noqa: E402

small, big = sys.argv[1:3]
tok = ref.AutoTokenizer.from_pretrained(big) if hasattr(ref, "AutoTokenizer") else None
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(big)
test = ref.conversations(tok, "eval", 3, 400)
picks, probs = [], []
with torch.no_grad():
    m = ref.original_model(small, len(tok))
    for ids, s in test:
        picks.append(m(input_ids=ref.ids_t(ids)).logits[0, s - 1 : -1].float().argmax(-1).cpu())
    del m
    if ref.DEV.type == "cuda":
        torch.cuda.empty_cache()
    m = ref.original_model(big, len(tok))
    same = n = 0
    for (ids, s), p in zip(test, picks):
        lp = torch.log_softmax(m(input_ids=ref.ids_t(ids)).logits[0, s - 1 : -1].float(), -1).cpu()
        same += (lp.argmax(-1) == p).sum().item()
        probs.append(lp.gather(1, p[:, None]).exp().squeeze(1))
        n += p.numel()
probs = torch.cat(probs)
print(f"{small} drafting for {big}: on {n} assistant tokens of {len(test)} held-out teacher conversations, the same likeliest token {same / n:.1%}; "
      f"the big model's chance on the small one's pick: mean {probs.mean():.3f}, median {probs.median():.3f} (what sampling at 1.0 would accept it with)")
