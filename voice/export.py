"""Exports the student voice (student.py) for the browser runner (front-end/chat/voice-wasm/): voice.bin, the
weights in a fixed order, and selftest.json, phoneme ids with the audio PyTorch makes from them, which
front-end/chat/voice-selftest.mjs checks the runner against.

voice.bin: "VOX1", then 12 little-endian u32s (vocab, dim, layers, heads, ff hidden, prosody layers, decoder dim,
decoder layers, ConvNeXt mult, n_fft, hop, positions), then the tensors in the order of `tensors()`. A matrix (a
linear layer or a convolution's weight, as [out, kernel, in] so a convolution over time-major rows reads a
contiguous run of rows) is stored as int8 with an f32 scale per output row; every
other tensor (biases, norms, depthwise kernels, the embedding and positions) as f32. Each tensor is 4-byte aligned.

    runs/tts-venv312/bin/python -I voice/export.py runs/voice/v1/student.pt runs/voice/web [--compare]

--compare scores the rounded weights against the stored ones on held-out clips: mel L1 to Kokoro with Kokoro's
timing (as training's checks), and the SNR of the rounded student's audio against the unrounded one's.
"""
import argparse, glob, json, os, struct, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from student import Student  # noqa: E402


def tensors(m):
    """(name, tensor, is_matrix) in the order the runner reads them. Convolution weights are [out, kernel, in]."""
    conv = lambda w: w.permute(0, 2, 1).contiguous()
    out = [("embed", m.embed.weight, False), ("pos", m.pos, False)]
    for i, b in enumerate(m.blocks):
        out += [(f"b{i}.n1.w", b.n1.weight, False), (f"b{i}.n1.b", b.n1.bias, False), (f"b{i}.qkv.w", b.qkv.weight, True),
                (f"b{i}.qkv.b", b.qkv.bias, False), (f"b{i}.o.w", b.o.weight, True), (f"b{i}.o.b", b.o.bias, False),
                (f"b{i}.n2.w", b.n2.weight, False), (f"b{i}.n2.b", b.n2.bias, False), (f"b{i}.ff1.w", conv(b.ff1.weight), True),
                (f"b{i}.ff1.b", b.ff1.bias, False), (f"b{i}.ff2.w", conv(b.ff2.weight), True), (f"b{i}.ff2.b", b.ff2.bias, False)]
    out += [("norm.w", m.norm.weight, False), ("norm.b", m.norm.bias, False)]
    for i in (0, 2, 4):
        out += [(f"dur{i}.w", conv(m.dur[i].weight), True), (f"dur{i}.b", m.dur[i].bias, False)]
    out += [("hop_in.w", conv(m.hop_in.weight), True), ("hop_in.b", m.hop_in.bias, False)]

    def convnext(name, c):
        return [(f"{name}.dw.w", c.dw.weight[:, 0, :], False), (f"{name}.dw.b", c.dw.bias, False), (f"{name}.norm.w", c.norm.weight, False),
                (f"{name}.norm.b", c.norm.bias, False), (f"{name}.up.w", c.up.weight, True), (f"{name}.up.b", c.up.bias, False),
                (f"{name}.down.w", c.down.weight, True), (f"{name}.down.b", c.down.bias, False), (f"{name}.gamma", c.gamma, False)]

    for i, c in enumerate(m.prosody):
        out += convnext(f"p{i}", c)
    out += [("prosody_out.w", conv(m.prosody_out.weight), True), ("prosody_out.b", m.prosody_out.bias, False)]
    out += [("dec_in.w", conv(m.dec_in.weight), True), ("dec_in.b", m.dec_in.bias, False),
            ("dec_norm.w", m.dec_norm.weight, False), ("dec_norm.b", m.dec_norm.bias, False)]
    for i, c in enumerate(m.dec):
        out += convnext(f"d{i}", c)
    out += [("dec_out_norm.w", m.dec_out_norm.weight, False), ("dec_out_norm.b", m.dec_out_norm.bias, False),
            ("head.w", m.head.weight, True), ("head.b", m.head.bias, False)]
    return [(n, t.detach().float(), mat) for n, t, mat in out]


def round8(w):
    """int8 weights with an f32 scale per output row, and the weights they stand for."""
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(1).clamp(min=1e-12) / 127
    q = torch.round(flat / scale[:, None]).clamp(-127, 127)
    return q.to(torch.int8), scale, (q * scale[:, None]).reshape(w.shape)


def write(m, path, bits):
    b = m.blocks[0]
    header = [m.embed.num_embeddings, m.embed.embedding_dim, len(m.blocks), b.heads, b.ff1.out_channels, len(m.prosody),
              m.dec_in.out_channels, len(m.dec), m.dec[0].up.out_features // m.dec[0].up.in_features, 1200, 300, m.pos.shape[0]]
    with open(path, "wb") as f:
        f.write(b"VOX1" + struct.pack("<12I", *header))
        for name, t, mat in tensors(m):
            if mat and bits == 8:
                q, scale, _ = round8(t)
                f.write(q.numpy().tobytes())
                f.write(b"\0" * (-f.tell() % 4))
                f.write(scale.numpy().astype("<f4").tobytes())
            else:
                f.write(t.numpy().astype("<f4").tobytes())


def rounded(m):
    """A copy of the student with every matrix rounded as voice.bin stores it at 8 bits."""
    r = Student()
    r.load_state_dict(m.state_dict())
    with torch.no_grad():
        for mod in r.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d)) and not (isinstance(mod, torch.nn.Conv1d) and mod.groups > 1):
                mod.weight.copy_(round8(mod.weight)[2])
    return r.eval()


EVAL = "runs/tts-data/eval"


def eval_clips(n):
    sys.path.insert(0, os.path.dirname(__file__))
    from train import load
    return load(EVAL)[:n]


def compare(m, n=40):
    from train import Spectra, evaluate
    clips = eval_clips(n)
    spectra = Spectra()
    r = rounded(m)
    a, b = evaluate(m, spectra, clips, "cpu"), evaluate(r, spectra, clips, "cpu")
    snr = []
    with torch.no_grad():
        for ids, *_ in clips[:10]:
            x = torch.from_numpy(ids.astype(np.int64))
            keep = torch.ones_like(x[None], dtype=torch.bool)
            dur = torch.clamp(torch.round(torch.expm1(m.encode(x[None], keep)[1])), min=1).long()
            y, z = (s.decode(*s.predict_prosody(s.regulate(s.encode(x[None], keep)[0], dur)))[0] for s in (m, r))
            snr.append(10 * torch.log10(y.square().sum() / (y - z).square().sum()).item())
    print(f"stored: mel {a['mel']:.4f}  stft {a['stft']:.4f}  f0 {a['f0_hz']:.2f} Hz   int8: mel {b['mel']:.4f}  stft {b['stft']:.4f}  "
          f"f0 {b['f0_hz']:.2f} Hz   int8 against stored, SNR {np.mean(snr):.1f} dB (min {min(snr):.1f})")


def selftest(m, path, bits, n=3):
    """Phoneme ids of a few held-out clips and the student's audio for them, as the runner should make it."""
    r = rounded(m) if bits == 8 else m
    cases = []
    with torch.no_grad():
        for ids, *_ in eval_clips(n):
            x = torch.from_numpy(ids.astype(np.int64))
            keep = torch.ones_like(x[None], dtype=torch.bool)
            _, logdur = r.encode(x[None], keep)
            y = r.speak(x)
            cases.append({"ids": ids.tolist(), "logdur": [round(v, 5) for v in logdur[0].tolist()],
                          "audio": [round(v, 5) for v in y.tolist()]})
    with open(path, "w") as f:
        json.dump({"bits": bits, "cases": cases}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--eval", default="runs/tts-data/eval", help="the held-out clips --compare reads (a voice's own tts_data.py --eval)")
    args = ap.parse_args()
    global EVAL
    EVAL = args.eval
    torch.set_num_threads(8)
    m = Student()
    m.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    m.eval()
    if args.compare:
        compare(m)
    os.makedirs(args.out, exist_ok=True)
    write(m, os.path.join(args.out, "voice.bin"), 8)
    selftest(m, os.path.join(args.out, "selftest.json"), 8)
    print(f"wrote {args.out}/voice.bin ({os.path.getsize(os.path.join(args.out, 'voice.bin')) / 1e6:.1f} MB) and selftest.json")


if __name__ == "__main__":
    main()
