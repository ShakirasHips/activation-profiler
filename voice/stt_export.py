"""Moonshine tiny (UsefulSensors, MIT; 27M parameters) for the page's own runner (front-end/chat/voice-wasm/, `Stt`):
voice mode's speech recogniser, which on the ONNX runtime took 344 MB of a phone's memory. Writes stt.bin, the
weights in a fixed order with every matrix at int8 (a scale per row), and stt-selftest.json: recorded speech with the
tokens greedy decoding gives from the rounded weights in PyTorch, which front-end/chat/stt-selftest.mjs checks the
runner against.

stt.bin: "STT1", 10 little-endian u32s (vocab, width, heads, encoder layers, decoder layers, MLP width, rotary
dimensions, rotary base as f32 bits, positions, tokens), then:
- the audio front end: conv1 [288, 127] (no bias), the GroupNorm's weight and bias, conv2 [576, 7, 288] and bias,
  conv3 [288, 3, 576] and bias (convolutions as [out, kernel, in], so one over time-major rows reads a contiguous run);
- each encoder layer: the attention's norm, q, k, v and o [288, 288] (no biases), the MLP's norm, fc1 [1152, 288] and
  bias, fc2 [288, 1152] and bias; the encoder's final norm;
- the token embedding [32768, 288], which is also the output layer;
- each decoder layer: its norm, self-attention q, k, v, o, the cross-attention's norm and q, k, v, o, the MLP's norm,
  fc1 [2304, 288] (value and gate halves) and bias, fc2 [288, 1152] and bias; the decoder's final norm;
- the tokens' text: for each, a u16 length and its UTF-8 (SentencePiece pieces: ▁ for a space, <0xNN> for a byte).
Norms are LayerNorms without a bias. A matrix is its int8 values, padding to 4 bytes, then an f32 scale per row.

    runs/tts-venv312/bin/python -I voice/stt_export.py runs/voice/web [speech.wav ...]
"""
import json, math, os, struct, sys, wave

import numpy as np
import torch
from transformers import MoonshineForConditionalGeneration, AutoTokenizer

REPO, REVISION = "UsefulSensors/moonshine-tiny", None


def round8(w):
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(1).clamp(min=1e-12) / 127
    q = torch.round(flat / scale[:, None]).clamp(-127, 127)
    return q.to(torch.int8), scale, (q * scale[:, None]).reshape(w.shape)


def tensors(m):
    """(tensor, is_matrix) in the order the runner reads them."""
    e, d = m.model.encoder, m.model.decoder
    conv = lambda w: w.permute(0, 2, 1).contiguous()
    out = [(e.conv1.weight[:, 0, :], True), (e.groupnorm.weight, False), (e.groupnorm.bias, False),
           (conv(e.conv2.weight), True), (e.conv2.bias, False), (conv(e.conv3.weight), True), (e.conv3.bias, False)]
    for l in e.layers:
        a = l.self_attn
        out += [(l.input_layernorm.weight, False), (a.q_proj.weight, True), (a.k_proj.weight, True), (a.v_proj.weight, True),
                (a.o_proj.weight, True), (l.post_attention_layernorm.weight, False), (l.mlp.fc1.weight, True), (l.mlp.fc1.bias, False),
                (l.mlp.fc2.weight, True), (l.mlp.fc2.bias, False)]
    out += [(e.layer_norm.weight, False), (d.embed_tokens.weight, True)]
    for l in d.layers:
        s, c = l.self_attn, l.encoder_attn
        out += [(l.input_layernorm.weight, False), (s.q_proj.weight, True), (s.k_proj.weight, True), (s.v_proj.weight, True),
                (s.o_proj.weight, True), (l.post_attention_layernorm.weight, False), (c.q_proj.weight, True), (c.k_proj.weight, True),
                (c.v_proj.weight, True), (c.o_proj.weight, True), (l.final_layernorm.weight, False), (l.mlp.fc1.weight, True),
                (l.mlp.fc1.bias, False), (l.mlp.fc2.weight, True), (l.mlp.fc2.bias, False)]
    out += [(d.norm.weight, False)]
    return [(t.detach().float(), mat) for t, mat in out]


def rounded(m):
    """The model with every matrix (and the tied embedding) rounded as stt.bin stores it."""
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Embedding)) and mod.weight.dim() >= 2:
                mod.weight.copy_(round8(mod.weight)[2])
    return m


def audio(path):
    w = wave.open(path)
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if w.getnchannels() > 1:
        a = a.reshape(-1, w.getnchannels()).mean(1)
    rate = w.getframerate()
    if rate != 16000:
        t = np.arange(0, len(a) * 16000 // rate) * rate / 16000
        a = np.interp(t, np.arange(len(a)), a).astype(np.float32)
    return a


@torch.no_grad()
def transcribe(m, a):
    x = torch.from_numpy(a)[None]
    n = math.ceil(len(a) / 16000 * 6.5) + 4  # as voice-worker.js limits it
    return m.generate(x, max_new_tokens=n, do_sample=False, num_beams=1)[0].tolist()


def main():
    out, clips = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(8)
    m = MoonshineForConditionalGeneration.from_pretrained(REPO, revision=REVISION).eval()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    c = m.config
    head_dim = c.hidden_size // c.num_attention_heads
    rope = getattr(c, "rope_parameters", None) or {"partial_rotary_factor": c.partial_rotary_factor, "rope_theta": c.rope_theta}
    rot, theta = int(head_dim * rope.get("partial_rotary_factor", 1.0)), rope["rope_theta"]
    pieces = [tok.convert_ids_to_tokens(i) or "" for i in range(c.vocab_size)]
    plain = {i: transcribe(m, audio(p)) for i, p in enumerate(clips)}
    m = rounded(m)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "stt.bin"), "wb") as f:
        f.write(b"STT1" + struct.pack("<10I", c.vocab_size, c.hidden_size, c.num_attention_heads, c.encoder_num_hidden_layers,
                                     c.decoder_num_hidden_layers, c.intermediate_size, rot,
                                     struct.unpack("<I", struct.pack("<f", theta))[0], c.max_position_embeddings, len(pieces)))
        for t, mat in tensors(m):
            if mat:
                q, scale, _ = round8(t)
                f.write(q.numpy().tobytes())
                f.write(b"\0" * (-f.tell() % 4))
                f.write(scale.numpy().astype("<f4").tobytes())
            else:
                f.write(t.numpy().astype("<f4").tobytes())
        for p in pieces:
            b = p.encode()
            f.write(struct.pack("<H", len(b)) + b)
    cases = []
    for i, p in enumerate(clips):
        a = audio(p)
        ids = transcribe(m, a)
        text = tok.decode(ids, skip_special_tokens=True)
        same = "same" if ids == plain[i] else f"f32 says: {tok.decode(plain[i], skip_special_tokens=True)!r}"
        print(f"{os.path.basename(p)}: {len(a) / 16000:.1f} s, {len(ids)} tokens: {text!r} (int8; {same})")
        cases.append({"audio": [round(float(v), 6) for v in a], "ids": ids, "text": text})
    with open(os.path.join(out, "stt-selftest.json"), "w") as f:
        json.dump({"cases": cases}, f)
    print(f"wrote {out}/stt.bin ({os.path.getsize(os.path.join(out, 'stt.bin')) / 1e6:.1f} MB) and stt-selftest.json")


if __name__ == "__main__":
    main()
