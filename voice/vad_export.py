"""Silero VAD v5 (MIT) for the page's own runner (front-end/chat/voice-wasm/, `Vad`): its 16 kHz weights out of the
ONNX file (scripts/fetch_voice.py's), in a fixed order, and a self-test of speech probabilities from onnxruntime that
front-end/chat/vad-selftest.mjs checks the runner against. The ONNX runtime took 115-148 MB of a phone's memory to
run this 2 MB model; the runner takes almost none.

vad.bin: "VAD1", then f32s: the STFT basis [258, 256], the four encoder convolutions' weights [out, in, 3] and biases
(129 -> 128, stride 1; 128 -> 64, stride 2; 64 -> 64, stride 2; 64 -> 128, stride 1), the LSTM's input and recurrent
weights [512, 128] (gates in ONNX's order: input, output, forget, cell) and their summed biases [512], and the output
layer's weights [128] and bias.

    pip install onnx onnxruntime numpy   # in any environment
    python -I voice/vad_export.py runs/voice-models/silero-vad/<rev>/onnx/model.onnx runs/voice/web [speech.wav]
"""
import json, os, struct, sys, wave

import numpy as np
import onnx
from onnx import numpy_helper


def weights(path):
    m = onnx.load(path)
    branch = [a.g for a in [n for n in m.graph.node if n.op_type == "If"][0].attribute if a.name == "then_branch"][0]
    w = {}

    def collect(g):
        for i in g.initializer:
            w[i.name.split("__")[-1]] = numpy_helper.to_array(i)
        for n in g.node:
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    collect(a.g)

    collect(branch)
    assert w["/Cast_output_0"].tolist() == [0, 0, 0, 64] and w["stft.forward_basis_buffer"].shape == (258, 1, 256)
    lstm = [w[f"/Unsqueeze_{i}_output_0_subg_96_sub_graph2"] for i in (7, 8, 9)]
    out = [w["stft.forward_basis_buffer"][:, 0, :]]
    for i in range(4):
        out += [w[f"encoder.{i}.reparam_conv.weight"], w[f"encoder.{i}.reparam_conv.bias"]]
    out += [lstm[0][0], lstm[1][0], lstm[2][0][:512] + lstm[2][0][512:], w["decoder.decoder.2.weight"][0, :, 0], w["decoder.decoder.2.bias"]]
    return [np.ascontiguousarray(x, np.float32) for x in out]


def main():
    model, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "vad.bin"), "wb") as f:
        f.write(b"VAD1")
        for x in weights(model):
            f.write(x.astype("<f4").tobytes())
    # The self-test: frames of speech (or noise) as the worker feeds them, 64 samples of the one before and 512 new,
    # with onnxruntime's probability for each, the state carried over.
    import onnxruntime as ort
    if len(sys.argv) > 3:
        w = wave.open(sys.argv[3])
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        a = a[:: w.getframerate() // 16000]
    else:
        a = np.random.default_rng(0).normal(0, 0.05, 16000 * 4).astype(np.float32)
    sess = ort.InferenceSession(model)
    state, ctx, frames, probs = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32), [], []
    for k in range(0, min(len(a), 16000 * 8) - 512, 512):
        x = np.concatenate([ctx, a[k:k + 512]]).astype(np.float32)
        o, state = sess.run(None, {"input": x[None], "state": state, "sr": np.array(16000, np.int64)})
        frames.append([round(float(v), 6) for v in a[k:k + 512]])
        probs.append(float(o[0, 0]))
        ctx = x[-64:]
    with open(os.path.join(out, "vad-selftest.json"), "w") as f:
        json.dump({"frames": frames, "probs": probs}, f)
    print(f"wrote {out}/vad.bin ({os.path.getsize(os.path.join(out, 'vad.bin')) / 1e6:.2f} MB) and vad-selftest.json ({len(probs)} frames, {sum(p > 0.5 for p in probs)} speech)")


if __name__ == "__main__":
    main()
