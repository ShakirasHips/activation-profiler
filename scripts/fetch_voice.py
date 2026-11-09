"""The chat's voice models, from Hugging Face at pinned revisions, into the site (runs/site/models/) for the page's
voice mode: Kokoro-82M at 8 bits (speech, Apache-2.0), Moonshine tiny at 8 bits (speech to text, MIT) and Silero
VAD (when someone is speaking, MIT); and the student voice distilled from Kokoro, which the page speaks with, from
runs/voice/web (voice/export.py's voice.bin, voice/lexicon.py's lexicon.txt.gz and voice/vad_export.py's vad.bin,
Silero VAD, and voice/stt_export.py's stt.bin, Moonshine tiny, for the page's own runner) if it is there. Each goes in a folder named by a hash of its files, so browsers and CloudFront
keep it for good, and models/voice.json names them (checked on every load, as base.json is).

    python3 -I scripts/fetch_voice.py [runs/site]
"""
import hashlib, json, os, shutil, sys, urllib.request

# name: (repo, revision, files, what the page reads)
MODELS = {
    "kokoro-82m": ("onnx-community/Kokoro-82M-v1.0-ONNX", "1939ad2a8e416c0acfeecc08a694d14ef25f2231",
                   ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx",
                    "voices/af_heart.bin", "voices/am_michael.bin"]),
    "moonshine-tiny": ("onnx-community/moonshine-tiny-ONNX", "a6da1241cd305dcd64eab1edbd615f2bb9aabb95",
                       ["config.json", "generation_config.json", "preprocessor_config.json", "special_tokens_map.json",
                        "tokenizer.json", "tokenizer_config.json", "onnx/encoder_model_quantized.onnx",
                        "onnx/decoder_model_merged_quantized.onnx"]),
    "silero-vad": ("onnx-community/silero-vad", "e71cae966052b992a7eca6b17738916ce0eca4ec", ["onnx/model.onnx"]),
}


def fetch(repo, rev, path, dest):
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(dest + ".part", dest)


def main():
    site = sys.argv[1] if len(sys.argv) > 1 else "runs/site"
    work = os.path.join("runs", "voice-models")
    names = {}
    for name, (repo, rev, files) in MODELS.items():
        src = os.path.join(work, name, rev)
        h = hashlib.sha256()
        for path in files:
            dest = os.path.join(src, path)
            if not os.path.exists(dest):
                print(f"{name}: {path}", flush=True)
                fetch(repo, rev, path, dest)
            h.update(path.encode())
            with open(dest, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
        folder = f"{name}-{h.hexdigest()[:16]}"
        out = os.path.join(site, "models", folder)
        if not os.path.isdir(out):
            shutil.copytree(src, out)
        names[name] = f"models/{folder}"
        size = sum(os.path.getsize(os.path.join(src, p)) for p in files)
        print(f"{name}: {names[name]} ({size / 1e6:.1f} MB)")
    # The student voice (voice.bin and its lexicon) in one folder, the speech detector and recogniser (vad.bin,
    # stt.bin) in another, each named by its own files: a new voice or lexicon is then 16 MB to download again, not
    # the 45 MB of all four (2026-11-09).
    student = os.path.join("runs", "voice", "web")
    groups = {"student-voice": ["voice.bin", "lexicon.txt.gz"], "voice-listen": ["vad.bin", "stt.bin"]}
    if all(os.path.exists(os.path.join(student, f)) for fs in groups.values() for f in fs):
        for name, files in groups.items():
            h = hashlib.sha256()
            for path in files:
                h.update(path.encode())
                with open(os.path.join(student, path), "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        h.update(block)
            folder = f"{name}-{h.hexdigest()[:16]}"
            out = os.path.join(site, "models", folder)
            if not os.path.isdir(out):
                os.makedirs(out)
                for path in files:
                    shutil.copy(os.path.join(student, path), out)
            names[name] = f"models/{folder}"
            print(f"{name}: {names[name]} ({sum(os.path.getsize(os.path.join(student, p)) for p in files) / 1e6:.1f} MB)")
    voice = {
        "tts": names["kokoro-82m"], "voices": {"af_heart": "Heart (US, female)", "am_michael": "Michael (US, male)"},
        "voice": "af_heart", "stt": names["moonshine-tiny"], "vad": f"{names['silero-vad']}/onnx/model.onnx",
    }
    if "student-voice" in names:
        voice["student"] = names["student-voice"]
        # The page's own runner reads vad_wasm and stt_wasm; `vad` and `stt` (for the ONNX runtime) stay for pages
        # loaded before it.
        voice["vad_wasm"] = f"{names['voice-listen']}/vad.bin"
        voice["stt_wasm"] = f"{names['voice-listen']}/stt.bin"
    with open(os.path.join(site, "models", "voice.json"), "w") as f:
        json.dump(voice, f, indent=1)
        f.write("\n")
    print(f"wrote {site}/models/voice.json")


if __name__ == "__main__":
    main()
