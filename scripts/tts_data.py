"""Training data for a small student voice distilled from Kokoro-82M: Kokoro reads spoken-style text and, for each
clip, its phonemes, how many frames it held each one, its pitch (F0) and loudness (N) curves and the audio are
saved, so the student can learn each stage from Kokoro's own.

The text is the chat's kind of reply: the teacher's answers in data/teacher/<domain>/ (train.jsonl, or eval.jsonl
for the held-out set) said as speech (Markdown dropped, as the page's speech-text.js does), cut into clips of one to
three sentences, smalltalk weighted up since conversation is what voice mode is for. Phonemes come from Kokoro's
own text converter (misaki), which Kokoro was trained with.

    runs/tts-venv312/bin/python -I scripts/tts_data.py --hours 10 --out runs/tts-data/train
    runs/tts-venv312/bin/python -I scripts/tts_data.py --eval --clips 300 --out runs/tts-data/eval

Writes shards of 256 clips (shard-NNNN.npz) and resumes after the last one written.
"""
import argparse, glob, json, os, random, re, time

import numpy as np
import torch
from kokoro import KPipeline

RATE = 24000
LONGEST = 240  # characters a clip


def spoken(markdown):
    """A reply in Markdown as plain sentences: code blocks, list markers, headings, emphasis and links dropped."""
    text = re.sub(r"```.*?(```|$)", " ", markdown, flags=re.S)
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(#{1,6}\s+|\d+[.)]\s+|[-*+]\s+|>\s?)", "", line)
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"https?://\S+", "a link", line)
        line = re.sub(r"(\*\*|__|`)", "", line)
        line = re.sub(r"(^|[^\w*])[*_](?=\S)([^*_]*?\S)[*_](?![\w*])", r"\1\2", line).strip()
        if not re.search(r"\w", line):
            continue
        if not re.search(r"[.!?…:;,][\"')\]]*$", line):
            line += "."
        out.append(line)
    sentences = []
    for line in out:
        sentences += [s for s in re.split(r"(?<=[.!?…])\s+(?=[\"'(]?[A-Z0-9])", line) if s.strip()]
    return sentences


def clips(sentences, rng):
    """Sentences grouped into clips of one to three, at most LONGEST characters."""
    out, i = [], 0
    while i < len(sentences):
        n, clip = rng.choice([1, 1, 2, 2, 3]), sentences[i]
        i += 1
        while n > 1 and i < len(sentences) and len(clip) + 1 + len(sentences[i]) <= LONGEST:
            clip += " " + sentences[i]
            i += 1
            n -= 1
        if 8 <= len(clip) <= LONGEST:
            out.append(clip)
    return out


def texts(split, rng):
    """Clips of every domain's answers, smalltalk three times over, shuffled."""
    out = []
    for path in sorted(glob.glob(f"data/teacher/*/{split}.jsonl")):
        domain = path.split("/")[-2]
        weight = 3 if domain == "smalltalk" else 1
        for line in open(path):
            for turn in json.loads(line)["messages"]:
                if turn["role"] == "assistant":
                    out += clips(spoken(turn["content"]), rng) * weight
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--clips", type=int, default=0, help="stop after this many clips (instead of --hours)")
    ap.add_argument("--eval", action="store_true", help="the held-out answers (eval.jsonl)")
    ap.add_argument("--voice", default="af_heart", help="a Kokoro voice, or a blend of them: af_sky:0.7,af_nicole:0.3 (each voicepack weighted)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = random.Random(args.seed)
    todo = texts("eval" if args.eval else "train", rng)
    pipe = KPipeline(lang_code="a", device="cuda", repo_id="hexgrad/Kokoro-82M")
    model = pipe.model
    if ":" in args.voice:
        # A blend: each stock voicepack (its style vector for every length) weighted, then summed.
        parts = [(name, float(w)) for name, w in (p.split(":") for p in args.voice.split(","))]
        voice = sum(w * pipe.load_voice(name) for name, w in parts).to("cuda")
    else:
        voice = pipe.load_voice(args.voice).to("cuda")

    # Kokoro's own stages, from its forward_with_tokens: durations, then pitch and loudness, then the audio.
    captured = {}
    f0n = model.predictor.F0Ntrain
    def capture_f0n(en, s):
        F0, N = f0n(en, s)
        captured["f0"], captured["n"] = F0, N
        return F0, N
    model.predictor.F0Ntrain = capture_f0n

    shards = sorted(glob.glob(os.path.join(args.out, "shard-*.npz")))
    done = 256 * len(shards)
    seconds = sum(float(np.load(s)["seconds"].sum()) for s in shards)
    print(f"{len(todo)} clips of text; resuming after {done} clips ({seconds / 3600:.2f} h)", flush=True)
    batch, t0 = [], time.time()
    for text in todo[done:]:
        if (args.clips and done + len(batch) >= args.clips) or (not args.clips and seconds >= args.hours * 3600):
            break
        phonemes, _ = pipe.g2p(text)
        ids = [i for i in map(model.vocab.get, phonemes) if i is not None]
        if not ids or len(ids) + 2 > model.context_length:
            continue
        ref = voice[len(ids) - 1]
        with torch.no_grad():
            out = model(phonemes, ref, return_output=True)
        audio = out.audio.numpy()
        dur = out.pred_dur.numpy().astype(np.int16)
        f0 = captured["f0"].squeeze(0).float().cpu().numpy()
        n = captured["n"].squeeze(0).float().cpu().numpy()
        batch.append(dict(text=text, phonemes=phonemes, ids=np.array([0, *ids, 0], np.int16), dur=dur, f0=f0.astype(np.float16),
                          n=n.astype(np.float16), audio=(np.clip(audio, -1, 1) * 32767).astype(np.int16)))
        seconds += len(audio) / RATE
        if len(batch) == 256:
            write(args.out, len(shards), batch)
            shards.append(None)
            done += len(batch)
            batch = []
            print(f"{done} clips, {seconds / 3600:.2f} h of speech, {(time.time() - t0) / 60:.1f} min", flush=True)
    if batch:
        write(args.out, len(shards), batch)
        done += len(batch)
    print(f"done: {done} clips, {seconds / 3600:.2f} h", flush=True)


def write(out, k, batch):
    """A shard: every clip's arrays end to end, with where each starts."""
    def joined(key):
        parts = [b[key] for b in batch]
        starts = np.cumsum([0] + [len(p) for p in parts])
        return np.concatenate(parts), starts
    arrays = {}
    for key in ("ids", "dur", "f0", "n", "audio"):
        arrays[key], arrays[f"{key}_at"] = joined(key)
    arrays["text"] = np.array([b["text"] for b in batch])
    arrays["phonemes"] = np.array([b["phonemes"] for b in batch])
    arrays["seconds"] = np.array([len(b["audio"]) / RATE for b in batch], np.float32)
    np.savez(os.path.join(out, f"shard-{k:04d}.npz.part.npz"), **arrays)
    os.replace(os.path.join(out, f"shard-{k:04d}.npz.part.npz"), os.path.join(out, f"shard-{k:04d}.npz"))


if __name__ == "__main__":
    main()
