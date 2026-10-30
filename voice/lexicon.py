"""The student voice's pronunciations for the page (front-end/chat/g2p.js): misaki's US dictionaries (Apache-2.0),
which Kokoro and the student's training data used, plus the words they don't have that the training data's
converter (misaki with eSpeak NG as its fallback) said otherwise, worked out here so the page needs no eSpeak (it
is GPL-3.0). Those words are the commonest unknown ones in the chat's kind of text: every domain's teacher answers
and the first --real-mb of data/real_train.txt.

    runs/tts-venv312/bin/python -I voice/lexicon.py runs/voice/web/lexicon.txt.gz [--extra 40000]

Writes, gzipped, a line of JSON ({"vocab": {phoneme: Kokoro's id}}), then the dictionaries "gold", "silver" and
"extra", each a line "#<name>" and then its words as "word<TAB>phonemes" lines, sorted by UTF-16 code units, so the
page searches the text as it is (a phone's tab can't spare the 50 MB the words take as JavaScript objects). A word
whose pronunciation depends on its part of speech has a JSON object for phonemes.
"""
import argparse, collections, glob, gzip, importlib.resources, json, re

from huggingface_hub import hf_hub_download
from misaki import data, en, espeak
from misaki.token import MToken

WORD = re.compile(r"[A-Za-z][A-Za-z']*[A-Za-z]|[A-Za-z]")


def words(real_mb):
    count = collections.Counter()
    for path in sorted(glob.glob("data/teacher/*/*.jsonl")):
        for line in open(path):
            for turn in json.loads(line)["messages"]:
                count.update(WORD.findall(turn["content"]))
    with open("data/real_train.txt", encoding="utf-8", errors="ignore") as f:
        count.update(WORD.findall(f.read(real_mb << 20)))
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--extra", type=int, default=40000, help="the most unknown words to add")
    ap.add_argument("--real-mb", type=int, default=60)
    ap.add_argument("--min-count", type=int, default=3)
    args = ap.parse_args()
    lex = en.Lexicon(british=False)
    fallback = espeak.EspeakFallback(british=False)
    gold = json.load(importlib.resources.open_text(data, "us_gold.json"))
    silver = json.load(importlib.resources.open_text(data, "us_silver.json"))
    extra, seen = {}, 0
    for w, n in words(args.real_mb).most_common():
        if n < args.min_count or len(extra) >= args.extra:
            break
        seen += 1
        tk = MToken(text=w, tag="NN", whitespace="", _=MToken.Underscore(is_head=True, num_flags="", prespace=False))
        if lex(tk, en.TokenContext())[0] is not None:
            continue
        ps, _ = fallback(tk)
        if ps:
            extra[w] = ps
    vocab = json.load(open(hf_hub_download("hexgrad/Kokoro-82M", "config.json")))["vocab"]
    with gzip.open(args.out, "wt", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"vocab": vocab}, ensure_ascii=False) + "\n")
        for name, d in (("gold", gold), ("silver", silver), ("extra", extra)):
            f.write(f"#{name}\n")
            for k in sorted(d, key=lambda k: k.encode("utf-16-be")):
                assert "\t" not in k and "\n" not in k
                v = d[k]
                f.write(f"{k}\t{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n")
    print(f"{len(gold)} gold and {len(silver)} silver words, {len(extra)} more from eSpeak (of {seen} common words)")


if __name__ == "__main__":
    main()
