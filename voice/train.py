"""Trains the student voice (student.py) on Kokoro's speech (scripts/tts_data.py).

Each step runs the encoder over whole clips and decodes a random window of each (WINDOW frames, 1.6 s) with
Kokoro's own durations, pitch and loudness, so the student's audio lines up with Kokoro's sample for sample.
Losses: log(1 + frames) for the durations, pitch and loudness against Kokoro's curves, and for the audio a mel
spectrogram L1 and multi-resolution STFT losses (spectral convergence and log magnitude). From --gan-from on, a
multi-period discriminator (HiFi-GAN) and a multi-resolution spectrogram discriminator (UnivNet, as Vocos uses)
are added, with least-squares adversarial and feature-matching losses: without them the phase is guessed and the
voice sounds metallic.

Every --check steps it scores the held-out clips (with Kokoro's timing: mel L1 and log-STFT distance to Kokoro's
audio; and the duration and pitch errors), writes a few of them to <out>/samples-<step>/ (Kokoro, the student
with Kokoro's timing, the student on its own), and saves <out>/student.pt (and <out>/best.pt by mel L1).

    runs/tts-venv312/bin/python -I voice/train.py --out runs/voice/s1 --steps 100000 --gan-from 20000
"""
import argparse, glob, math, os, random, sys, time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from student import FRAME, HOP, RATE, Student, params  # noqa: E402

WINDOW = 64  # frames decoded a clip a step (1.6 s)


def load(folder):
    """Every clip of every shard: (ids, dur, f0, n, audio) as numpy arrays."""
    clips = []
    for path in sorted(glob.glob(os.path.join(folder, "shard-*.npz"))):
        # Each z[key] reads and decompresses the whole array again, so read each once: a slice of z[key] per clip
        # kept a full copy of the shard alive for every clip and filled RAM and swap.
        with np.load(path) as z:
            keys = ("ids", "dur", "f0", "n", "audio")
            arrays = {k: z[k] for k in keys}
            at = {k: z[f"{k}_at"] for k in keys}
            count = len(z["seconds"])
        for i in range(count):
            clips.append(tuple(arrays[k][at[k][i]:at[k][i + 1]] for k in keys))
    return clips


def batch(clips, device, window=WINDOW):
    """Padded phonemes and durations, and for each clip a random window of its hops' pitch and loudness and audio."""
    B, T = len(clips), max(len(c[0]) for c in clips)
    ids = torch.zeros(B, T, dtype=torch.long)
    dur = torch.zeros(B, T, dtype=torch.long)
    starts, f0n, audio = [], [], []
    for b, (i, d, f0, n, a) in enumerate(clips):
        ids[b, : len(i)] = torch.from_numpy(i.astype(np.int64))
        dur[b, : len(d)] = torch.from_numpy(d.astype(np.int64))
        frames = int(d.sum())
        w = min(window, frames)
        s = random.randint(0, frames - w)
        starts.append(s)
        pitch = torch.from_numpy(f0[2 * s : 2 * (s + w)].astype(np.float32)) / 100
        loud = torch.from_numpy(n[2 * s : 2 * (s + w)].astype(np.float32))
        f0n.append(F.pad(torch.stack([pitch, loud]), (0, 2 * (window - w))))
        audio.append(F.pad(torch.from_numpy(a[s * FRAME : (s + w) * FRAME].astype(np.float32) / 32767), (0, (window - w) * FRAME)))
    lengths = [min(window, int(c[1].sum())) for c in clips]
    return ids.to(device), dur.to(device), starts, lengths, torch.stack(f0n).to(device), torch.stack(audio).to(device)


def mel_filters(n_fft, n_mels, rate, fmin=0.0, fmax=None):
    """A triangular mel filterbank (HTK's mel scale), (n_mels, n_fft // 2 + 1)."""
    fmax = fmax or rate / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = hz(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    freqs = np.linspace(0, rate / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for m in range(n_mels):
        lo, mid, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return torch.from_numpy(fb)


class Spectra(nn.Module):
    """Log-mel spectrograms (100 bands, n_fft 1024, hop 256, as Vocos) and multi-resolution STFT losses."""

    RES = [(512, 128), (1024, 256), (2048, 512)]

    def __init__(self):
        super().__init__()
        self.register_buffer("fb", mel_filters(1024, 100, RATE), persistent=False)
        for n, _ in self.RES:
            self.register_buffer(f"w{n}", torch.hann_window(n), persistent=False)

    def mag(self, y, n, hop):
        return torch.stft(y, n, hop, window=getattr(self, f"w{n}"), return_complex=True).abs()

    def mel(self, y):
        return torch.log(torch.clamp(self.fb @ self.mag(y, 1024, 256), min=1e-5))

    def stft_loss(self, y, t):
        loss = 0
        for n, hop in self.RES:
            a, b = self.mag(y, n, hop), self.mag(t, n, hop)
            loss = loss + torch.norm(b - a) / torch.norm(b).clamp(min=1e-5) + F.l1_loss(torch.log(a.clamp(min=1e-5)), torch.log(b.clamp(min=1e-5)))
        return loss / len(self.RES)


class PeriodDisc(nn.Module):
    """HiFi-GAN's discriminator for one period: the audio folded into rows of `period` samples."""

    def __init__(self, period):
        super().__init__()
        self.period = period
        ch = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList([nn.utils.parametrizations.weight_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3 if i < 4 else 1, 1), padding=(2, 0))) for i in range(5)])
        self.out = nn.utils.parametrizations.weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x):
        B, T = x.shape
        if T % self.period:
            x = F.pad(x, (0, self.period - T % self.period), mode="reflect")
        x = x.view(B, 1, -1, self.period)
        feats = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            feats.append(x)
        x = self.out(x)
        feats.append(x)
        return x.flatten(1), feats


class ResDisc(nn.Module):
    """UnivNet's discriminator for one STFT resolution: 2-D convolutions over the magnitude spectrogram."""

    def __init__(self, n_fft, hop):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("w", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            nn.utils.parametrizations.weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            *[nn.utils.parametrizations.weight_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4))) for _ in range(3)],
            nn.utils.parametrizations.weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.out = nn.utils.parametrizations.weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        x = torch.stft(x, self.n_fft, self.hop, window=self.w, return_complex=True).abs()[:, None].transpose(2, 3)
        feats = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            feats.append(x)
        x = self.out(x)
        feats.append(x)
        return x.flatten(1), feats


class Discriminators(nn.Module):
    def __init__(self):
        super().__init__()
        self.ds = nn.ModuleList([PeriodDisc(p) for p in (2, 3, 5, 7, 11)] + [ResDisc(n, h) for n, h in ((512, 128), (1024, 256), (2048, 512))])

    def forward(self, x):
        return [d(x) for d in self.ds]


def d_losses(disc, real, fake):
    """The discriminators' least-squares loss."""
    d_loss = 0
    for (r, _), (f, _) in zip(disc(real), disc(fake.detach())):
        d_loss = d_loss + torch.mean((1 - r) ** 2) + torch.mean(f ** 2)
    return d_loss


def g_losses(disc, real, fake):
    """The generator's least-squares loss and feature matching. Run after the discriminators' step: their update
    is in place, so a graph through them from before it can't be backpropagated."""
    g_adv, g_fm = 0, 0
    real_out = disc(real)
    for (_, rf), (f, ff) in zip(real_out, disc(fake)):
        g_adv = g_adv + torch.mean((1 - f) ** 2)
        g_fm = g_fm + sum(F.l1_loss(a, b.detach()) for a, b in zip(ff, rf))
    return g_adv, g_fm


def forward(model, ids, dur, starts, lengths, f0n_teacher):
    """The student on a batch: log durations (B, T), and for each clip's window the predicted pitch and loudness
    (B, 2, hops) and the audio decoded with Kokoro's (B, samples)."""
    # Every phoneme has a duration of at least one frame (Kokoro's token 0 opening and closing each clip too).
    lens = (dur > 0).sum(1)
    keep = torch.arange(ids.shape[1], device=ids.device)[None] < lens[:, None]
    x, logdur = model.encode(ids, keep)
    hops = model.regulate(x, dur)  # (B, C + 1, all hops)
    win = 2 * max(lengths)
    sel = torch.stack([F.pad(hops[b, :, 2 * s : 2 * (s + w)], (0, win - 2 * w)) for b, (s, w) in enumerate(zip(starts, lengths))])
    h, f0n = model.predict_prosody(sel)
    audio = model.decode(h, f0n_teacher[..., :win])
    return logdur, keep, f0n, audio


@torch.no_grad()
def evaluate(model, spectra, clips, device, out_dir=None, samples=4):
    """Held-out scores with Kokoro's timing (mel L1, STFT loss, duration and pitch errors), and samples to hear."""
    model.eval()
    mel, stft, dur_err, f0_err, n = 0.0, 0.0, 0.0, 0.0, 0
    for k, c in enumerate(clips):
        ids, dur, f0, nn_, a = c
        frames = int(dur.sum())
        ids_t, dur_t, starts, lengths, f0n, audio = batch([c], device, window=frames)
        logdur, keep, f0n_pred, y = forward(model, ids_t, dur_t, starts, lengths, f0n)
        t = audio[:, : y.shape[1]]
        mel += F.l1_loss(spectra.mel(y), spectra.mel(t)).item()
        stft += spectra.stft_loss(y, t).item()
        dur_err += (torch.expm1(logdur[keep]) - dur_t[keep]).abs().mean().item()
        voiced = f0n[0, 0] > 0.5
        f0_err += ((f0n_pred[0, 0] - f0n[0, 0]).abs()[voiced].mean().item() * 100) if voiced.any() else 0
        n += 1
        if out_dir and k < samples:
            os.makedirs(out_dir, exist_ok=True)
            sf.write(os.path.join(out_dir, f"{k}-kokoro.wav"), t[0].cpu().numpy(), RATE)
            sf.write(os.path.join(out_dir, f"{k}-student-kokoro-timing.wav"), y[0].float().cpu().numpy(), RATE)
            sf.write(os.path.join(out_dir, f"{k}-student.wav"), model.speak(ids_t[0]).float().cpu().numpy(), RATE)
    model.train()
    return {"mel": mel / n, "stft": stft / n, "dur_frames": dur_err / n, "f0_hz": f0_err / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="runs/tts-data/train")
    ap.add_argument("--eval", default="runs/tts-data/eval")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gan-from", type=int, default=20000)
    ap.add_argument("--check", type=int, default=2000)
    ap.add_argument("--eval-clips", type=int, default=100)
    ap.add_argument("--init", default=None, help="a student.pt to continue from (and its discriminators)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"

    train, held = load(args.train), load(args.eval)[: args.eval_clips]
    print(f"{len(train)} training clips, {len(held)} held out", flush=True)
    model = Student().to(device)
    disc = Discriminators().to(device)
    spectra = Spectra().to(device)
    print(f"student {params(model) / 1e6:.2f}M parameters, discriminators {params(disc) / 1e6:.2f}M", flush=True)
    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    step, best = 0, math.inf
    if args.init:
        ck = torch.load(args.init, map_location=device)
        model.load_state_dict(ck["model"])
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        step, best = ck.get("step", 0), ck.get("best", math.inf)
        print(f"continuing from {args.init} at step {step}", flush=True)
    # Cosine decay to a tenth after a 2% warm-up, for both.
    sched = lambda s: min(1, s / max(1, args.steps // 50)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))

    t0, log = time.time(), {}
    while step < args.steps:
        for g in (opt_g, opt_d):
            for pg in g.param_groups:
                pg["lr"] = args.lr * sched(step)
        ids, dur, starts, lengths, f0n, audio = batch(random.sample(train, args.batch), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logdur, keep, f0n_pred, y = forward(model, ids, dur, starts, lengths, f0n)
        y = y.float()
        t = audio[:, : y.shape[1]]
        # Hops past a short clip's end are padding: no pitch loss there.
        hop_keep = torch.stack([F.pad(torch.ones(2 * w, device=device), (0, 2 * max(lengths) - 2 * w)) for w in lengths])
        l_dur = F.l1_loss(logdur[keep].float(), torch.log1p(dur[keep].float()))
        l_pros = (F.l1_loss(f0n_pred.float(), f0n[..., : f0n_pred.shape[-1]], reduction="none").mean(1) * hop_keep).sum() / hop_keep.sum()
        l_mel = F.l1_loss(spectra.mel(y), spectra.mel(t))
        l_stft = spectra.stft_loss(y, t)
        loss = l_dur + l_pros + 45 * l_mel + 2 * l_stft
        gan = step >= args.gan_from
        if gan:
            d_loss = d_losses(disc, t, y)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1000)
            opt_d.step()
            g_adv, g_fm = g_losses(disc, t, y)
            loss = loss + g_adv + 2 * g_fm
            log["d"] = log.get("d", 0) + d_loss.item()
            log["adv"] = log.get("adv", 0) + g_adv.item()
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1000)
        opt_g.step()
        step += 1
        for k, v in (("dur", l_dur), ("pros", l_pros), ("mel", l_mel), ("stft", l_stft)):
            log[k] = log.get(k, 0) + v.item()
        if step % 100 == 0:
            print(f"step {step}" + "".join(f" {k} {v / 100:.4f}" for k, v in log.items()) + f" ({(time.time() - t0) / 100 * 1000:.0f} ms a step)", flush=True)
            log, t0 = {}, time.time()
        if step % args.check == 0 or step == args.steps:
            scores = evaluate(model, spectra, held, device, os.path.join(args.out, f"samples-{step}"))
            print(f"check {step}: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()), flush=True)
            ck = {"model": model.state_dict(), "disc": disc.state_dict(), "step": step, "scores": scores, "best": best}
            if scores["mel"] < best:
                best = ck["best"] = scores["mel"]
                torch.save(ck, os.path.join(args.out, "best.pt"))
            torch.save(ck, os.path.join(args.out, "student.pt"))
            t0 = time.time()


if __name__ == "__main__":
    main()
