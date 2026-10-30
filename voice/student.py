"""The student voice, distilled from Kokoro-82M (issue #19): small, non-autoregressive, and plain enough to run fast
in a Rust/WebAssembly runner of our own. Phonemes (Kokoro's vocabulary) go through:

1. an encoder: an embedding and transformer blocks (attention, then a convolution in place of the MLP);
2. a duration predictor: how many frames (25 ms, 600 samples at 24 kHz) to hold each phoneme, as log(1 + frames);
3. the length regulator: each phoneme's features repeated for its frames, with how far into the phoneme each frame
   is, then doubled to the 12.5 ms hops the pitch, loudness and decoder work at;
4. a prosody predictor (ConvNeXt blocks): pitch (F0, Hz / 100) and loudness (N), Kokoro's two curves;
5. the decoder, after Vocos (Siuzdak, 2023): ConvNeXt blocks over the hops with the pitch and loudness, then a
   linear head giving each hop's spectrum (log magnitude and phase) and an inverse FFT (n_fft 1200, hop 300).

In training, Kokoro's own durations, pitch and loudness are used in place of the predicted ones, so the student's
audio lines up sample for sample with Kokoro's and the decoder learns from it directly.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RATE = 24000
FRAME = 600  # samples a duration frame (Kokoro's)
HOP = 300  # samples a decoder hop: two a frame, as Kokoro's pitch and loudness
N_FFT = 1200


class ConvNeXt(nn.Module):
    """A 1-D ConvNeXt block (as in Vocos): depthwise convolution, LayerNorm, an MLP, a learned per-channel scale."""

    def __init__(self, dim, mult=3, kernel=7, scale=0.1):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, dim * mult)
        self.down = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), scale))

    def forward(self, x, mask=None):  # x: (B, C, T); mask: (B, 1, T)
        y = self.dw(x).transpose(1, 2)
        y = self.down(F.gelu(self.up(self.norm(y))))
        x = x + (self.gamma * y).transpose(1, 2)
        return x if mask is None else x * mask


class Block(nn.Module):
    """A transformer block for the phonemes: pre-norm attention, then a pre-norm convolutional feed-forward."""

    def __init__(self, dim, heads=2, hidden=768, kernel=3):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.ff1 = nn.Conv1d(dim, hidden, kernel, padding=kernel // 2)
        self.ff2 = nn.Conv1d(hidden, dim, kernel, padding=kernel // 2)

    def forward(self, x, keep):  # x: (B, T, C); keep: (B, T) bool
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.o(a.transpose(1, 2).reshape(B, T, C))
        y = self.n2(x).transpose(1, 2) * keep[:, None, :]
        y = self.ff2(F.gelu(self.ff1(y))).transpose(1, 2)
        return (x + y) * keep[..., None]


class Student(nn.Module):
    def __init__(self, vocab=178, dim=192, layers=4, prosody_layers=4, dec_dim=384, dec_layers=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.randn(512, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        # Durations: two convolutions over the phonemes, then one number each.
        self.dur = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv1d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv1d(dim, 1, 1))
        # Hops: the phoneme's features, and how far into the phoneme the hop is.
        self.hop_in = nn.Conv1d(dim + 1, dim, 1)
        self.prosody = nn.ModuleList([ConvNeXt(dim) for _ in range(prosody_layers)])
        self.prosody_out = nn.Conv1d(dim, 2, 1)
        # The decoder: the hop features with pitch and loudness.
        self.dec_in = nn.Conv1d(dim + 2, dec_dim, 7, padding=3)
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec = nn.ModuleList([ConvNeXt(dec_dim, scale=1 / dec_layers) for _ in range(dec_layers)])
        self.dec_out_norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, 2 * (N_FFT // 2 + 1))
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def encode(self, ids, keep):
        """Phoneme features (B, T, C) and log(1 + frames) for each phoneme (B, T)."""
        x = self.embed(ids) + self.pos[: ids.shape[1]]
        for b in self.blocks:
            x = b(x, keep)
        x = self.norm(x) * keep[..., None]
        logdur = self.dur(x.transpose(1, 2)).squeeze(1)
        return x, logdur

    @staticmethod
    def regulate(x, dur):
        """Each phoneme's features repeated for its frames, then doubled to hops, with how far into the phoneme each
        hop is (0 to 1): (B, C + 1, hops). dur: (B, T) frames, zero for padding."""
        out = []
        for xi, di in zip(x, dur):
            idx = torch.repeat_interleave(torch.arange(len(di), device=x.device), di)
            start = torch.repeat_interleave(torch.cumsum(di, 0) - di, di)
            within = (torch.arange(len(idx), device=x.device) - start + 0.5) / torch.repeat_interleave(di, di)
            h = torch.cat([xi[idx], within[:, None].to(xi.dtype)], 1)
            out.append(torch.repeat_interleave(h, 2, dim=0))
        n = max(len(h) for h in out)
        return torch.stack([F.pad(h, (0, 0, 0, n - len(h))) for h in out]).transpose(1, 2)

    def predict_prosody(self, hops):
        """Pitch (F0 / 100) and loudness for each hop: (B, 2, hops)."""
        h = self.hop_in(hops)
        for b in self.prosody:
            h = b(h)
        return h, self.prosody_out(h)

    def decode(self, h, f0n):
        """Audio from hop features and their pitch and loudness: (B, hops * HOP)."""
        x = self.dec_in(torch.cat([h, f0n], 1))
        x = self.dec_norm(x.transpose(1, 2)).transpose(1, 2)
        for b in self.dec:
            x = b(x)
        # The spectrum in float32 (complex numbers and FFTs have no bf16).
        x = self.head(self.dec_out_norm(x.transpose(1, 2))).float()
        logmag, phase = x.chunk(2, -1)
        spec = torch.exp(logmag.clamp(max=7)) * torch.exp(1j * phase)
        return istft(spec.transpose(1, 2), self.window)

    @torch.no_grad()
    def speak(self, ids, speed=1.0):
        """Audio for one utterance's phoneme ids (a 1-D tensor), everything predicted."""
        ids = ids[None]
        keep = torch.ones_like(ids, dtype=torch.bool)
        x, logdur = self.encode(ids, keep)
        dur = torch.clamp(torch.round(torch.expm1(logdur) / speed), min=1).long()
        h, f0n = self.predict_prosody(self.regulate(x, dur))
        return self.decode(h, f0n)[0]


def istft(spec, window):
    """Inverse STFT with "same" padding (as Vocos's): each hop's frame windowed and overlap-added, normalised by the
    summed squared window, so the output is exactly hops * HOP samples. spec: (B, bins, hops)."""
    frames = torch.fft.irfft(spec, n=N_FFT, dim=1) * window[None, :, None]  # (B, N_FFT, hops)
    hops = frames.shape[-1]
    length = (hops - 1) * HOP + N_FFT
    y = F.fold(frames, (1, length), kernel_size=(1, N_FFT), stride=(1, HOP))[:, 0, 0]
    env = F.fold(window.square().expand(1, hops, -1).transpose(1, 2), (1, length), kernel_size=(1, N_FFT), stride=(1, HOP))[0, 0, 0]
    pad = (N_FFT - HOP) // 2
    return (y / env.clamp(min=1e-8))[:, pad : pad + hops * HOP]


def params(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    s = Student()
    print(f"student: {params(s) / 1e6:.2f}M parameters")
    for name in ["embed", "blocks", "dur", "prosody", "dec", "head"]:
        print(f"  {name:8s} {params(getattr(s, name)) / 1e6:.2f}M")
    ids = torch.randint(1, 178, (40,))
    with torch.no_grad():
        y = s.speak(ids)
    print("audio", y.shape, f"{len(y) / RATE:.2f} s")
