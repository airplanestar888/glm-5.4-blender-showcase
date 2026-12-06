"""Score and sound design for the GLM-5.4 film, synthesized to the timeline.

Everything is generated from the timeline so the sound is locked to the picture:
  * score     - sub bass drone, pad chords, arpeggio and percussion that build across the five scenes
  * impacts   - a deep bass impact with a long tail on every major reveal
  * whooshes  - band-passed noise sweeps into each scene
  * ui ticks  - small digital ticks as HUD elements appear

The voice stem is ducked under by a side-chain envelope so the narration always sits on top.
Output: build/audio/mix.wav  (48 kHz stereo float)
"""
import json
import math
import os
import subprocess
import wave

import numpy as np

SR = 48000
FPS = 30

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
with open(os.path.join(_ROOT, "timeline.json"), encoding="utf-8") as _f:
    TL = json.load(_f)
CUES = TL["cues"]
SC = TL["scenes"]
DUR = TL["duration"]
N = int(round(DUR * SR)) + SR // 2


# ----------------------------------------------------------------------------- dsp helpers
def t_axis(n):
    return np.arange(n, dtype=np.float64) / SR


def env_ad(n, a, d, curve=3.0):
    """Attack / exponential-decay envelope."""
    e = np.exp(-curve * np.maximum(0.0, t_axis(n) - a) / max(d, 1e-6))
    at = np.clip(t_axis(n) / max(a, 1e-6), 0, 1)
    return e * at


def fade(x, ms_in=4, ms_out=8):
    a, b = int(SR * ms_in / 1000), int(SR * ms_out / 1000)
    y = x.copy()
    if a:
        y[:a] *= np.linspace(0, 1, a)
    if b:
        y[-b:] *= np.linspace(1, 0, b)
    return y


def bandpass_noise(n, lo, hi, seed):
    rng = np.random.default_rng(seed)
    white = rng.normal(0, 1, n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / SR)
    shape = np.exp(-0.5 * (np.log(np.maximum(f, 1.0) / math.sqrt(lo * hi)) / (math.log(hi / lo) / 2.2)) ** 2)
    shape[f < 20] = 0
    return np.fft.irfft(spec * shape, n)


def whoosh(dur=1.6, f0=180.0, f1=5200.0, seed=1, peak=0.9):
    """Band-passed noise sweep; loudest at `peak` fraction of its length."""
    n = int(SR * dur)
    base = bandpass_noise(n, 150, 7000, seed)
    # time-varying low-pass: closes to f0 then opens to f1, crossing the peak
    u = t_axis(n) / dur
    # branch-free: both terms are valid for all u (no negative base raised to a power)
    up = np.clip(u / peak, 0.0, 1.0)
    down = np.clip((u - peak) / (1.0 - peak), 0.0, 1.0)
    cut = np.where(u < peak, f0 + (f1 - f0) * up ** 2.2, f1 - (f1 - f0) * 0.45 * down ** 1.4)
    y = np.empty(n)
    acc = 0.0
    for i in range(n):
        a = 1.0 - math.exp(-2.0 * math.pi * cut[i] / SR)
        acc += a * (base[i] - acc)
        y[i] = acc
    e = np.where(u < peak, up ** 1.6, np.exp(-(u - peak) * dur / 0.22))
    return fade(y * e * 0.32, 6, 40)


def impact(dur=3.2, seed=2, weight=1.0):
    """Deep cinematic impact: sub drop + noise burst + long low tail."""
    n = int(SR * dur)
    t = t_axis(n)
    # sub: pitch drops from 90 Hz to 32 Hz over the first 180 ms
    f = 32 + 58 * np.exp(-t / 0.11)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 1.05) * 1.0
    # body: noise through a closing low-pass
    body = bandpass_noise(n, 30, 900, seed)
    e = np.exp(-t / 0.42)
    y = sub * 0.95 + body * e * 0.55
    # a bright transient on the front edge
    click = np.sin(2 * np.pi * 1400 * t) * np.exp(-t / 0.012) * 0.12
    return fade((y + click) * weight, 2, 120)


def tick(freq=2400.0, dur=0.06, amp=0.06, seed=0):
    n = int(SR * dur)
    t = t_axis(n)
    y = np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.008) + 0.4 * np.sin(2 * np.pi * freq * 2.01 * t) * np.exp(-t / 0.004)
    return fade(y * amp, 1, 30)


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


class Bus:
    """A stereo float bus you can add clips into at any sample position."""

    def __init__(self, n):
        self.x = np.zeros((n, 2), np.float64)

    def add(self, clip, at, gain=1.0, pan=0.0):
        i = int(round(at * SR))
        if i >= len(self.x) or i + len(clip) <= 0:
            return
        j = min(len(self.x), i + len(clip))
        k0 = max(0, -i)
        seg = clip[k0:k0 + (j - i)] * gain
        l = math.sqrt(0.5 * (1 - pan))
        r = math.sqrt(0.5 * (1 + pan))
        self.x[i + k0:i + k0 + len(seg), 0] += seg * l
        self.x[i + k0:i + k0 + len(seg), 1] += seg * r


# ----------------------------------------------------------------------------- the score
def build_score():
    """The music bed. Key of D minor. Builds from a drone to a full pulse across the film."""
    n = N
    t = t_axis(n)
    L = np.zeros(n)
    R = np.zeros(n)
    root = midi_hz(26)        # D1

    # ---- 1) sub drone, present from the first second, breathing slowly
    drone = 0.32 * np.sin(2 * np.pi * root * t) + 0.16 * np.sin(2 * np.pi * root * 2 * t + 0.7)
    drone *= 0.75 + 0.25 * np.sin(2 * np.pi * 0.045 * t)
    # opens up as the wordmark reveals
    drone *= np.clip((t - 0.8) / 6.0, 0, 1)
    L += drone
    R += drone

    # ---- 2) pad chords: Dm - Bb - F - C, one per ~9.6 s, entering in scene 2
    prog = ((50, 53, 57, 62), (46, 50, 53, 58), (41, 45, 48, 53), (48, 52, 55, 60))     # midi notes
    chord_len = 9.6
    pad_l = np.zeros(n)
    pad_r = np.zeros(n)
    for k in range(int(DUR / chord_len) + 1):
        notes = prog[k % 4]
        i0 = int(k * chord_len * SR)
        i1 = min(n, int((k + 1) * chord_len * SR) + int(1.2 * SR))
        if i0 >= n:
            break
        seg_t = t_axis(i1 - i0) + k * chord_len
        for j, m in enumerate(notes):
            f = midi_hz(m)
            for det, pan in ((-0.06, -0.55), (0.0, 0.0), (0.06, 0.55)):
                ff = f * 2 ** (det / 12)
                ph = (ff * seg_t + 0.37 * j + 0.11 * (det + 1)) % 1.0
                v = (2.0 * ph - 1.0) * 0.055
                # slow attack / release inside the chord
                u = (seg_t - k * chord_len) / chord_len
                e = np.clip(u / 0.22, 0, 1) * np.clip((1.0 - u) / 0.30, 0, 1)
                v = v * e
                if pan <= 0:
                    pad_l[i0:i1] += v * (1.0 + pan)
                if pan >= 0:
                    pad_r[i0:i1] += v * (1.0 - pan)
    # pad level across the film: enters under scene 2, opens in 3, swells for the finale
    pad_gain = (np.clip((t - 22.5) / 4.0, 0, 1) * 0.55
                + np.clip((t - 62.0) / 5.0, 0, 1) * 0.25
                + np.clip((t - SC["s5"]["start"] - 1.0) / 2.0, 0, 1) * 0.35)
    L += pad_l * pad_gain
    R += pad_r * pad_gain

    # ---- 3) arpeggio: eighth notes, enters with the capabilities demos, pans left-right
    arp_l = np.zeros(n)
    arp_r = np.zeros(n)
    step = 60.0 / 96 * 0.5       # 96 bpm eighth note
    k = 0
    tt = SC["s3"]["start"]
    arp_gain = np.clip((t - SC["s3"]["start"]) / 3.0, 0, 1) * (0.16 + 0.10 * np.clip((t - SC["s4"]["start"]) / 4.0, 0, 1))
    while tt < DUR - 2.0:
        chord = prog[int(tt / chord_len) % 4]
        m = chord[k % 4] + 12 + (12 if k % 8 == 6 else 0)
        f = midi_hz(m)
        ln = int(SR * 0.42)
        i0 = int(tt * SR)
        if i0 + ln >= n:
            break
        tt2 = t_axis(ln)
        v = np.sin(2 * np.pi * f * tt2) * np.exp(-tt2 / 0.16) * 0.9
        v += 0.35 * np.sin(2 * np.pi * f * 2 * tt2) * np.exp(-tt2 / 0.06)
        v *= fade(np.ones(ln), 2, 60)
        pan = 0.55 * math.sin(k * 0.9)
        arp_l[i0:i0 + ln] += v * (1 - max(0, pan))
        arp_r[i0:i0 + ln] += v * (1 + min(0, pan))
        tt += step
        k += 1
    L += arp_l * arp_gain
    R += arp_r * arp_gain

    # ---- 4) pulse: a kick on every beat from scene 3, a hat on the off-beats
    beat = 60.0 / 96
    tt = SC["s3"]["start"] + 0.0
    kick_gain = np.clip((t - SC["s3"]["start"]) / 6.0, 0, 1) * (0.5 + 0.3 * np.clip((t - SC["s4"]["start"]) / 3.0, 0, 1))
    while tt < SC["s5"]["start"] + 0.2:
        ln = int(SR * 0.5)
        i0 = int(tt * SR)
        if i0 + ln >= n:
            break
        tt2 = t_axis(ln)
        fk = 46 + 80 * np.exp(-tt2 / 0.035)
        kick = np.sin(2 * np.pi * np.cumsum(fk) / SR) * np.exp(-tt2 / 0.17)
        L[i0:i0 + ln] += kick * kick_gain[i0] * 0.42
        R[i0:i0 + ln] += kick * kick_gain[i0] * 0.42
        tt += beat
    tt = SC["s3"]["start"] + beat / 2
    hat_gain = np.clip((t - SC["s3"]["start"] - 2.0) / 6.0, 0, 1) * 0.05
    while tt < SC["s5"]["start"] + 0.2:
        ln = int(SR * 0.09)
        i0 = int(tt * SR)
        if i0 + ln >= n:
            break
        h = bandpass_noise(ln, 6000, 14000, int(tt * 100)) * np.exp(-t_axis(ln) / 0.018)
        L[i0:i0 + ln] += h * hat_gain[i0]
        R[i0:i0 + ln] += h * hat_gain[i0] * 0.85
        tt += beat

    # ---- 5) final chord: lands with the name, rings out, fades
    t5 = CUES["5a"]["start"] + 0.25
    i0 = int(t5 * SR)
    ln = min(n - i0, int(7.0 * SR))
    tt2 = t_axis(ln)
    for j, m in enumerate((38, 50, 53, 57, 62, 65)):
        f = midi_hz(m)
        v = np.sin(2 * np.pi * f * tt2) * 0.07 + 0.3 * (2 * ((f * tt2) % 1.0) - 1.0) * 0.025
        v *= np.exp(-tt2 / 2.6) * np.clip(tt2 / 0.05, 0, 1)
        pan = 0.4 * math.sin(j * 1.3)
        L[i0:i0 + ln] += v * (1 - pan) * 0.9
        R[i0:i0 + ln] += v * (1 + pan) * 0.9

    # master: gentle high-pass to keep the sub tight, and a soft limiter
    out = np.stack([L, R], axis=1)
    out = soft_clip(out, 0.9)
    return out


def soft_clip(x, drive=1.0):
    return np.tanh(x * drive) / np.tanh(drive) if drive != 0 else x


# ----------------------------------------------------------------------------- sound design
def build_sfx():
    """Impacts, whooshes and UI ticks, placed from the timeline."""
    s = Bus(N)
    # impacts on the major reveals
    s.add(impact(3.4, seed=2, weight=1.0), CUES["1c"]["start"] + 1.45, gain=0.95)
    s.add(impact(3.0, seed=3, weight=0.8), CUES["3a"]["start"] - 0.25, gain=0.6)
    s.add(impact(3.0, seed=4, weight=0.8), CUES["4a"]["start"] - 0.25, gain=0.6)
    s.add(impact(4.2, seed=5, weight=1.0), CUES["5a"]["start"] + 0.25, gain=1.0)
    # whooshes into each scene
    for sc in ("s2", "s3", "s4", "s5"):
        s.add(whoosh(1.7, seed=10, peak=0.72), SC[sc]["start"] - 1.2, gain=0.7)
    # the first light: a rising tone into the particle cloud
    n = int(SR * 3.4)
    u = t_axis(n) / 3.4
    rise = np.sin(2 * np.pi * np.cumsum(110 * 2 ** (u * 1.6)) / SR) * (u ** 2.2) * 0.09
    s.add(fade(rise, 5, 200), 0.4, gain=0.8, pan=-0.15)
    # ui ticks as HUD elements land
    for cue_id, count, spacing, f0 in (("2c", 4, 0.7, 2100), ("2d", 4, 0.55, 2300), ("2e", 2, 2.0, 1900)):
        c = CUES[cue_id]
        for i in range(count):
            s.add(tick(f0 + 120 * i, amp=0.05), c["start"] + 2.6 + i * spacing, gain=0.7, pan=-0.3 + 0.2 * i)
    # the test passing in the coding demo
    q = CUES["3b"]
    s.add(tick(1760, dur=0.14, amp=0.09), q["start"] + 0.7 + 12.4, gain=0.9, pan=0.2)
    s.add(tick(2637, dur=0.22, amp=0.07), q["start"] + 0.7 + 12.5, gain=0.8, pan=0.2)
    return s.x


# ----------------------------------------------------------------------------- mix
def voice_stem():
    with wave.open(os.path.join(_ROOT, "voice", "vo_stem.wav"), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    v = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    out = np.zeros((N, 2))
    m = min(N, len(v))
    out[:m, 0] = v[:m]
    out[:m, 1] = v[:m]
    return out


def sidechain_env(voice, attack=0.012, release=0.42, depth=0.55):
    """Gain envelope (1 = no duck) that dips under the narration."""
    mono = np.max(np.abs(voice), axis=1)
    a_rel = math.exp(-1.0 / (SR * release))
    # block-wise maximum first to make the follower cheap
    blk = 48
    nb = N // blk
    peak = mono[: nb * blk].reshape(nb, blk).max(axis=1)
    e = 0.0
    out_blk = np.empty(nb)
    for i in range(nb):
        p = peak[i]
        e = p if p > e else e * a_rel + p * (1 - a_rel)
        out_blk[i] = e
    env = np.repeat(out_blk, blk)
    env = np.concatenate([env, np.full(N - len(env), env[-1])])
    return 1.0 - depth * np.clip(env / 0.12, 0, 1) ** 0.6


def main():
    os.makedirs(os.path.join(_ROOT, "audio"), exist_ok=True)
    score = build_score()
    sfx = build_sfx()
    voice = voice_stem()
    duck = sidechain_env(voice)[:, None]
    mix = voice * 1.0 + (score * 0.62 + sfx * 0.9) * duck
    # master: remove DC / rumble below 25 Hz and limit
    mix = highpass_fft(mix, 25.0)
    peak = np.abs(mix).max()
    # normalise to -1 dBFS sample peak, then trim to the streaming loudness target
    mix = mix / max(peak, 1e-9) * 0.891
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    out = os.path.join(_ROOT, "audio", "mix.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"wrote {out}  {len(pcm) / SR:.2f}s  peak before norm {peak:.3f}")


def highpass_fft(x, hz):
    n = len(x)
    spec = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1 / SR)
    g = 1.0 - np.exp(-(f / hz) ** 4)
    return np.fft.irfft(spec * g[:, None], n, axis=0)


if __name__ == "__main__":
    main()
