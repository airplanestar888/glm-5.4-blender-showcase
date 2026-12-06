"""Synthesize the narration and lay out the master timeline.

Every on-screen fact in the film traces back to docs.z.ai/guides/llm/glm-5.4.

Usage: python tts.py -> build/voice/*.mp3, build/timeline.json, build/voice/vo_stem.wav
"""
import asyncio
import json
import os
import subprocess
import sys
import time
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

VOICE = "en-US-AndrewNeural"
RATE = "-6%"
PITCH = "+0Hz"
SR = 48000

# `say` is spoken, `show` is captioned (they differ only where a name needs a phonetic spelling).
# {braces} mark the keyword highlighted in neon green while it is being spoken.
# `pre` is only used on the first cue of a scene (scene pre-roll); `post` is the gap after the cue.
CUES = [
    dict(id="1a", scene="s1", pre=4.6, post=0.9,
         say="Intelligence isn't only about scale.",
         show="Intelligence isn't only about {scale}."),
    dict(id="1b", scene="s1", pre=0.0, post=0.8,
         say="It's about depth.",
         show="It's about {depth}."),
    dict(id="1c", scene="s1", pre=0.0, post=1.2,
         say="I am G.L.M. 5.4, the flagship model from Z dot A.I., and the first built on the Loop Transformer.",
         show="I am {GLM-5.4}, the flagship model from Z.ai, and the first built on the Loop Transformer."),
    dict(id="1d", scene="s1", pre=0.0, post=2.0,
         say="I don't just answer. I think things through, then I act.",
         show="I don't just answer. I {think} things through, then I {act}."),
    dict(id="2a", scene="s2", pre=1.6, post=0.5,
         say="So, what am I made of?",
         show="So, what am I made of?"),
    dict(id="2b", scene="s2", pre=0.0, post=0.9,
         say="A Loop Transformer: twenty eight layers, run twice. The second pass refines what the first began. Deeper reasoning, with no extra parameters.",
         show="A {Loop Transformer}: 28 layers, run twice. The second pass refines what the first began. Deeper reasoning, with no extra parameters."),
    dict(id="2c", scene="s2", pre=0.0, post=0.9,
         say="A context window of one million tokens. Video, images, text and files in. Text out, up to one hundred and twenty eight thousand tokens at a time.",
         show="A context window of {1 million} tokens. Video, images, text and files in. Text out, up to {128 thousand} tokens at a time."),
    dict(id="2d", scene="s2", pre=0.0, post=0.9,
         say="I reason in thinking mode, call tools, stream my answers, and return structured output.",
         show="I reason in {thinking mode}, call tools, stream my answers, and return structured output."),
    dict(id="2e", scene="s2", pre=0.0, post=2.2,
         say="And I'm honest about my limits. Sometimes I get caught in overly long thinking loops. "
             "The reflection improves accuracy, but it takes time.",
         show="And I'm honest about my {limits}. Sometimes I get caught in overly long {thinking loops}. "
              "The reflection improves accuracy, but it takes time."),
    dict(id="3a", scene="s3", pre=1.3, post=1.5,
         say="Reasoning. I take a hard problem, break it into steps, test each one, and refine my answer.",
         show="Reasoning. I take a hard problem, break it into steps, test each one, and refine my answer."),
    dict(id="3b", scene="s3", pre=0.0, post=1.4,
         say="Coding. I read, write and debug real software, from a single function to a working application. And with code as the tool, I can build games, generate video, even model in three dimensions.",
         show="Coding. I read, write and debug real software, from a single function to a working application. And with code as the tool, I can build games, generate video, even model in three dimensions."),
    dict(id="3c", scene="s3", pre=0.0, post=1.4,
         say="Vision. I read images, video and documents, and turn what I see into what you need.",
         show="Vision. I read images, video and documents, and turn what I see into what you need."),
    dict(id="3d", scene="s3", pre=0.0, post=1.4,
         say="Writing. I shape rough ideas into clear, structured content. Technical, creative, or anything in between.",
         show="Writing. I shape rough ideas into clear, structured content. Technical, creative, or anything in between."),
    dict(id="3e", scene="s3", pre=0.0, post=1.4,
         say="Analysis. I question the data, find the signal, and show my reasoning.",
         show="Analysis. I question the data, find the signal, and show my reasoning."),
    dict(id="3f", scene="s3", pre=0.0, post=2.4,
         say="And I act. Through tools, I run code, edit files, and finish real work, end to end. This film is the proof. I wrote the code behind every frame you see, and every note you hear.",
         show="And I {act}. Through tools, I run code, edit files, and finish real work, end to end. This film is the proof: I wrote the code behind every frame you see, and every note you hear."),
    dict(id="4a", scene="s4", pre=1.4, post=0.6,
         say="So, why choose me?",
         show="So, why choose me?"),
    dict(id="4b", scene="s4", pre=0.0, post=0.5,
         say="Because the hardest problems reward deeper thinking, not just longer answers.",
         show="Because the hardest problems reward {deeper thinking}, not just longer answers."),
    dict(id="4c", scene="s4", pre=0.0, post=0.5,
         say="Because one conversation can move from research, to code, to a finished result.",
         show="Because one conversation can move from research, to code, to a {finished result}."),
    dict(id="4d", scene="s4", pre=0.0, post=0.5,
         say="And because accuracy matters more than speed.",
         show="And because {accuracy} matters more than speed."),
    dict(id="4e", scene="s4", pre=0.0, post=2.0,
         say="If you build software, work with complex information, or create for a living, I was built for the work you actually do.",
         show="If you build software, work with complex information, or create for a living, I was built for the work you actually do."),
    dict(id="5a", scene="s5", pre=3.4, post=4.2,
         say="G.L.M. 5.4. Think deeper. Build further.",
         show="{GLM-5.4}. Think deeper. Build further."),
]

# Azure word boundaries sit ~60 ms ahead of the decoded speech; shift them back onto it.
WORD_OFFSET = 0.06


async def synth(text, mp3_path):
    import edge_tts

    last = None
    for attempt in range(6):
        try:
            try:
                comm = edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH, boundary="WordBoundary")
            except TypeError:  # older edge-tts without the boundary argument
                comm = edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH)
            words, audio = [], bytearray()
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    audio += chunk["data"]
                elif chunk["type"] == "WordBoundary":
                    words.append([chunk["offset"] / 1e7, chunk["duration"] / 1e7, chunk["text"]])
            if not audio:
                raise RuntimeError("empty audio")
            with open(mp3_path, "wb") as f:
                f.write(bytes(audio))
            return words
        except Exception as e:  # the network here is flaky; retry
            last = e
            await asyncio.sleep(2 + attempt * 2)
    raise RuntimeError(f"TTS failed for {text!r}: {last}")


def decode(mp3_path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp3_path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def voiced_check(y, words):
    """Return the lag (s) that best aligns word spans with speech energy; ~0 means offsets are right."""
    hop = 480
    n = len(y) // hop
    e = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    e = e / (e.max() + 1e-12)
    hop_t = hop / SR
    act = np.zeros(n)
    for w in words:
        a, b = int(w[0] / hop_t), int((w[0] + w[1]) / hop_t)
        act[max(0, a): b + 1] = 1
    best, best_lag = -1.0, 0.0
    for lag in range(-150, 151):
        sh = np.roll(act, lag)
        score = float(np.mean(e[sh > 0])) if (sh > 0).any() else 0.0
        if score > best:
            best, best_lag = score, lag * hop_t
    return best_lag, best


def main():
    os.makedirs(config.VOICE_DIR, exist_ok=True)
    timeline = {"fps": config.FPS, "voice": VOICE, "scenes": {}, "cues": {}}
    cursor = 0.0
    voice_pos = []
    lags = []
    for cue in CUES:
        cid = cue["id"]
        mp3 = os.path.join(config.VOICE_DIR, f"{cid}.mp3")
        wj = os.path.join(config.VOICE_DIR, f"{cid}.words.json")
        if os.path.exists(mp3) and os.path.exists(wj):
            with open(wj, encoding="utf-8") as f:
                words = json.load(f)
        else:
            words = asyncio.run(synth(cue["say"], mp3))
            with open(wj, "w", encoding="utf-8") as f:
                json.dump(words, f)
        x = decode(mp3)

        # Trim leading/trailing silence and shift word offsets to match.
        idx = np.where(np.abs(x) > 0.012)[0]
        lead = max(0.0, idx[0] / SR - 0.06) if len(idx) else 0.0
        tail = min(len(x) / SR, idx[-1] / SR + 0.14) if len(idx) else len(x) / SR
        y = x[int(lead * SR):int(tail * SR)].copy()
        fade = int(0.008 * SR)
        y[:fade] *= np.linspace(0, 1, fade)
        y[-fade:] *= np.linspace(1, 0, fade)
        words = [[max(0.0, w[0] - lead + WORD_OFFSET), w[1], w[2]] for w in words]

        lag, score = voiced_check(y, words)
        lags.append(lag)
        print(f"{cid}: dur={len(y) / SR:5.2f}s words={len(words):2d} align_lag={lag:+.3f}s voiced={score:.2f}")

        start = cursor + cue["pre"]
        dur = len(y) / SR
        timeline["cues"][cid] = {
            "scene": cue["scene"], "start": round(start, 4), "dur": round(dur, 4),
            "say": cue["say"], "show": cue["show"],
            "words": [[round(a, 4), round(b, 4), c] for a, b, c in words],
        }
        voice_pos.append((start, y))
        cursor = start + dur + cue["post"]
        sc = timeline["scenes"].setdefault(cue["scene"], {"start": round(start - cue["pre"], 4), "end": 0.0})
        sc["end"] = round(cursor, 4)

    # Scenes are contiguous: each scene runs until the next one starts.
    names = list(timeline["scenes"])
    for a, b in zip(names, names[1:]):
        timeline["scenes"][a]["end"] = timeline["scenes"][b]["start"]
    timeline["scenes"]["s1"]["start"] = 0.0
    total = timeline["scenes"]["s5"]["end"]
    timeline["duration"] = total
    timeline["frames"] = int(round(total * config.FPS))

    stem = np.zeros(int(round(total * config.FPS) / config.FPS * SR) + SR, dtype=np.float32)
    for start, y in voice_pos:
        i = int(start * SR)
        stem[i:i + len(y)] += y
    pcm = (np.clip(stem, -1, 1) * 32767).astype(np.int16)
    with wave.open(os.path.join(config.VOICE_DIR, "vo_stem.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    with open(config.TIMELINE, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=1)

    print(f"\nmean align lag {float(np.mean(lags)):+.3f}s (spread {float(np.ptp(lags)):.3f}s)")
    print("Timeline:")
    for name, sc in timeline["scenes"].items():
        print(f"  {name}: {sc['start']:7.2f} -> {sc['end']:7.2f}  ({sc['end'] - sc['start']:5.2f}s)")
    print(f"  total {total:.2f}s = {total / 60:.2f} min, {timeline['frames']} frames @ {config.FPS}fps")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.1f}s")
