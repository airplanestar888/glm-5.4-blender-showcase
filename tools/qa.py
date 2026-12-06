"""QA of the encoded film: container / stream spec, loudness, black and frozen stretches, faststart.

Usage: python tools/qa.py output/GLM-5.4_film_1080p.mp4
Writes a contact sheet and the last frame next to the video (build/qa/).
Every check prints PASS / WARN / FAIL with the measured value; the exit code is non-zero on FAIL.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "output", "GLM-5.4_film_1080p.mp4")
    qa_dir = os.path.join(ROOT, "build", "qa")
    os.makedirs(qa_dir, exist_ok=True)
    from render import film                       # timeline: fps, frame count, duration
    exp_fps, exp_frames, exp_dur = film.FPS, film.N_FRAMES, film.TL["duration"]

    fails, warns = [], []

    def check(ok, level, msg):
        tag = "PASS" if ok else level
        print(f"[{tag}] {msg}")
        if not ok:
            (fails if level == "FAIL" else warns).append(msg)

    # ---- streams
    info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-count_packets",
                           "-of", "json", path]).stdout)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    check(v is not None, "FAIL", "video stream present")
    if v is None:
        raise SystemExit(1)
    w, h = int(v["width"]), int(v["height"])
    num, den = v["avg_frame_rate"].split("/")
    fps = float(num) / float(den)
    nfr = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    vdur = float(v.get("duration") or info["format"]["duration"])
    check((w, h) == (1920, 1080), "FAIL", f"resolution {w}x{h} (spec: 1920x1080)")
    check(abs(w / h - 16 / 9) < 0.01, "FAIL", f"aspect {w}:{h} = {w / h:.4f} (spec: 16:9)")
    check(abs(fps - exp_fps) < 0.01, "FAIL", f"frame rate {fps:.3f} fps (spec: {exp_fps})")
    check(nfr == exp_frames, "FAIL", f"frame count {nfr} (timeline: {exp_frames})")
    check(abs(vdur - exp_dur) <= 0.25, "FAIL", f"video duration {vdur:.3f}s (timeline {exp_dur:.3f}s, +/-1 frame)")
    check(v["codec_name"] == "h264", "WARN", f"video codec {v['codec_name']} profile {v.get('profile')}")
    check(v["pix_fmt"] == "yuv420p", "WARN", f"pix_fmt {v['pix_fmt']}")
    check(v.get("color_space") == "bt709", "WARN", f"colour tags primaries={v.get('color_primaries')} trc={v.get('color_transfer')} space={v.get('color_space')}")
    bpp = int(v.get("bit_rate") or info["format"]["bit_rate"]) / (w * h * fps)
    check(0.005 <= bpp <= 0.25, "WARN", f"bits per pixel {bpp:.3f} (video bitrate {int(v.get('bit_rate') or 0) / 1e6:.1f} Mbps)")
    check(a is not None, "FAIL", "audio stream present")
    if a is None:
        raise SystemExit(1)
    adur = float(a.get("duration") or 0)
    check(abs(adur - vdur) <= 0.2, "FAIL", f"audio duration {adur:.3f}s vs video {vdur:.3f}s (|diff| {abs(adur - vdur) * 1000:.0f} ms)")
    check(a["codec_name"] == "aac" and int(a["sample_rate"]) == 48000 and int(a["channels"]) == 2, "WARN",
          f"audio {a['codec_name']} {a['sample_rate']} Hz {a['channels']} ch {int(a.get('bit_rate') or 0) // 1000} kb/s")

    # ---- faststart: the moov box must come before the mdat box
    head = open(path, "rb").read(1 << 20)
    m, d = head.find(b"moov"), head.find(b"mdat")
    check(m != -1 and (d == -1 or m < d), "WARN", "faststart (moov before mdat)")

    # ---- loudness and true peak
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "volumedetect,ebur128=peak=true",
               "-f", "null", "-"]).stderr
    def last(key):
        vals = re.findall(rf"{key}:\s+(-?[\d.]+)", out, re.M)
        return float(vals[-1]) if vals else None
    lufs, tp, lra, mx = last("I"), last("Peak"), last("LRA"), last("max_volume")
    check(lufs is not None, "FAIL", "loudness could be measured")
    check(-17.5 <= lufs <= -12.5, "WARN", f"integrated loudness {lufs} LUFS (target -14, allowed -17.5..-12.5)")
    check(tp is not None and tp <= -1.0, "WARN", f"true peak {tp} dBTP (must be <= -1)")
    check(mx is not None and mx > -40, "FAIL", f"max sample volume {mx} dB (near-silent audio would fail)")
    print(f"[info] loudness range {lra} LU")

    # ---- frozen stretches and a full decode
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-an", "-vf",
               "freezedetect=n=0.001:d=2.0", "-f", "null", "-"]).stderr
    fz = re.findall(r"freeze_start: ([\d.]+)", out)
    check(not fz, "WARN", f"frozen stretches (>= 2 s): {fz or 'none'}")
    decode_err = [l for l in out.splitlines() if "error" in l.lower()]
    check(not decode_err, "FAIL", f"decode clean ({len(decode_err)} error lines)")

    # ---- every frame, at 192x108: a frame is empty when even its brightest pixel is below 12/255.
    # (ffmpeg's generic blackdetect misreads a deliberately near-black design: it ignores whether a
    # wordmark, a caption or a lit HUD element is on screen. A finer grid than 64x36 keeps a small
    # point of light or HUD text from being averaged away.)
    import numpy as np
    buf = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=192:108", "-f", "rawvideo", "-pix_fmt",
                          "gray", "-"], capture_output=True).stdout
    small = np.frombuffer(buf, np.uint8).reshape(-1, 108, 192).astype(int)
    mx = small.max(axis=(1, 2))
    idx = np.flatnonzero(mx < 12)
    runs_ = []
    for i in idx:
        if runs_ and i - runs_[-1][1] <= 1:
            runs_[-1][1] = i
        else:
            runs_.append([i, i])
    # the closing fade to black (last 0.5 s, after the held end card) is intended
    runs_ = [r for r in runs_ if r[0] / fps < vdur - 0.6]
    empties = [(round(x / fps, 2), round((y + 1) / fps, 2)) for x, y in runs_]
    check(len(small) == nfr, "FAIL", f"decoded {len(small)} frames for the picture scan (expected {nfr})")
    check(not empties, "FAIL", f"empty frames (max luma < 12/255): {empties or 'none'}")
    check(float(mx[0]) >= 12, "FAIL", f"first frame is composed (max luma {float(mx[0]):.0f}/255)")
    f03 = mx[min(len(mx) - 1, int(0.3 * fps))]
    check(float(f03) >= 60, "WARN", f"picture fully visible within 0.3 s (max luma at 0.3 s: {float(f03):.0f}/255)")
    diff = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    still = np.flatnonzero(diff < 0.02)
    long_ = []
    for i in still:
        if long_ and i - long_[-1][1] <= fps:
            long_[-1][1] = i
        else:
            long_.append([i, i])
    long_ = [(round(x / fps, 2), round((y + 1) / fps, 2)) for x, y in long_ if y - x >= 2.0 * fps]
    check(not long_, "WARN", f"static runs >= 2 s: {long_ or 'none'}")
    tail = float(np.abs(small[-1] - small[max(0, len(small) - int(1.0 * fps))]).mean())
    print(f"[info] last-frame max luma {float(mx[-1]):.0f}/255; mean change over the final second {tail:.2f}/255 "
          f"(the film fades to black over its last 0.5 s after a held end card)")

    # ---- contact sheet and last frame for visual review
    step = vdur / 24
    run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vf",
         f"fps=1/{step:.4f},scale=384:-2,drawtext=text='%{{pts\\:hms}}':x=6:y=6:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6,"
         "tile=6x4:padding=4:color=white", "-frames:v", "1", os.path.join(qa_dir, "contact_sheet.png")])
    run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.05", "-i", path, "-frames:v", "1", os.path.join(qa_dir, "last_frame.png")])
    print(f"[info] wrote {os.path.join(qa_dir, 'contact_sheet.png')} and last_frame.png")

    print(f"\n{len(fails)} FAIL, {len(warns)} WARN")
    for msg in fails:
        print("  FAIL:", msg)
    for msg in warns:
        print("  WARN:", msg)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
