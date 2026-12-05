#!/usr/bin/env python3
"""Run one SciTales shot on the ModelScope instance with sd-cli (H3 GGUF).

Usage (on the instance, from the repo root; paths.env is sourced by
run_job.sh first):
  bash poller/run_job.sh /mnt/workspace/scitales-jobs/jobs/<job_id>
  -- or --
  python3 poller/run_job_gguf.py <job_dir>

job.json schema (see jobs/ep59-shot01-test/job.json):
  {
    "job_id": "ep59-shot01-test", "episode": 59, "shot": 1,
    "mode": "ref2va",            // ref2va | fl2va | t2va
    "prompt": "<full prompt; for ref2va, refer to the image as <Picture 1>>",
    "width": 704, "height": 1280, "frames": 72, "fps": 24,
    "steps": 4, "seed": 42,
    "denoiser": "minimax_h3_ref2va_pruned-Q4_K.gguf",
    "encoder": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
    "vae": "minimax_h3_video_vae_fp16.safetensors",
    "keyframes": {"first": "ref/first.png", "last": null},
    "ref_image_b64": "<base64 PNG of the reference image, or null>",
    "timeout_s": 5400
  }

The reference image arrives base64-embedded in job.json (the GitHub
connector cannot push binary files, and the instance cannot be reached by
SSH). This runner decodes it to ref/first.png before running sd-cli.

sd-cli flags are taken from the current stable-diffusion.cpp docs
(docs/models/minimax_h3.md, "Legacy CLI" section, verified 2026-12-05):
  -M vid_gen, --diffusion-model, --vae, --llm, -p, --init-img,
  --end-img, -r (reference), --cfg-scale 1.0 (mandatory: H3 is distilled
  and cfg-free), -W/-H, --fps, --video-frames, --steps, --seed,
  --rng cpu, --backend te=cpu (keeps the 12 GiB text encoder off the card;
  ldov README: not optional), --output, -v.
--audio-vae is omitted on purpose: SciTales dubs narration later.

What it does:
  1. Decodes ref_image_b64 to ref/first.png (if present).
  2. Builds the sd-cli command (list argv, no shell quoting issues with
     long prompts) and runs it, logging everything to out/run.log.
  3. Polls nvidia-smi every 10 s for peak VRAM (gpu 0).
  4. On success: ffmpeg WebM -> MP4 (video only, libx264, yuv420p),
     extracts frames 0/mid/last as PNG for QC, ffprobes the outputs.
  5. Writes out/result.json {status, wall_s, peak_vram_mb, outputs, command}.
     A non-zero binary exit or a timeout also writes result.json (status
     failed/timeout) instead of raising, so the poller can move on.
"""
import base64
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_paths_env():
    for cand in (os.path.join(HERE, "paths.env"),
                 os.path.join(os.path.dirname(HERE), "paths.env")):
        if os.path.exists(cand):
            for line in open(cand):
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
            return


def sh(cmd, timeout=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout)
    return r.stdout.strip()


def vram_poll(stop, out):
    peak = 0
    while not stop.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True, text=True, timeout=10)
            peak = max(peak, int(r.stdout.strip().split()[0]))
        except Exception:
            pass
        time.sleep(10)
    out["peak_vram_mb"] = peak


def main():
    load_paths_env()
    if len(sys.argv) < 2:
        print("usage: run_job_gguf.py <job_dir>", file=sys.stderr)
        return 2
    job_dir = os.path.abspath(sys.argv[1])
    job = json.load(open(os.path.join(job_dir, "job.json")))
    job_id = job.get("job_id") or os.path.basename(job_dir)
    out_dir = os.path.join(job_dir, "out")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run.log")
    result_path = os.path.join(out_dir, "result.json")
    result = {"job_id": job_id, "status": "started",
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    SD_CLI = os.environ.get("SD_CLI", "/mnt/workspace/sd.cpp/build/bin/sd-cli")
    MODEL_DIR = os.environ.get("MODEL_DIR", "/mnt/workspace/h3gguf")

    # ---- decode the embedded reference image (if any) ----
    b64 = job.get("ref_image_b64")
    kf = job.get("keyframes", {}) or {}
    if b64:
        ref_path = os.path.join(job_dir, kf.get("first") or "ref/first.png")
        os.makedirs(os.path.dirname(ref_path), exist_ok=True)
        with open(ref_path, "wb") as f:
            f.write(base64.b64decode(b64))
        result["ref_decoded"] = ref_path

    mode = job.get("mode", "ref2va")
    if mode in ("ref2va", "fl2va") and not kf.get("first") and not b64:
        result["status"] = "failed"
        result["error"] = f"{mode} needs a reference/first image (keyframes.first or ref_image_b64)"
        json.dump(result, open(result_path, "w"), indent=1)
        print(json.dumps(result, indent=1))
        return 1
    # fail fast if a referenced image file is missing on disk
    for key in ("first", "last"):
        rel = kf.get(key)
        if rel and not os.path.exists(os.path.join(job_dir, rel)):
            result["status"] = "failed"
            result["error"] = f"keyframes.{key} file missing on disk: {rel}"
            json.dump(result, open(result_path, "w"), indent=1)
            print(json.dumps(result, indent=1))
            return 1
    w, h = int(job.get("width", 704)), int(job.get("height", 1280))
    frames = int(job.get("frames", 72))
    fps = int(job.get("fps", 24))
    steps = int(job.get("steps", 4))
    seed = int(job.get("seed", 42))
    timeout = int(job.get("timeout_s", 5400))
    webm = os.path.join(out_dir, f"{job_id}.webm")

    denoiser = os.path.join(MODEL_DIR, job.get(
        "denoiser", "minimax_h3_ref2va_pruned-Q4_K.gguf"))
    encoder = os.path.join(MODEL_DIR, job.get(
        "encoder", "qwen3vl_32b_minimax_h3-Q2_K_M.gguf"))
    vae = os.path.join(MODEL_DIR, job.get(
        "vae", "minimax_h3_video_vae_fp16.safetensors"))

    cmd = [SD_CLI, "-M", "vid_gen",
           "--diffusion-model", denoiser,
           "--vae", vae,
           "--llm", encoder,
           "-p", job["prompt"]]
    if mode == "ref2va":
        if kf.get("first"):
            cmd += ["-r", os.path.join(job_dir, kf["first"])]
        if kf.get("last"):
            cmd += ["-r", os.path.join(job_dir, kf["last"])]
    elif mode == "fl2va":
        if kf.get("first"):
            cmd += ["--init-img", os.path.join(job_dir, kf["first"])]
        if kf.get("last"):
            cmd += ["--end-img", os.path.join(job_dir, kf["last"])]
    # Offload strategy: probe the binary's own help. --backend te=cpu
    # (encoder off-card, per the ldov README) is preferred; if this build
    # lacks --backend, fall back to --offload-to-cpu (current doc example).
    try:
        help_txt = subprocess.run([SD_CLI, "-h"], capture_output=True,
                                  text=True, timeout=60).stdout
    except Exception:
        help_txt = ""
    if "--backend" in help_txt:
        offload = ["--backend", "te=cpu"]
    else:
        offload = ["--offload-to-cpu"]
    result["offload_flags"] = offload
    cmd += ["--cfg-scale", "1.0",
            "-W", str(w), "-H", str(h),
            "--fps", str(fps), "--video-frames", str(frames),
            "--steps", str(steps), "--seed", str(seed),
            "--rng", "cpu"] + offload + [
            "--output", webm, "-v"]
    result["command"] = cmd
    with open(log_path, "a") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")

    stop = threading.Event()
    peak = {}
    th = threading.Thread(target=vram_poll, args=(stop, peak))
    th.start()
    t0 = time.time()
    rc = "NOT_STARTED"
    try:
        with open(log_path, "a") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                 cwd=job_dir)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = "TIMEOUT"
    except Exception as e:
        rc = f"EXCEPTION: {e!r}"
    stop.set()
    th.join()
    wall = time.time() - t0
    result.update({"returncode": str(rc), "wall_s": round(wall, 1),
                   "wall_min": round(wall / 60, 2),
                   "peak_vram_mb": peak.get("peak_vram_mb")})
    with open(log_path, "a") as lf:
        lf.write(f"\n[runner] rc={rc} wall={wall:.1f}s "
                 f"peak_vram_mb={peak.get('peak_vram_mb')}\n")

    if str(rc) != "0" or not os.path.exists(webm):
        result["status"] = "timeout" if rc == "TIMEOUT" else "failed"
        try:
            tail = open(log_path).read()[-2000:]
        except Exception:
            tail = ""
        result["log_tail"] = tail
        json.dump(result, open(result_path, "w"), indent=1)
        print(json.dumps(result, indent=1))
        return 1

    # ---- success: WebM -> MP4 (video only), QC frames, probe ----
    mp4 = os.path.join(out_dir, f"{job_id}.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", webm,
                        "-map", "0:v", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-r", "24", mp4],
                       capture_output=True, text=True)
    if r.returncode != 0:
        result["status"] = "failed"
        result["error"] = f"ffmpeg mp4 convert failed: {r.stderr[-500:]}"
        json.dump(result, open(result_path, "w"), indent=1)
        print(json.dumps(result, indent=1))
        return 1
    probe = sh(f"ffprobe -v error -show_entries format=duration,size "
               f"-show_entries stream=width,height,r_frame_rate,nb_frames,codec_name "
               f"-of default=noprint_wrappers=1 '{mp4}'")
    nframes = frames
    for tok in probe.splitlines():
        if tok.startswith("nb_frames="):
            try:
                nframes = int(tok.split("=", 1)[1])
            except ValueError:
                pass
    frame_ids = sorted({0, nframes // 2, max(0, nframes - 1)})
    qcs = []
    for fr in frame_ids:
        out = os.path.join(out_dir, f"{job_id}_frame{fr}.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4,
                        "-vf", f"select=eq(n\\,{fr})", "-frames:v", "1", out],
                       capture_output=True)
        if os.path.exists(out):
            qcs.append(out)
    result["status"] = "done"
    result["outputs"] = {"webm": webm, "mp4": mp4, "qc_frames": qcs,
                         "mp4_bytes": os.path.getsize(mp4),
                         "webm_bytes": os.path.getsize(webm)}
    result["probe"] = probe
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(result, open(result_path, "w"), indent=1)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
