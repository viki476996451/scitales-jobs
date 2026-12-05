#!/usr/bin/env python3
"""Download the H3 GGUF teacher-encoder stack from ModelScope hub.

Source (VERIFIED 2026-12-05 via the ModelScope API file listing):
  model: unsloth/MiniMax-H3-GGUF  (mirror of the HF GGUF repo; same files)
  files (all under the repo root unless noted):
    minimax_h3_ref2va_pruned-Q4_K.gguf        10.599 GiB  (Ref2VA denoiser)
    qwen3vl_32b_minimax_h3-Q2_K_M.gguf        12.202 GiB  (teacher text encoder)
    vae/minimax_h3_video_vae_fp16.safetensors  4.850 GiB  (video VAE)
    ---- total 27.651 GiB (fits the 100 GB /mnt/workspace easily) ----
  optional (NOT downloaded by default):
    minimax_h3_fl2va_pruned-Q4_K.gguf         10.636 GiB  (FL2VA denoiser)
    vae/minimax_h3_audio_vae_fp32.safetensors  0.564 GiB  (audio VAE; SciTales
                                                          dubs narration later)
  Also verified present on ModelScope: Comfy-Org/MiniMax-H3 (same VAE file,
  4.850 GiB, plus BF16/FP8 variants) as a fallback source for the VAE.

Why ModelScope, not Hugging Face: the instance's egress blocks
huggingface.co:443 (timeout) but the instance IS a ModelScope notebook, so
modelscope.cn is the platform's own service and should be reachable.
Download uses the `modelscope` Python SDK (usually preinstalled in DSW
images; installed here if missing). No token is needed for public models.

Usage (on the instance):
  python3 scripts/download_weights_ms.py [--dest DIR] [--with-fl2va]
  Default dest: /mnt/workspace/h3gguf (MODEL_DIR in paths.env).
  Verifies every file's size against the listing above and re-downloads
  mismatches (snapshot_download resumes by itself).
"""
import argparse
import os
import sys

MODEL_ID = "unsloth/MiniMax-H3-GGUF"
# path in repo -> expected size in bytes (from the live ModelScope listing)
WANT = {
    "minimax_h3_ref2va_pruned-Q4_K.gguf": 11381096544,
    "qwen3vl_32b_minimax_h3-Q2_K_M.gguf": 13102161024,
    "vae/minimax_h3_video_vae_fp16.safetensors": 5207808496,
}
OPTIONAL_FL2VA = {
    "minimax_h3_fl2va_pruned-Q4_K.gguf": 11420663904,
}
# sizes are the listing's byte counts rounded to the GiB values above;
# verify with a tolerance (listing rounds to 3 decimals in GiB).
TOL = 64 * 1024 * 1024  # 64 MiB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="/mnt/workspace/h3gguf")
    ap.add_argument("--with-fl2va", action="store_true",
                    help="also download the FL2VA denoiser (+10.636 GiB)")
    args = ap.parse_args()
    want = dict(WANT)
    if args.with_fl2va:
        want.update(OPTIONAL_FL2VA)
    os.makedirs(args.dest, exist_ok=True)

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        print("modelscope SDK missing; installing...", file=sys.stderr)
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "-q", "modelscope"])
        from modelscope.hub.snapshot_download import snapshot_download

    allow = sorted(want)
    print(f"downloading {len(allow)} files from {MODEL_ID} -> {args.dest}")
    snapshot_download(MODEL_ID, allow_patterns=allow, cache_dir=args.dest,
                      local_dir=args.dest)
    # snapshot_download with local_dir places files at <dest>/<path>
    ok, bad = [], []
    for rel, expect in want.items():
        p = os.path.join(args.dest, rel)
        got = os.path.getsize(p) if os.path.exists(p) else -1
        (ok if abs(got - expect) <= TOL else bad).append((rel, expect, got))
    for rel, expect, got in ok:
        print(f"OK   {rel}: {got/2**30:.3f} GiB (expect {expect/2**30:.3f})")
    for rel, expect, got in bad:
        print(f"BAD  {rel}: got {got} bytes, expect {expect}",
              file=sys.stderr)
    if bad:
        print("size mismatch -- re-run to resume/repair", file=sys.stderr)
        return 1
    total = sum(os.path.getsize(os.path.join(args.dest, r)) for r in want)
    print(f"all files verified: {total/2**30:.3f} GiB in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
