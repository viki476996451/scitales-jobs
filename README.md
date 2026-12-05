# scitales-jobs — SciTales job queue for the ModelScope GPU instance

Jobs go in through GitHub; results stay on the instance until fetched.
No SSH, no tokens on the instance, ever.

## Why GitHub (not a tunnel)

The reverse SSH tunnel is **dead**: the ModelScope instance's outbound SSH
(port 22) is filtered — TCP connects but no data flows back, to Tokyo and
to GitHub alike, and Tokyo never sees the connection (verified 2026-12-05).
What works from the instance: `github.com:443` (HTTPS 200). What does not:
SSH port 22, `huggingface.co:443` (timeout). So the instance pulls this
public repo over HTTPS, runs jobs, and leaves results on disk. The only
way in or out for a job is a `git pull` / a browser download.

Instance: PAI-DSW notebook, A10 24GB, 8 vCPU / 32GB, 100 GB persistent at
`/mnt/workspace` (only that path survives a stop), root, Ubuntu 22.04 +
CUDA 13 + torch 2.13. Single run caps at ~8 h, idle auto-stop 1 h.
GPU quota ~35.5 h left (one-time 36 h grant). **Do not stop the instance**
(user decision 2026-12-05: restart needs re-verification).

## Prerequisite (one-time, parent agent)

1. This repo exists at `https://github.com/viki476996451/scitales-jobs`
   (public). It was NOT created by automation: the Muse GitHub App
   returns 403 on repo creation (`Resource not accessible by integration`)
   and the `gh` CLI is not logged in. Create it in the browser.
2. Install the Muse GitHub App on this repo (repo selection) so the
   connector can push job files. Without it, `submit_job.py` fails 403.

## 1. Start the instance side (WebIDE terminal, copy-paste)

```bash
cd /mnt/workspace && git clone https://github.com/viki476996451/scitales-jobs.git
cd scitales-jobs && bash scripts/setup_instance_gguf.sh
```

Setup does: env report + egress probe -> clone stable-diffusion.cpp ->
build `sd-cli` from source (CUDA; release binaries need glibc 2.43, the
instance has 2.35) -> download the GGUF weights from ModelScope hub
(`weights.md`, 27.651 GiB, verified) -> write `paths.env`.
Build takes ~10-20 min. If it fails, it prints the exact missing piece.

Then start the poller (leave it running in the background):

```bash
cd /mnt/workspace/scitales-jobs && nohup bash poller/poll.sh > poller.log 2>&1 &
```

The poller loops: `git pull` -> run each new job dir (one at a time) ->
sleep 60 s. A job is new when `jobs/<id>/job.json` exists and neither
`jobs/<id>/out/result.json` nor `jobs/<id>/.running` exists. Failed jobs
still write `result.json`, so the poller never retries them. To re-run a
job, delete its `out/` dir (cloud side, via the connector) and the
poller picks it up again.

## 2. Submit a job (cloud side)

```bash
# prepare a job dir: job.json + ref/first.png (704x1280 PNG)
#   cp jobs/ep59-shot01-test/job.json myjob/job.json   # then edit
#   mkdir -p myjob/ref && cp <reference-704x1280.png> myjob/ref/first.png
python3 scripts/submit_job.py myjob
```

The reference image is base64-embedded into `job.json` (`ref_image_b64`)
before upload: the GitHub connector cannot push binary files
(`push_files` is UTF-8-only, 16 MiB cap). The poller decodes it back to
`ref/first.png` on the instance. Upload goes through the connector CLI
(`create_or_update_file`); no credential is ever in the script or the job.

## 3. Job format (`job.json`)

| field | example | notes |
|---|---|---|
| `job_id` | `ep59-shot01-test` | also the directory name under `jobs/` |
| `episode`, `shot` | 59, 1 | |
| `mode` | `ref2va` | `ref2va` (reference-image face lock, production) \| `fl2va` (first/last frame) \| `t2va` |
| `prompt` | full text | for `ref2va`, refer to the image as `<Picture 1>` |
| `width`, `height` | 704, 1280 | |
| `frames`, `fps` | 72, 24 | 72 frames = 3 s at 24 fps |
| `steps` | 4 | diffusion steps (ldov example value) |
| `seed` | 42 | |
| `denoiser` | `minimax_h3_ref2va_pruned-Q4_K.gguf` | file in `MODEL_DIR` |
| `encoder` | `qwen3vl_32b_minimax_h3-Q2_K_M.gguf` | teacher encoder (NOT the MiniStack student) |
| `vae` | `minimax_h3_video_vae_fp16.safetensors` | |
| `keyframes.first` | `ref/first.png` | `ref2va`: reference image; `fl2va`: first frame |
| `keyframes.last` | null | `fl2va` only: last frame |
| `ref_image_b64` | null in repo | filled in by `submit_job.py` at submit time |
| `timeout_s` | 5400 | runner kills the job past this |

One job = one 3 s shot. The runner (`poller/run_job_gguf.py`) builds the
`sd-cli -M vid_gen` command (flags verified against the current
stable-diffusion.cpp `docs/models/minimax_h3.md`), polls `nvidia-smi`
every 10 s for peak VRAM, converts WebM -> MP4 (video only, libx264),
extracts QC frames (first/mid/last), and always writes
`jobs/<id>/out/result.json` (even on failure/timeout).

## 4. Fetch results

Results stay on the instance: `jobs/<id>/out/` holds `<id>.mp4`,
`<id>.webm`, `<id>_frame{0,mid,last}.png`, `run.log`, `result.json`.
Fetch them via the WebIDE/browser download (no push-from-instance flow
exists, by design: the instance holds no token).

## 5. Runtime + weights

- Runtime: `sd-cli` (stable-diffusion.cpp), built from source with CUDA.
  Release binaries need glibc 2.43 and do not run on this instance
  (verified on Ubuntu 24.04). DGL scripts
  (`minimax-h3-first-last-frame.dgl`, `minimax-h3-reference-guides.dgl`)
  are fetched by setup as a fallback invocation if the legacy `-M vid_gen`
  CLI is ever removed.
- Weights: H3 GGUF teacher-encoder stack, 27.651 GiB, from ModelScope hub
  (`unsloth/MiniMax-H3-GGUF`) — see `weights.md` for the verified file
  list, sizes, and download commands. Hugging Face is blocked from the
  instance; the ncnn weights (121.7 GiB minimal) do not fit the 100 GB
  disk, which is why this is the GGUF stack, not ncnn.

## 6. Open risks (unverified until the first job runs)

1. **Egress**: setup probes github/modelscope/pypi/ubuntu-archive from the
   instance. If PyPI or the Ubuntu archive is blocked, the build may need
   another route (ComfyUI-GGUF is the documented fallback runtime: pure
   Python/torch, no compile — not implemented in this repo).
2. **Build**: cmake/g++/nvcc must be present or installable on the
   instance; a failed build stops setup with the exact missing piece.
3. **VRAM**: encoder 12.2 GiB + denoiser 10.6 GiB + VAE/activations on a
   24 GiB card. The runner probes the binary's own help: it uses
   `--backend te=cpu` (encoder off-card, per the ldov README) when the
   flag exists, otherwise falls back to `--offload-to-cpu` (current doc
   example). The choice is recorded in `result.json` as `offload_flags`.
4. **Speed**: first shot is the measurement (expect 10-30 min wall; the
   text-encoder pass dominates). One shot per invocation means ~4-12 h
   per episode — too slow for daily; joined FL2VA (several segments per
   invocation) is the phase-2 fix, only after the first shot proves
   quality.
5. **Quality**: face lock via Ref2VA and payoff-motion survival are both
   unverified for this stack. Judge the first shot against the GCP H3
   output for the same shot (`ds-ep59/shot01.mp4`); motion was the failure
   mode in the Wan2.2 trial (3/3 shots), not face or style.

## Files

| path | what |
|---|---|
| `README.md` | this file |
| `weights.md` | verified weights source, files, sizes |
| `jobs/ep59-shot01-test/job.json` | example job (Ref2VA, Ep59 shot 1; no image embedded) |
| `poller/poll.sh` | instance-side pull-and-run loop |
| `poller/run_job.sh` | runner wrapper |
| `poller/run_job_gguf.py` | one-shot runner (sd-cli, VRAM poll, MP4+QC, result.json) |
| `scripts/setup_instance_gguf.sh` | instance setup (env -> build sd-cli -> weights -> paths.env) |
| `scripts/download_weights_ms.py` | ModelScope weights download + size verification |
| `scripts/submit_job.py` | cloud-side submit (embed ref image, push via connector) |
