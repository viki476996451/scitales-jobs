# Weights — H3 GGUF teacher-encoder stack (VERIFIED on ModelScope hub)

Verified 2026-12-05 via the ModelScope API file listing (exact byte sizes).
Hugging Face is blocked from the instance (huggingface.co:443 times out),
so weights come from ModelScope hub, the platform's own service.

## Source

Model: **`unsloth/MiniMax-H3-GGUF`** on ModelScope
(`https://modelscope.cn/models/unsloth/MiniMax-H3-GGUF`).
It mirrors the Hugging Face GGUF repo file-for-file (names and sizes match
the HF `ldov/MiniMax-H3-GGUF` listing). Fallback source for the VAE only:
`Comfy-Org/MiniMax-H3` on ModelScope (same VAE file, 4.850 GiB).

## The stack (downloaded by `scripts/download_weights_ms.py`)

| file | size | role |
|---|---|---|
| `minimax_h3_ref2va_pruned-Q4_K.gguf` | 10.599 GiB (11,381,096,544 B) | Ref2VA denoiser — reference-image face lock |
| `qwen3vl_32b_minimax_h3-Q2_K_M.gguf` | 12.202 GiB (13,102,161,024 B) | Qwen3-VL-32B **teacher** text/vision encoder (NOT the MiniStack student) |
| `vae/minimax_h3_video_vae_fp16.safetensors` | 4.850 GiB (5,207,808,496 B) | video VAE |
| **total** | **27.651 GiB** | fits the 100 GB `/mnt/workspace` easily |

Optional (not downloaded by default):
| file | size | role |
|---|---|---|
| `minimax_h3_fl2va_pruned-Q4_K.gguf` | 10.636 GiB (11,420,663,904 B) | FL2VA denoiser (first/last-frame mode) |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.564 GiB | audio VAE (skipped: SciTales dubs narration later) |

## Download (on the instance)

```bash
python3 scripts/download_weights_ms.py --dest /mnt/workspace/h3gguf
python3 scripts/download_weights_ms.py --dest /mnt/workspace/h3gguf --with-fl2va  # +10.636 GiB
```

Uses the `modelscope` Python SDK (`snapshot_download`, public model, no
token). Sizes are verified against the table above after download.
`scripts/setup_instance_gguf.sh` runs this automatically.

## Runtime

`sd-cli` from stable-diffusion.cpp, built from source on the instance
(CUDA). The release binaries need glibc 2.43 (verified: they fail on
Ubuntu 24.04, and the instance is 22.04 with glibc 2.35), so no release
binary will run there. See `scripts/setup_instance_gguf.sh`.
