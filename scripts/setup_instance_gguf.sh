#!/bin/bash
# Instance setup for the GGUF H3 job flow (runs ON the ModelScope instance,
# in the WebIDE terminal, from the cloned repo root).
#
#   cd /mnt/workspace/scitales-jobs && bash scripts/setup_instance_gguf.sh
#
# Steps: env report -> egress probe -> clone stable-diffusion.cpp ->
# build sd-cli from source (CUDA; release binaries need glibc 2.43, the
# instance has 2.35, so no release binary will run) -> download the GGUF
# weights from ModelScope hub -> verify sd-cli + weights -> write paths.env.
#
# The build is the long pole (~10-20 min). If it fails, the script prints
# the exact missing piece and stops; do NOT guess past a build error.
# Fallback runtime (not implemented here): ComfyUI-GGUF (pure Python/torch,
# which is preinstalled) -- see README.md.
set -u
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WS=/mnt/workspace
SD_DIR="$WS/sd.cpp"
MODEL_DIR="$WS/h3gguf"
echo "== env =="
nvidia-smi -L 2>&1 | head -3
df -h "$WS" / 2>&1 | head -5
free -g | head -2
python3 --version; git --version
for t in cmake g++ nvcc; do command -v $t >/dev/null && echo "$t: $(command -v $t)" || echo "$t: MISSING"; done

echo "== egress probe (from the instance) =="
for u in https://github.com https://modelscope.cn https://pypi.org https://archive.ubuntu.com https://huggingface.co; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$u" || echo FAIL)
  echo "$u -> $code"
done

echo "== clone stable-diffusion.cpp =="
if [ -d "$SD_DIR/.git" ]; then
  git -C "$SD_DIR" pull --ff-only -q || echo "git pull failed (offline?); continuing with existing checkout"
else
  git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp.git "$SD_DIR" || { echo "FATAL: cannot clone stable-diffusion.cpp"; exit 1; }
fi

echo "== build sd-cli (CUDA) =="
if ! command -v cmake >/dev/null || ! command -v g++ >/dev/null; then
  echo "cmake/g++ missing; trying apt (needs archive.ubuntu.com)..."
  sudo apt-get update -qq && sudo apt-get install -y -qq cmake g++ || { echo "FATAL: cannot install build tools"; exit 1; }
fi
if ! command -v nvcc >/dev/null; then
  echo "WARNING: nvcc missing -- CUDA toolkit not on PATH. Trying common locations..."
  for d in /usr/local/cuda/bin /usr/local/cuda-13.0/bin /opt/cuda/bin; do
    [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && echo "found nvcc in $d"
  done
fi
command -v nvcc >/dev/null || { echo "FATAL: no nvcc -- cannot build the CUDA backend. See README fallback (ComfyUI-GGUF)."; exit 1; }
# Vulkan is optional: if headers exist, enable it too (helps VAE decode paths).
VULKAN_FLAG="-DSD_VULKAN=OFF"
if [ -f /usr/include/vulkan/vulkan.h ]; then VULKAN_FLAG="-DSD_VULKAN=ON"; echo "Vulkan headers present: enabling Vulkan as well"; fi
cmake -S "$SD_DIR" -B "$SD_DIR/build" -DSD_CUDA=ON $VULKAN_FLAG -DCMAKE_BUILD_TYPE=Release || { echo "FATAL: cmake configure failed"; exit 1; }
cmake --build "$SD_DIR/build" --config Release -j "$(nproc)" --target sd-cli || { echo "FATAL: sd-cli build failed"; exit 1; }
SD_CLI="$SD_DIR/build/bin/sd-cli"
[ -x "$SD_CLI" ] || SD_CLI="$(find "$SD_DIR/build" -name sd-cli -type f | head -1)"
[ -x "$SD_CLI" ] || { echo "FATAL: sd-cli binary not found after build"; exit 1; }
echo "sd-cli built: $SD_CLI"
"$SD_CLI" -h 2>&1 | head -5 || echo "WARNING: sd-cli -h failed (check glibc/loader errors above)"

echo "== fetch DGL fallback scripts (H3 first-last-frame + reference) =="
mkdir -p "$WS/sd.cpp-dgl"
for f in minimax-h3-first-last-frame.dgl minimax-h3-reference-guides.dgl minimax-h3-text-to-av.dgl pi-h3-text-to-av.dgl; do
  curl -sL --max-time 30 -o "$WS/sd.cpp-dgl/$f" "https://raw.githubusercontent.com/leejet/stable-diffusion.cpp/master/docs/dgl/minimax_h3/$f" && echo "got $f" || echo "FAILED $f (DGL fallback unavailable; legacy CLI is primary)"
done

echo "== download weights (ModelScope hub) =="
python3 "$REPO_DIR/scripts/download_weights_ms.py" --dest "$MODEL_DIR" || { echo "FATAL: weights download/verify failed"; exit 1; }

echo "== write paths.env =="
cat > "$REPO_DIR/paths.env" <<EOF
SD_CLI=$SD_CLI
MODEL_DIR=$MODEL_DIR
EOF
cat "$REPO_DIR/paths.env"
echo "== setup done. Start the poller with: =="
echo "cd $REPO_DIR && nohup bash poller/poll.sh > poller.log 2>&1 &"
