#!/bin/bash
# Wrapper: run one job dir with the GGUF runner.
# Usage: bash poller/run_job.sh <job_dir>
# paths.env (written by scripts/setup_instance_gguf.sh) lives in the repo
# root and is loaded by run_job_gguf.py (it also checks poller/paths.env).
set -u
JOB_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
python3 "$SCRIPT_DIR/run_job_gguf.py" "$JOB_DIR"
