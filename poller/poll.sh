#!/bin/bash
# Instance-side job poller for scitales-jobs (ModelScope GPU instance).
#
# The instance has NO inbound SSH and NO token: it only ever pulls this
# PUBLIC repo over HTTPS (github.com:443 works from the instance) and runs
# jobs locally. Results stay under jobs/<job-id>/out/ on the instance until
# fetched via the WebIDE/browser download. Nothing here pushes anywhere.
#
# Run once (foreground) from the repo root on the instance:
#   cd /mnt/workspace/scitales-jobs && nohup bash poller/poll.sh > poller.log 2>&1 &
#
# Loop: git pull -> run each new job dir (one at a time, oldest first) ->
# sleep 60 s. A job is "new" when jobs/<id>/job.json exists and neither
# jobs/<id>/out/result.json nor jobs/<id>/.running exists.
# A failed job still writes result.json (status failed/timeout), so the
# poller moves on and never retries it. To re-run a job, delete its out/
# dir and .running file from the repo (cloud side) and let the poller pick
# it up again.
set -u
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR" || exit 1
echo "[poller] started $(date -u +%FT%TZ) in $REPO_DIR"

while true; do
  if ! git pull --ff-only -q 2>> poller.log; then
    echo "[poller] $(date -u +%FT%TZ) git pull failed; retry in 60s" >> poller.log
    sleep 60
    continue
  fi
  # oldest job.json first (by mtime)
  for job_json in $(ls -t jobs/*/job.json 2>/dev/null | tac); do
    job_dir="$(dirname "$job_json")"
    job_id="$(basename "$job_dir")"
    [ -f "$job_dir/out/result.json" ] && continue
    [ -f "$job_dir/.running" ] && continue
    echo "[poller] $(date -u +%FT%TZ) starting $job_id" | tee -a poller.log
    touch "$job_dir/.running"
    bash poller/run_job.sh "$job_dir" >> "$job_dir/out/run.log" 2>&1
    rm -f "$job_dir/.running"
    echo "[poller] $(date -u +%FT%TZ) finished $job_id" | tee -a poller.log
  done
  sleep 60
done
