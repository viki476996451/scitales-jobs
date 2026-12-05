#!/usr/bin/env python3
"""Submit a job to the scitales-jobs repo (cloud side).

Usage:
  python3 scripts/submit_job.py <job_dir> [--owner viki476996451]
                                           [--repo scitales-jobs]
                                           [--branch main]

<job_dir> must contain job.json and, for ref2va/fl2va, ref/first.png
(704x1280 PNG). The reference image is base64-embedded into job.json as
`ref_image_b64` before upload, because the GitHub connector cannot push
binary files (push_files is UTF-8-only, 16 MiB cap) and the instance has
no SSH. The poller on the instance decodes it back to ref/first.png.

Upload goes through the GitHub connector CLI (/opt/hatch/bin/github,
create_or_update_file). No credential is ever embedded in this script or
in the job: the connector's own authenticated session does the write.
Prerequisite (one-time, done by the parent agent): the repo
viki476996451/scitales-jobs exists AND the Muse GitHub App is installed
on it; otherwise the push fails with 403 and this script reports it.

The script prints the job URL on success. It does NOT run the job -- the
instance poller picks it up within ~60 s of `git pull`.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys

GH = "/opt/hatch/bin/github"
MAX_JOB_JSON_BYTES = 10 * 1024 * 1024


def gh(*args):
    r = subprocess.run([GH, *args], capture_output=True, text=True,
                       timeout=180)
    return r.returncode, r.stdout + r.stderr


def gh_tool(name, arguments, read=False):
    cmd = ["call-read-tool" if read else "call-tool",
           "--name", name, "--arguments-json", json.dumps(arguments)]
    return gh(*cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--owner", default="viki476996451")
    ap.add_argument("--repo", default="scitales-jobs")
    ap.add_argument("--branch", default="main")
    args = ap.parse_args()

    job_dir = os.path.abspath(args.job_dir)
    job_path = os.path.join(job_dir, "job.json")
    if not os.path.exists(job_path):
        print(f"no job.json in {job_dir}", file=sys.stderr)
        return 2
    job = json.load(open(job_path))
    job_id = job.get("job_id") or os.path.basename(job_dir)
    mode = job.get("mode", "ref2va")
    for f in ("prompt",):
        if not job.get(f):
            print(f"job.json missing required field: {f}", file=sys.stderr)
            return 2
    # embed the reference image (base64) -- the connector cannot push binary
    ref_rel = (job.get("keyframes", {}) or {}).get("first")
    ref_file = os.path.join(job_dir, ref_rel) if ref_rel else None
    if mode in ("ref2va", "fl2va"):
        if not ref_file or not os.path.exists(ref_file):
            print(f"{mode} needs {ref_rel or 'ref/first.png'} in the job dir",
                  file=sys.stderr)
            return 2
        with open(ref_file, "rb") as fh:
            job["ref_image_b64"] = base64.b64encode(fh.read()).decode()
        print(f"embedded {ref_rel} "
              f"({os.path.getsize(ref_file)} bytes -> "
              f"{len(job['ref_image_b64'])} b64 chars)")
    content = json.dumps(job, indent=1, ensure_ascii=False)
    if len(content.encode()) > MAX_JOB_JSON_BYTES:
        print(f"job.json too large: {len(content.encode())} bytes "
              f"(limit {MAX_JOB_JSON_BYTES})", file=sys.stderr)
        return 2

    repo_path = f"jobs/{job_id}/job.json"
    base = {"owner": args.owner, "repo": args.repo, "branch": args.branch,
            "path": repo_path, "content": content,
            "message": f"job {job_id} (ep{job.get('episode')} shot {job.get('shot')})"}
    rc, out = gh_tool("create_or_update_file", base)
    if rc != 0 or "isError" in out and '"isError":true' in out.replace(" ", ""):
        # file may already exist: fetch its blob SHA and retry as an update
        rc2, out2 = gh_tool("get_file_contents",
                            {"owner": args.owner, "repo": args.repo,
                             "path": repo_path, "ref": args.branch}, read=True)
        m = re.search(r'"sha"\s*:\s*"([0-9a-f]{40})"', out2)
        if rc2 != 0 or not m:
            print("upload failed and could not get existing file SHA.",
                  file=sys.stderr)
            print(out, file=sys.stderr)
            print(out2, file=sys.stderr)
            return 1
        base["sha"] = m.group(1)
        rc, out = gh_tool("create_or_update_file", base)
        if rc != 0:
            print("upload failed on retry:", file=sys.stderr)
            print(out, file=sys.stderr)
            return 1
    print(f"submitted job {job_id}")
    print(f"https://github.com/{args.owner}/{args.repo}/blob/"
          f"{args.branch}/{repo_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
