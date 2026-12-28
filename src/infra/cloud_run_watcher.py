"""
Zero-quota sentinel watcher for long-running remote GPU training jobs.

Monitors a remote artifact folder (e.g., Google Drive via an authenticated CLI backend)
using low-frequency metadata polling instead of browser screenshots/DOM polling,
preventing host OS sleep on Windows while awaiting completion.

Exit codes:
  0 -> `DONE_<PHASE>.json` detected (downloads summary/metrics/bundle + SHA-256 check)
  2 -> `ERROR_<PHASE>.txt` or `ERROR_GPU.txt` detected (or bundle SHA-256 mismatch)
  3 -> Stale `HEARTBEAT_<PHASE>.json` or startup/hard timeout reached
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(enable: bool) -> bool:
    """Prevents Windows system sleep (monitor remains free to turn off)."""
    if os.name != "nt":
        return False
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
    try:
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)))
    except Exception:
        return False


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_cli(cli_name: str, *args: str) -> List[str]:
    if os.name == "nt":
        resolved = shutil.which(cli_name)
        if resolved:
            return [resolved, *args]
        return ["cmd", "/c", cli_name, *args]
    return [cli_name, *args]


def list_remote_folder(cli_name: str, folder_id: str, retries: int = 4) -> List[Dict]:
    cmd = resolve_cli(cli_name, "readonly", "ls", folder_id, "--json")
    last_err = ""
    for attempt in range(retries):
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode == 0:
            data = json.loads(res.stdout or "[]")
            return list(data["files"]) if isinstance(data, dict) and "files" in data else list(data)
        last_err = res.stderr.strip() or res.stdout.strip()
        if attempt < retries - 1:
            time.sleep(min(5 * (attempt + 1), 20))
    raise RuntimeError(f"Remote list failed after {retries} attempts: {last_err}")


def download_remote_file(cli_name: str, file_id: str, out_path: str, retries: int = 5) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = resolve_cli(cli_name, "readonly", "download", file_id, "--out", out_path)
    last_err = ""
    for attempt in range(retries):
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode == 0:
            return
        last_err = res.stderr.strip() or res.stdout.strip()
        if attempt < retries - 1:
            time.sleep(min(6 * (attempt + 1), 25))
    raise RuntimeError(f"Remote download failed after {retries} attempts: {last_err}")


def parse_iso_utc(ts: str) -> Optional[float]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-quota remote GPU job sentinel watcher.")
    parser.add_argument("--folder-id", required=True, help="Remote folder identifier")
    parser.add_argument("--phase", default="RUN1", help="Sentinel phase tag (e.g. PHASE1B)")
    parser.add_argument("--out-dir", default="./results", help="Local directory for downloaded artifacts")
    parser.add_argument("--cli", default="gdrive", help="Authenticated storage CLI binary")
    parser.add_argument("--poll-sec", type=int, default=120)
    parser.add_argument("--stale-heartbeat-min", type=int, default=25)
    parser.add_argument("--startup-grace-min", type=int, default=15)
    parser.add_argument("--hard-timeout-min", type=int, default=150)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    phase = args.phase.upper()
    done_name = f"DONE_{phase}.json"
    err_name = f"ERROR_{phase}.txt"
    gpu_err_name = "ERROR_GPU.txt"
    hb_name = f"HEARTBEAT_{phase}.json"
    default_bundle = f"bundle_{phase.lower()}.zip"

    awake = set_keep_awake(True)
    start_ts = time.time()
    last_hb: Dict = {}
    try:
        if args.dry_run:
            items = list_remote_folder(args.cli, args.folder_id)
            print(json.dumps({"event": "DRY_RUN_OK", "keep_awake": awake, "items": [i.get("name") for i in items]}, indent=2))
            return 0

        os.makedirs(args.out_dir, exist_ok=True)
        while True:
            now = time.time()
            elapsed_min = (now - start_ts) / 60.0
            try:
                items = list_remote_folder(args.cli, args.folder_id)
            except Exception as exc:
                if elapsed_min >= args.hard_timeout_min:
                    print(json.dumps({"event": "HARD_TIMEOUT", "error": str(exc), "last_heartbeat": last_hb}, indent=2))
                    return 3
                time.sleep(min(args.poll_sec, 60))
                continue

            by_name: Dict[str, Dict] = {}
            for it in items:
                n = it.get("name")
                if n and (n not in by_name or str(it.get("modifiedTime", "")) >= str(by_name[n].get("modifiedTime", ""))):
                    by_name[n] = it

            if done_name in by_name:
                done_path = os.path.join(args.out_dir, done_name)
                download_remote_file(args.cli, by_name[done_name]["id"], done_path)
                done_data = json.load(open(done_path, "r", encoding="utf-8"))
                downloaded = [done_path]

                if "metrics.json" in by_name:
                    m_path = os.path.join(args.out_dir, "metrics.json")
                    download_remote_file(args.cli, by_name["metrics.json"]["id"], m_path)
                    downloaded.append(m_path)

                target_bundle = done_data.get("bundle_file") or default_bundle
                if target_bundle in by_name:
                    b_path = os.path.join(args.out_dir, target_bundle)
                    download_remote_file(args.cli, by_name[target_bundle]["id"], b_path)
                    downloaded.append(b_path)
                    actual_sha = sha256_file(b_path)
                    expected_sha = done_data.get("bundle_sha256")
                    if expected_sha and actual_sha != expected_sha:
                        print(json.dumps({"event": "SHA256_MISMATCH", "actual": actual_sha, "expected": expected_sha}, indent=2))
                        return 2

                print(json.dumps({"event": "DONE", "elapsed_min": round(elapsed_min, 2), "downloaded": downloaded}, indent=2))
                return 0

            for ename in (gpu_err_name, err_name):
                if ename in by_name:
                    e_path = os.path.join(args.out_dir, ename)
                    download_remote_file(args.cli, by_name[ename]["id"], e_path)
                    text = open(e_path, "r", encoding="utf-8", errors="replace").read()
                    print(json.dumps({"event": "ERROR", "file": ename, "tail": text[-4000:]}, indent=2))
                    return 2

            if hb_name in by_name:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tf:
                    tmp = tf.name
                try:
                    download_remote_file(args.cli, by_name[hb_name]["id"], tmp)
                    hb = json.load(open(tmp, "r", encoding="utf-8"))
                    last_hb = hb
                    hb_ts = parse_iso_utc(str(hb.get("timestamp_utc", ""))) or now
                    age_min = (now - hb_ts) / 60.0
                    print(f"[watch] stage={hb.get('stage')} pct={hb.get('progress_pct')}% age={age_min:.1f}m", flush=True)
                    if age_min >= args.stale_heartbeat_min:
                        print(json.dumps({"event": "STALE_HEARTBEAT", "age_min": round(age_min, 2), "heartbeat": hb}, indent=2))
                        return 3
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
            elif elapsed_min >= args.startup_grace_min:
                print(json.dumps({"event": "STARTUP_TIMEOUT", "elapsed_min": round(elapsed_min, 2)}, indent=2))
                return 3

            if elapsed_min >= args.hard_timeout_min:
                print(json.dumps({"event": "HARD_TIMEOUT", "elapsed_min": round(elapsed_min, 2), "last_heartbeat": last_hb}, indent=2))
                return 3

            time.sleep(args.poll_sec)
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
