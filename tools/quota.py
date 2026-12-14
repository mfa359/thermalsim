"""Read just the current Codex thread's usage event. Save local source snapshots on change."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def read_limit(file):
    if not file:
        return None
    with file.open("rb") as stream:
        stream.seek(max(0, file.stat().st_size - 2097152))
        rows = stream.read().splitlines()
    for row in reversed(rows):
        if b'"token_count"' not in row[:220]:
            continue
        try:
            event = json.loads(row)
            data = event["payload"]
            if event.get("type") != "event_msg" or data.get("type") != "token_count":
                continue
            limits = data.get("rate_limits") or {}
            if limits.get("limit_id") not in ("codex", None):
                continue
            for key in ("primary", "secondary"):
                slot = limits.get(key) or {}
                if slot.get("window_minutes") == 300 and slot.get("resets_at", 0) > time.time():
                    return float(slot["used_percent"]), int(slot["resets_at"])
        except (ValueError, KeyError, TypeError):
            continue
    return None


def current_session():
    thread = os.environ.get("CODEX_THREAD_ID", "")
    if not thread or any(c not in "0123456789abcdef-" for c in thread.lower()):
        return None
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    return next((home / "sessions").glob(f"*/*/*/rollout-*-{thread}.jsonl"), None)


def check():
    try:
        limit = read_limit(current_session())
    except OSError:
        limit = None
    if limit:
        used, reset = limit
        when = dt.datetime.fromtimestamp(reset).astimezone().isoformat()
        print(f"Latest 5h usage {used:g}% used. Reset {when} (epoch {reset}).", flush=True)
    else:
        used = 0
        print("5h usage unavailable. Using time-based saves.", flush=True)
    if used >= 85:
        print("Save the handoff and finish the current milestone now.", flush=True)
    return used


def snapshot():
    subprocess.run(["pwsh.exe", "-NoProfile", "-File", str(ROOT / "checkpoint.ps1"), "autosave"],
                   cwd=ROOT, check=True)


def fingerprint():
    files = [f for folder in ("src", "tests", "tools", "examples") for f in (ROOT / folder).rglob("*.py")]
    files += [f for f in ROOT.iterdir() if f.suffix in (".md", ".toml", ".ps1", ".bat")]
    return sorted((str(f), f.stat().st_mtime_ns) for f in files if f.is_file())


def watch():
    last, saved, idle = None, 0, 0
    while idle < 60:
        used = check()
        state = fingerprint()
        idle = idle + 1 if state == last else 0
        if state != last and (used >= 85 or time.monotonic() - saved >= 300 or last is None):
            snapshot()
            last, saved = state, time.monotonic()
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.watch:
        watch()
    elif check() >= 85:
        snapshot()
