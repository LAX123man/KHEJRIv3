"""Run one command and keep its outputs under a date-and-time stamp.

    python -m khejri khejri_run [--tag NAME] [--watch DIR ...] -- python -m khejri run_confirmatory confirm

Everything the command writes or changes under the watched directories (default: results, results_confirm) is
copied to runs/<YYYYmmdd-HHMMSS>_<tag>/ with the stamp inside the file name (confirm.csv becomes
confirm_20261125-021500.csv). The folder also holds the command line, its console output and a run.json with
the start and end time, the exit status and a SHA-256 digest of every file. One row per command is added to
runs/INDEX.csv. `python -m khejri collect_results` reads these folders and writes the comprehensive workbook.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKIP_DIRS = {"cache", "__pycache__", "runs"}


def snapshot(dirs):
    snap = {}
    for d in dirs:
        for base, subs, files in os.walk(os.path.join(ROOT, d)):
            subs[:] = [s for s in subs if s not in SKIP_DIRS]
            for f in files:
                p = os.path.join(base, f)
                st = os.stat(p)
                snap[p] = (st.st_mtime_ns, st.st_size)
    return snap


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None, help="name of the command in file names (default: command and first argument)")
    ap.add_argument("--watch", nargs="*", default=["results", "results_confirm"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by the command")
    a = ap.parse_args()
    cmd = [c for c in a.command if c != "--"] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        ap.error("no command given")
    args = cmd[1:] if cmd[0].startswith("python") else cmd
    if args and args[0] == "-m":                       # python -m module ...
        args = args[1:]
        if args and args[0] == "khejri":               # python -m khejri <command> ...
            args = args[1:]
    script = os.path.splitext(os.path.basename(args[0]))[0] if args else "command"
    first = next((c for c in args[1:] if not c.startswith("-")), "")
    tag = a.tag or "_".join(x for x in (script, first) if x)
    start = dt.datetime.now()
    stamp = start.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(ROOT, a.runs, f"{stamp}_{tag}")
    os.makedirs(out, exist_ok=True)
    before = snapshot(a.watch)
    log_path = os.path.join(out, f"console_{stamp}.log")
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    end = dt.datetime.now()
    after = snapshot(a.watch)
    files = []
    for p, sig in sorted(after.items()):
        if before.get(p) == sig:
            continue
        rel = os.path.relpath(p, ROOT)
        stem, ext = os.path.splitext(os.path.basename(rel))
        name = f"{stem}_{stamp}{ext}"
        dest = os.path.join(out, os.path.dirname(rel).replace(os.sep, "_"), name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(p, dest)
        files.append(dict(source=rel, file=os.path.relpath(dest, ROOT), bytes=sig[1], sha256=sha(dest)))
    meta = dict(tag=tag, stamp=stamp, command=" ".join(cmd), start=start.isoformat(timespec="seconds"),
                end=end.isoformat(timespec="seconds"), seconds=round((end - start).total_seconds(), 1),
                exit=proc.returncode, python=platform.python_version(), cores=os.cpu_count(), files=files)
    with open(os.path.join(out, f"run_{stamp}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    index = os.path.join(ROOT, a.runs, "INDEX.csv")
    new = not os.path.exists(index)
    with open(index, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["stamp", "tag", "command", "start", "end", "seconds", "exit", "n_files", "folder"])
        w.writerow([stamp, tag, meta["command"], meta["start"], meta["end"], meta["seconds"], proc.returncode,
                    len(files), os.path.relpath(out, ROOT)])
    print(f"{tag}: exit {proc.returncode}, {meta['seconds']} s, {len(files)} files -> {os.path.relpath(out, ROOT)}")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
