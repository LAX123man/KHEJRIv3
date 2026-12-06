"""Comprehensive workbook with the results of every command that was run through khejri_run.

    python -m khejri collect_results [--runs runs] [--out runs]

Reads runs/INDEX.csv and the run_<stamp>.json of every command and writes
runs/KHEJRI_all_results_<YYYYmmdd-HHMMSS>.xlsx with

  README     what the workbook holds and how it was made
  INDEX      one row per command: stamp, command line, start, end, seconds, exit status, folder
  FILES      every stamped result file: command, stamped name, size, SHA-256, rows
  HV_SUMMARY mean hypervolume of every method and environment in every result table that has one
  CONSOLE    the last lines of the console output of every command
  <stamp>_<file>   one sheet per tabular result (csv) of every command, all rows

Pickled fronts are listed in FILES but not copied into sheets.
"""
import argparse
import datetime as dt
import json
import os
import re

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAX_ROWS = 1_000_000


def sheet_name(stamp, stem, used):
    stem = re.sub(r"_\d{8}-\d{6}$", "", stem)
    base = re.sub(r"[\[\]:*?/\\]", "_", f"{stamp[4:8]}{stamp[9:13]}_{stem}")[:31]
    name, k = base, 1
    while name in used:
        k += 1
        name = base[:28] + f"_{k}"
    used.add(name)
    return name


FORMULA = ("=", "+", "-", "@")


def cell_text(v):
    """A text cell exactly as written: control characters (progress bars, colours) removed, and text that a
    spreadsheet would read as a formula kept as text."""
    if not isinstance(v, str):
        return v
    v = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", v)
    v = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)
    return " " + v if v.startswith(FORMULA) and not re.fullmatch(r"[-+]?\d[\d.eE+-]*", v) else v


def clean(df):
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(cell_text)
    df.columns = [cell_text(str(c)) for c in df.columns]
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    runs = os.path.join(ROOT, a.runs)
    index = pd.read_csv(os.path.join(runs, "INDEX.csv"))
    index = index.drop_duplicates("stamp", keep="last").sort_values("stamp")
    stamp_now = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(ROOT, a.out, f"KHEJRI_all_results_{stamp_now}.xlsx")
    files, hv_rows, console, tables = [], [], [], []
    for _, r in index.iterrows():
        meta_path = os.path.join(ROOT, r.folder, f"run_{r.stamp}.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"files": []}
        log = os.path.join(ROOT, r.folder, f"console_{r.stamp}.log")
        if os.path.exists(log):
            lines = open(log, errors="replace").read().splitlines()
            for ln in lines[-25:]:
                console.append([r.stamp, r.tag, ln])
        for fi in meta["files"]:
            path = os.path.join(ROOT, fi["file"])
            n = ""
            if fi["file"].endswith(".csv") and os.path.exists(path):
                df = pd.read_csv(path)
                n = len(df)
                tables.append((r.stamp, os.path.splitext(os.path.basename(fi["file"]))[0], df))
                if {"method", "env", "hv"} <= set(df.columns):
                    g = df.groupby(["method", "env"]).agg(runs=("hv", "size"), mean_hv=("hv", "mean"), sd_hv=("hv", "std"),
                                                        mean_seconds=("seconds", "mean") if "seconds" in df else ("hv", "size"))
                    g = g.reset_index()
                    g.insert(0, "file", os.path.basename(fi["file"]))
                    g.insert(0, "command", r.command)
                    g.insert(0, "stamp", r.stamp)
                    hv_rows.append(g)
            files.append([r.stamp, r.tag, fi["source"], os.path.basename(fi["file"]), fi["bytes"], fi["sha256"], n])
    readme = [
        ["KHEJRI: results of all commands"],
        [f"Created {dt.datetime.now().isoformat(timespec='seconds')} by python -m khejri collect_results"],
        [f"Commands: {len(index)}; failed (exit status not 0): {int((index.exit != 0).sum())}"],
        ["Every result file carries the date and time (YYYYmmdd-HHMMSS) of the command that wrote it; the same stamp prefixes its folder under runs/."],
        ["INDEX lists the commands, FILES every stamped file with its SHA-256, HV_SUMMARY the mean hypervolume of every method and environment,"],
        ["CONSOLE the end of each console output; the remaining sheets hold the tabular results, one per file, named <MMDDHHMM>_<file>."],
        ["Reproduce the whole workbook: bash scripts/run_all.sh [workers] (several hours on two cores); a single command: python -m khejri khejri_run -- <command>."],
    ]
    used = {"README", "INDEX", "FILES", "HV_SUMMARY", "CONSOLE"}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheets = [("README", pd.DataFrame(readme), False), ("INDEX", index, True),
              ("FILES", pd.DataFrame(files, columns=["stamp", "command_tag", "source", "stamped_file", "bytes", "sha256",
                                                     "rows"]), True)]
    if hv_rows:
        sheets.append(("HV_SUMMARY", pd.concat(hv_rows), True))
    sheets.append(("CONSOLE", pd.DataFrame(console, columns=["stamp", "command_tag", "line"]), True))
    sheets += [(sheet_name(stamp, stem, used), df.head(MAX_ROWS), True) for stamp, stem, df in tables]
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        for name, df, header in sheets:
            clean(df).to_excel(xw, sheet_name=name, header=header, index=False)
            if header:
                xw.sheets[name].freeze_panes = "A2"
    print(f"{out}: {len(tables)} result sheets, {len(index)} commands")


if __name__ == "__main__":
    main()
