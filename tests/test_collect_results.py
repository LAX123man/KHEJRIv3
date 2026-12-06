"""The workbook of all results: written with the packages of requirements.txt, one sheet per result table."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestCollectResults(unittest.TestCase):
    def test_workbook(self):
        with tempfile.TemporaryDirectory() as d:
            stamp = "20261206-010203"
            folder = os.path.join(d, f"{stamp}_run_experiments_main")
            os.makedirs(os.path.join(folder, "results"))
            res = os.path.join(folder, "results", f"main_{stamp}.csv")
            pd.DataFrame({"method": ["KHEJRI", "KHEJRI"], "env": ["E1", "E2"], "hv": [0.9, 0.8],
                          "seconds": [1.0, 2.0], "note": ["=not a formula", "plain"]}).to_csv(res, index=False)
            rel = os.path.relpath(res, ROOT)
            json.dump(dict(files=[dict(source="results/main.csv", file=rel, bytes=10, sha256="0" * 64)]),
                      open(os.path.join(folder, f"run_{stamp}.json"), "w"))
            with open(os.path.join(folder, f"console_{stamp}.log"), "w") as fh:
                fh.write("$ python3 -m khejri run_experiments main\n\x1b[32m[13/650] 6s elapsed\x1b[0m\r\n=====\n")
            pd.DataFrame([[stamp, "run_experiments_main", "python3 -m khejri run_experiments main", "", "", 1.0, 0, 1,
                           os.path.relpath(folder, ROOT)]],
                         columns=["stamp", "tag", "command", "start", "end", "seconds", "exit", "n_files", "folder"]
                         ).to_csv(os.path.join(d, "INDEX.csv"), index=False)
            p = subprocess.run([sys.executable, "-m", "khejri", "collect_results", "--runs", d, "--out", d], cwd=ROOT,
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(p.returncode, 0, p.stderr)
            books = [f for f in os.listdir(d) if f.endswith(".xlsx")]
            self.assertEqual(len(books), 1)
            sheets = pd.read_excel(os.path.join(d, books[0]), sheet_name=None)
            for s in ("README", "INDEX", "FILES", "HV_SUMMARY", "CONSOLE"):
                self.assertIn(s, sheets)
            table = [s for s in sheets if s.endswith("_main")]
            self.assertEqual(len(table), 1)
            self.assertEqual(sheets[table[0]].note.str.strip().tolist(), ["=not a formula", "plain"])
            self.assertAlmostEqual(sheets["HV_SUMMARY"].mean_hv.sum(), 1.7)


if __name__ == "__main__":
    unittest.main()
