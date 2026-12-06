"""The repository holds only its own files, and the README describes them as they are.

* the repository's own content is .gitignore, README.md, requirements.txt, data/, khejri/, scripts/ and tests/;
  result folders (results/, results_confirm/, runs/, any --out folder) are created when the commands run
  and are not checked;
* every file or folder of the repository that the README names exists;
* every command the README runs exists, every option it gives is an option of that command, and every
  command answers --help;
* every module of the package is described in the README;
* outside the README, no file of the repository refers to Python files (commands are named instead);
* the source folders hold only code and data, and no code writes or names a typeset or markup document.
"""
import os
import pkgutil
import re
import shlex
import subprocess
import sys
import unittest

import khejri
from khejri.__main__ import commands

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
README = open(os.path.join(ROOT, "README.md"), encoding="utf8").read()
OWN = {".gitignore", "README.md", "requirements.txt", "data", "khejri", "scripts", "tests"}
KINDS = {"data": (".csv",), "khejri": (os.extsep + "py",), "scripts": (os.extsep + "py", ".sh"), "tests": (os.extsep + "py",)}
_HELP = {}
SUBCOMMANDS = ("compare",)            # commands whose first argument selects a subcommand with its own options
EXPERIMENTS = ("run_experiments", "run_confirmatory")   # commands whose first argument names an experiment


def helptext(command, sub=None):
    key = (command, sub)
    if key not in _HELP:
        cmd = [sys.executable, "-m", "khejri", command] + ([sub] if sub else []) + ["--help"]
        _HELP[key] = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300).stdout
    return _HELP[key]


def readme_commands(text):
    """`python -m khejri <command> ...` invocations of the README (code blocks and table cells)."""
    for line in text.splitlines():
        for m in re.finditer(r"python3? -m khejri (\w+)([^`|\n]*)", line):
            yield m.group(1), m.group(2)


def own_files(folders=KINDS):
    """Every file of the repository's own folders (caches excluded)."""
    for folder in folders:
        for dirpath, dirs, files in os.walk(os.path.join(ROOT, folder)):
            dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
            for f in files:
                yield os.path.join(dirpath, f)


class TestRepositoryContent(unittest.TestCase):
    def test_own_files_present(self):
        missing = sorted(f for f in OWN if not os.path.exists(os.path.join(ROOT, f)))
        self.assertEqual(missing, [])

    def test_no_documents_beside_the_code(self):
        """No documentation folder, and no file at the top level other than README.md, requirements.txt and .gitignore."""
        extra = [f for f in os.listdir(ROOT) if f == "do" + "cs" or
                 (os.path.isfile(os.path.join(ROOT, f)) and f not in OWN and not f.startswith("."))]
        self.assertEqual(extra, [], "files beside the code (results go to their own folders)")

    def test_source_folders_hold_only_code_and_data(self):
        odd = [os.path.relpath(p, ROOT) for p in own_files()
               if not p.endswith(KINDS[os.path.relpath(p, ROOT).split(os.sep)[0]]) and not p.endswith((".pyc", ".pyo"))]
        self.assertEqual(odd, [], "files that are not code or data in the source folders")

    def test_every_command_answers_help(self):
        bad = [c for c in commands() if "usage:" not in helptext(c)]
        self.assertEqual(bad, [], "commands whose --help fails")


class TestReadme(unittest.TestCase):
    def test_named_paths_exist(self):
        """Paths in the repository's own folders; results/, results_confirm/ and runs/ are created by the commands."""
        missing = []
        for m in re.finditer(r"(?<![\w/])((?:khejri|scripts|tests|data)/[\w./*-]*)", README):
            path = m.group(1).rstrip(".,;:)")
            if "<" in path or "*" in path or path.endswith("/"):
                path = path.split("<")[0].split("*")[0]
                path = os.path.dirname(path) if not path.endswith("/") else path
            if path and not os.path.exists(os.path.join(ROOT, path)):
                missing.append(path)
        self.assertEqual(sorted(set(missing)), [], "README names files that do not exist")

    def test_commands_and_options_exist(self):
        known = commands()
        bad = []
        for command, args in readme_commands(README):
            if command not in known:
                if command not in ("command", "<command>"):
                    bad.append(f"unknown command {command}")
                continue
            try:
                toks = shlex.split(args.split("#")[0])
            except ValueError:
                toks = args.split()
            sub = toks[0] if toks and not toks[0].startswith("-") and command in SUBCOMMANDS + EXPERIMENTS else None
            text = helptext(command, sub) if sub and command in SUBCOMMANDS else helptext(command)
            if sub and command in EXPERIMENTS and sub not in text:
                bad.append(f"{command}: experiment '{sub}' not in --help")
            for t in toks:
                if t.startswith("--"):
                    opt = t.split("=")[0]
                    if not re.search(re.escape(opt) + r"\b", text):
                        bad.append(f"{command} {sub or ''}: {opt}")
        self.assertEqual(bad, [], "README gives commands or options that do not exist")

    def test_every_module_described(self):
        mods = [m.name for m in pkgutil.iter_modules(khejri.__path__) if not m.name.startswith("_")]
        absent = [m for m in mods if f"`{m}`" not in README and f"{m}." not in README]
        self.assertEqual(absent, [], "modules missing from the README")


class TestNoFileReferences(unittest.TestCase):
    """Only the README refers to Python files; no code writes or names a typeset or markup document."""

    PY = re.compile(r"\b[\w/]+\.py\b")
    # spelled in pieces so that this file does not match its own patterns
    WRITES = [re.compile(p) for p in ("\\\\" + "begin\\{", r"\.te" + r"x\b", "la" + "tex", "mark" + "down",
                                      r"(?<!readme)\.m" + r"d\b", "do" + "cs/", "man" + "ual", "tik" + "z")]

    def code_lines(self):
        for path in own_files(("khejri", "scripts", "tests")):
            if path.endswith((os.extsep + "py", ".sh")):
                for n, line in enumerate(open(path, encoding="utf8"), 1):
                    yield os.path.relpath(path, ROOT), n, line

    def test_code_names_commands_not_files(self):
        skip = os.path.join("khejri", "qaisim_adapter" + os.extsep + "py")   # loads files of the QAISim checkout by path
        found = [f"{rel}:{n}: {line.strip()[:80]}" for rel, n, line in self.code_lines()
                 if rel != skip and self.PY.search(line)]
        for n, line in enumerate(open(os.path.join(ROOT, "requirements.txt"), encoding="utf8"), 1):
            if self.PY.search(line):
                found.append(f"requirements.txt:{n}")
        self.assertEqual(found, [], "references to Python files outside the README")

    def test_no_typeset_sources(self):
        kinds = tuple("." + k for k in ("te" + "x", "sty", "cls", "bst", "bib"))
        found = [os.path.relpath(p, ROOT) for p in own_files(KINDS) if p.endswith(kinds)]
        self.assertEqual(found, [], "typeset document sources in the repository")

    def test_no_code_writes_documents(self):
        """Every code file except this checker, which has to name what it looks for."""
        me = os.path.relpath(os.path.abspath(__file__), ROOT)
        found = [f"{rel}:{n}: {line.strip()[:80]}" for rel, n, line in self.code_lines()
                 if rel != me and any(p.search(line.lower()) for p in self.WRITES)]
        self.assertEqual(found, [], "code that writes or names typeset or markup documents")

    def test_readme_mentions_no_generator(self):
        low = README.lower()
        hits = [w for w in ("la" + "tex", "do" + "cs/", "man" + "ual", ".te" + "x") if w in low]
        self.assertEqual(hits, [], "the README names a document generator")


if __name__ == "__main__":
    unittest.main()
