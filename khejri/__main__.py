"""One entry point for every command of the repository.

    python -m khejri                      list the commands
    python -m khejri <command> [options]  run a command, e.g.  python -m khejri run_experiments main --quick
    python -m khejri <command> --help     options of a command

Run from the repository root (the folder that holds `khejri` and `scripts`).
"""
import ast
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")


def script_path(name):
    """File that implements a command."""
    return os.path.join(SCRIPTS, name + os.extsep + "py")


def commands():
    """Command name -> first line of its description."""
    out = {}
    if not os.path.isdir(SCRIPTS):
        return out
    for f in sorted(os.listdir(SCRIPTS)):
        name, ext = os.path.splitext(f)
        if ext == os.extsep + "py" and not f.startswith("_"):
            doc = ast.get_docstring(ast.parse(open(script_path(name), encoding="utf8").read())) or ""
            out[name] = doc.strip().splitlines()[0] if doc.strip() else ""
    return out


def _name_the_command(prog):
    """runpy replaces sys.argv[0] with the path of the file it runs; make every argument parser of the command
    show `python -m khejri <command>` in its usage line instead."""
    import argparse
    init = argparse.ArgumentParser.__init__

    def patched(self, *args, **kwargs):
        if not args and "prog" not in kwargs:
            kwargs["prog"] = prog
        init(self, *args, **kwargs)
    if not getattr(argparse.ArgumentParser.__init__, "_khejri", False):
        patched._khejri = True
        argparse.ArgumentParser.__init__ = patched


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = commands()
    if not argv or argv[0] in ("-h", "--help", "list"):
        print("usage: python -m khejri <command> [options]     (python -m khejri <command> --help for its options)\n")
        print("commands:")
        for name, line in cmds.items():
            print(f"  {name:24s}{line}")
        return 0
    name = argv[0].replace("-", "_")
    if name not in cmds:
        print(f"unknown command '{argv[0]}'; run  python -m khejri  for the list", file=sys.stderr)
        return 2
    sys.argv = [f"python -m khejri {name}"] + argv[1:]
    _name_the_command(f"python -m khejri {name}")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    runpy.run_path(script_path(name), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
