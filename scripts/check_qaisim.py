"""Check that the E1 evaluator reproduces the waiting time of the QAISim environment.

    python -m khejri check_qaisim [--repo-root DIR] [--dataset FILE] [--backend pure|noisy]

The directory that contains `qaisim/` is found from the working directory upwards when
--repo-root is not given.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, ".."), HERE):
    if os.path.isdir(os.path.join(p, "khejri")) and os.path.isdir(os.path.join(p, "scripts")):
        sys.path.insert(0, p)
        break
else:
    raise SystemExit("khejri.beam not found next to this script: copy the whole package folder")

from khejri.qaisim_adapter import main

if __name__ == "__main__":
    sys.exit(main())
