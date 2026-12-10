"""Executed only inside the disposable code-scoring container."""

import json
import subprocess
import sys

# Each assertion starts with fresh globals. A normal early exit is not a pass.
CHECK = """
import json, os, sys
if "--single-process-tests" in sys.argv:
    import resource
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    # Leave room for Apptainer and the grading parent inside the 192 MiB Slurm step.
    limit = 96 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
source, test = json.load(sys.stdin)
namespace = {"__name__": "solution"}
finish = os._exit
try:
    exec(compile(source, "solution.py", "exec"), namespace)
    exec(compile(test, "test.py", "exec"), namespace)
except BaseException:
    finish(1)
finish(73)
"""


def main():
    source, tests = json.load(sys.stdin)
    passed = 0
    for test in tests:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", CHECK, *sys.argv[1:]],
                input=json.dumps([source, test]), text=True, timeout=2,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            passed += result.returncode == 73
        except subprocess.TimeoutExpired:
            pass
    print(json.dumps(passed))


if __name__ == "__main__":
    main()
