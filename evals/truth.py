"""python evals/truth.py : no AI. For every bug: which of the project's own tests go from red to green with the real fix?"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import repo_server as R


def official_tests(bug):
    """Put the tests of the real fix into the copy. The agent never sees them."""
    b = R.BUGS[bug]
    names = subprocess.run(["git", "-C", R.DATA / b["repo"], "diff", "--name-only", "--diff-filter=AM", b["fix"] + "^1", b["fix"]], capture_output=True, text=True).stdout.split()
    tests = [n for n in names if "test" in n and n.endswith(".py")]
    for n in tests:
        text = subprocess.run(["git", "-C", R.DATA / b["repo"], "show", f"{b['fix']}:{n}"], capture_output=True, text=True, check=True).stdout
        (R.WORK / bug / n).write_text(text)
    return tests


if __name__ == "__main__":
    truth = {}
    for bug, b in R.BUGS.items():
        R.fresh_copy(bug, b["fix"])
        good = set(R.run_tests(bug)["failed"])
        R.fresh_copy(bug)
        old = set(R.run_tests(bug)["failed"])
        official_tests(bug)
        bad = set(R.run_tests(bug)["failed"])
        truth[bug] = dict(must_turn_green=sorted(bad - good), always_broken=sorted(good), broken_before=sorted(old))
        print(bug, "| red without the fix:", len(bad - good), "| broken anyway:", len(good), len(old), sorted(bad - good)[:2], flush=True)
    (R.DATA / "truth.json").write_text(json.dumps(truth, indent=1))
