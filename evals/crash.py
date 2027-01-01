"""python evals/crash.py : kill the agent 24 times, in the middle of its work, and start it again. No AI needed: it plays the saved answers of the exam.
For every bug we pick 2 steps by chance. The step does its work, and then the whole program dies (SIGKILL) before that step is saved. That's the worst moment."""
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "evals")]
import agent as A
import answers

MEMORY = "out/crash_memory.db"


async def child(bug, kill_at):
    """One start of the agent. It dies after step number kill_at, or it runs to the end."""
    answers.use("exam_answers", only_old=True)
    count = 0

    def deadly(step):
        async def run(state):
            nonlocal count
            change = await step(state)
            count += 1
            print("STEP", step.__name__, flush=True)
            if count == kill_at:
                os.kill(os.getpid(), signal.SIGKILL)
            return change
        run.__name__ = step.__name__
        return run
    A.STEPS = [deadly(step) for step in A.STEPS]
    async with A.open_app(MEMORY) as app:
        state = await A.work(app, bug)
    print("RESULT", json.dumps([state["place"], state["code"], state["done"]]), flush=True)


def start(bug, kill_at=0):
    p = subprocess.run([sys.executable, __file__, bug, str(kill_at)], capture_output=True, text=True, cwd=HERE)
    lines = p.stdout.split("\n")
    result = [json.loads(line[7:]) for line in lines if line.startswith("RESULT")]
    return [line[5:] for line in lines if line.startswith("STEP")], result[0] if result else None, p


def main():
    exam = json.loads((HERE / "out/exam.json").read_text())
    random.seed(7)
    rows = []
    for bug, r in exam.items():
        mine = [s for s in r["agent"]["steps"] if s != "tools"]
        for kill_at in sorted(random.sample(range(1, len(mine)), 2)):
            (HERE / MEMORY).unlink(missing_ok=True)
            first, nothing, p1 = start(bug, kill_at)
            second, result, p2 = start(bug)
            assert nothing is None and p1.returncode == -signal.SIGKILL, p1.stderr[-500:]
            same = result == [r["agent"]["place"], r["agent"]["code"], r["agent"]["says_done"]]
            rows.append(dict(bug=bug, killed_in=first[-1], steps=len(mine), first=len(first), second=len(second), same=same))
            print(f"{bug:13} killed in {first[-1]:12} ({kill_at} of {len(mine)}) | second start: {len(second)} steps, starts with {second[0] if second else '-'} | same result: {same}", p2.stderr[-200:] if not result else "", flush=True)
    (HERE / "out/crash.json").write_text(json.dumps(rows, indent=1))
    twice = sum(r["first"] + r["second"] - r["steps"] for r in rows)
    print(f"\n{len(rows)} crashes, same result as without a crash: {sum(r['same'] for r in rows)}")
    print(f"steps done twice with checkpoints:    {twice}")
    print(f"steps done twice without checkpoints: {sum(r['first'] for r in rows)}")


if __name__ == "__main__":
    asyncio.run(child(sys.argv[1], int(sys.argv[2]))) if len(sys.argv) > 1 else main()
