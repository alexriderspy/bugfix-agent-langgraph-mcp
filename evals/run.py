"""python evals/run.py practice|exam : does the repaired library pass the tests of the REAL fix? The agent never sees those tests.
practice = 4 bugs from two other libraries, for the prompts. exam = 12 bugs from humanize."""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import agent as A
import answers
import repo_server as R
from truth import official_tests

TRUTH = json.loads((R.DATA / "truth.json").read_text())


def judge(bug, place, code):
    """Fixed = the tests of the real fix are green, and nothing else broke."""
    R.fresh_copy(bug)
    try:
        R.replace_function(bug, place, code)
    except Exception:
        return dict(fixed=False, still_red=-1, broke=0)
    official_tests(bug)
    red = set(R.run_tests(bug)["failed"])
    must = set(TRUTH[bug]["must_turn_green"])
    broke = red - must - set(TRUTH[bug]["always_broken"])
    return dict(fixed=not red & must and not broke, still_red=len(red & must), broke=len(broke))


def named_first(bug):
    """The simple way to find the place: the first function of the library that the issue talks about."""
    b = R.BUGS[bug]
    names = {name for name, _, _ in R.functions(bug) if not name.startswith("_")}
    return next((w for w in re.findall(r"\w+", b["title"] + "\n" + b["text"]) if w in names), None)


async def ask_once(bug):
    """The baseline: the same AI, one question, no tools and no tests."""
    R.fresh_copy(bug)
    place, b = named_first(bug), R.BUGS[bug]
    if not place:
        return None, ""
    answer = (await A.model.ainvoke(f"""Fix this bug in the function {place}.
{b['title']}
{b['text'][:2500]}

The function today:
```python
{R.read_function(bug, place)}
```
Other names in this file, and nothing else exists: {R.names_in_file(bug, place)}
Change as little as possible, and copy all the other lines exactly. Think in one or two sentences first. Then write the whole new function in one ```python block, and nothing else in the block, no imports.""")).content
    return place, A.code_with(place, answer)


def proves_the_bug(bug, test):
    """A good test is red on the old code, and green on the code with the real fix."""
    R.fresh_copy(bug)
    red = A.try_test(bug, test)["failed"]
    R.fresh_copy(bug, R.BUGS[bug]["fix"])
    return bool(red) and not A.try_test(bug, test)["failed"]


async def main(name):
    answers.use(f"{name}_answers")
    out = Path("out") / f"{name}.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    memory = f"out/{name}_memory.db"
    async with A.open_app(memory) as app:
        for bug in json.loads((R.DATA / f"{name}.json").read_text()):
            bug = bug["id"]
            if bug in saved:
                continue
            t = time.time()
            place, code = await ask_once(bug)
            once = dict(place=place, code=code, seconds=round(time.time() - t)) | judge(bug, place, code)
            t, steps = time.time(), []
            state = await A.work(app, bug, lambda name, change: steps.append(name))
            agent = dict(place=state["place"], code=state["code"], test=state["test"], test_works=state["test_works"], says_done=state["done"],
                         steps=steps, seconds=round(time.time() - t), test_green_on_real_fix=proves_the_bug(bug, state["test"])) | judge(bug, state["place"], state["code"])
            saved[bug] = dict(once=once, agent=agent)
            out.write_text(json.dumps(saved, indent=1))
            print(f"{bug:14} | once: {place} {'FIXED' if once['fixed'] else 'no'} | agent: {agent['place']} {'FIXED' if agent['fixed'] else 'no'}, "
                  f"says done: {agent['says_done']}, own test ok: {agent['test_works']}, {len(steps)} steps, {agent['seconds']} s", flush=True)
    n = len(saved)
    print(f"\nasked once:  {sum(r['once']['fixed'] for r in saved.values())} of {n} fixed")
    print(f"agent:       {sum(r['agent']['fixed'] for r in saved.values())} of {n} fixed")
    print(f"agent says it's done: {sum(r['agent']['says_done'] for r in saved.values())}, and that's true for {sum(r['agent']['says_done'] and r['agent']['fixed'] for r in saved.values())}")
    print(f"its own test is red on the old code: {sum(r['agent']['test_works'] for r in saved.values())} of {n}")
    print(f"and green on the real fix:           {sum(r['agent']['test_green_on_real_fix'] for r in saved.values())} of {n}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
