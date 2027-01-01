"""python -m pytest -q : no AI needed. A pretend model gives fixed answers. Needs the data from get_data.py."""
import asyncio
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent as A
import repo_server as R

BUG = "humanize-24"
GOOD = R.fresh_copy(BUG) and R.read_function(BUG, "intcomma").replace("if ndigits:", "if ndigits is not None:")


class Pretend:
    """Looks like the model, but the answers are always the same. It counts how often it's asked."""
    def __init__(self, fixes):
        self.fixes, self.asked = list(fixes), []

    def with_structured_output(self, form):
        self.form = form
        return self

    def bind_tools(self, _):
        self.form = "tools"
        return self

    async def ainvoke(self, prompt, **_):
        form, self.form = getattr(self, "form", None), None
        form = form or ("test" if "Write a tiny test" in prompt else "fix")
        self.asked.append(getattr(form, "__name__", form))
        if form == "test":
            return AIMessage('Sure!\n```python\nimport humanize\n\ndef test_bug():\n    assert humanize.intcomma(12345.111, ndigits=0) == "12,345"\n```')
        if form is A.Place:
            return A.Place(reason="", function="intcomma")
        if form == "tools":
            return AIMessage("intcomma")
        return AIMessage(f"Here it is.\n```python\n{self.fixes.pop(0)}\n```")


async def run(tmp_path, monkeypatch, model):
    monkeypatch.setattr(A, "model", model)
    async with A.open_app(tmp_path / "memory.db") as app:
        return await A.work(app, BUG)


def test_repairs_the_bug(tmp_path, monkeypatch):
    state = asyncio.run(run(tmp_path, monkeypatch, Pretend([GOOD])))
    assert state["test_works"] and state["done"]
    assert "+    if ndigits is not None:" in (A.HERE / "out" / f"{BUG}.patch").read_text()


def test_bad_fix_goes_back(tmp_path, monkeypatch):
    bad = GOOD.replace("is not None", "is None")
    state = asyncio.run(run(tmp_path, monkeypatch, Pretend([bad, "this is not code", GOOD])))
    assert state["done"] and state["fix_tries"] == 3


def test_never_says_done_without_a_green_test(tmp_path, monkeypatch):
    """The AI changes nothing, four times. Then there is nothing to save, and it doesn't say done."""
    R.fresh_copy(BUG)
    same = R.read_function(BUG, "intcomma")
    state = asyncio.run(run(tmp_path, monkeypatch, Pretend([same] * 4)))
    assert state["code"].strip() == same.strip() and not state["done"] and not state["spare"] and state["fix_tries"] == 4


def test_crash_and_carry_on(tmp_path, monkeypatch):
    """The program dies in the tests. The next start may not ask the AI for the same things again."""
    model, real = Pretend([GOOD]), A.run_tests

    async def run_tests(state):
        raise KeyboardInterrupt
    monkeypatch.setattr(A, "STEPS", [run_tests if s is real else s for s in A.STEPS])
    with pytest.raises(BaseException):
        asyncio.run(run(tmp_path, monkeypatch, model))
    before = list(model.asked)
    monkeypatch.setattr(A, "STEPS", [real if s is run_tests else s for s in A.STEPS])
    assert asyncio.run(run(tmp_path, monkeypatch, model))["done"]
    assert model.asked == before == ["test", "tools", "Place", "fix"]


def test_takes_the_right_piece_of_code():
    """In the first practice run, the AI wrote a test under its fix, and we put the test into the library."""
    answer = "The fix:\n```python\ndef intcomma(x):\n    return x\n```\nAnd a test:\n```python\ndef test_it():\n    pass\n```"
    assert "return x" in A.code_with("intcomma", answer) and "pass" in A.code_with("test_", answer)
    assert A.code_with("naturalsize", answer) == ""


def test_no_proof_is_not_done(tmp_path, monkeypatch):
    """In the first practice run, the agent had no good test, and it still said "done". It was wrong."""
    class NoTest(Pretend):
        async def ainvoke(self, prompt, **_):
            answer = await super().ainvoke(prompt)
            return AIMessage("Sorry, no test.") if self.asked[-1] == "test" else answer
    state = asyncio.run(run(tmp_path, monkeypatch, NoTest([GOOD])))
    assert state["test_tries"] == A.MAX_TESTS and not state["done"] and state["problem"] == ""


def test_description_stays():
    R.fresh_copy(BUG)
    R.replace_function(BUG, "intcomma", GOOD)
    text = (R.WORK / BUG / "src/humanize/number.py").read_text()
    assert "Digits of precision for rounding" in text and "if ndigits is not None:" in text


def test_their_code_is_locked_in():
    """No internet, no writing outside, and it's stopped when it never ends. (The lock only exists on a Mac.)"""
    folder = R.fresh_copy(BUG)
    (folder / "test_x.py").write_text("import socket\ndef test_x():\n    socket.create_connection(('example.com', 80), 3)\n")
    assert R.run_tests(BUG, ["test_x.py"])["failed"]
    (folder / "test_x.py").write_text(f"def test_x():\n    open({str(A.HERE / 'data' / 'x')!r}, 'w')\n")
    assert R.run_tests(BUG, ["test_x.py"])["failed"] and not (A.HERE / "data" / "x").exists()


def test_an_old_test_shows_a_broken_fix(tmp_path, monkeypatch):
    worse = GOOD.replace("return", "return 'x' or", 1)
    state = asyncio.run(run(tmp_path, monkeypatch, Pretend([worse] * 4)))
    assert not state["done"] and state["fix_tries"] == A.MAX_FIXES


def test_a_wrong_call_is_no_proof():
    """TypeError, because the test itself calls the function in a wrong way. The issue doesn't talk about it."""
    assert A.wrong_error("E   TypeError: start expected datetime.date instance", "I expected to get it once.") == "TypeError"
    assert A.wrong_error("E   TypeError: can't subtract", "I get TypeError: can't subtract") is None
    assert A.wrong_error("E   AssertionError: assert '1' == '2'", "wrong number") is None
    assert A.wrong_error("E   OverflowError: date value out of range", "it never stops") is None       # that is the bug


def test_space_at_the_left_is_no_problem():
    """The AI writes 8 spaces in front of everything, or none. The file has to work anyway."""
    for space in ("", "    ", "        "):
        folder = R.fresh_copy("boltons-158")
        R.replace_function("boltons-158", "navigate", space + "def navigate(self, dest):\n" + space + "        return dest")
        compile((folder / "boltons/urlutils.py").read_text(), "urlutils.py", "exec")


def test_it_remembers_what_it_tried():
    """The next try has to see the changed lines of all the earlier ones, and only those lines."""
    old = 'def f(x):\n    """Hello."""\n    y = x + 1\n    return y\n'
    assert A.changed_lines(old, old.replace("x + 1", "x + 2")) == "-    y = x + 1\n+    y = x + 2"
    assert A.changed_lines(old, old) == "You changed nothing."


def test_names_in_file():
    R.fresh_copy("humanize-12")
    names = R.names_in_file("humanize-12", "intword")
    assert "powers" in names and "import math" in names and "human_powers" in names
