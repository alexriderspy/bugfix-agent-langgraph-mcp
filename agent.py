"""An agent that repairs a bug in somebody else's code, and survives a crash.
python agent.py humanize-12         start, or carry on where it stopped
python agent.py humanize-12 new     forget everything and start again
It works on a copy on your laptop. It never writes anything on GitHub."""
import ast
import asyncio
import difflib
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

import repo_server as repo

HERE = Path(__file__).parent
SERVER = {"repo": {"transport": "stdio", "command": sys.executable, "args": [str(HERE / "repo_server.py")]}}
model = ChatOllama(model="qwen2.5:7b", temperature=0, num_ctx=8192, num_predict=1800)
MAX_TESTS, MAX_LOOKS, MAX_FIXES = 3, 6, 4
tools = {}


class Place(BaseModel):
    reason: str = Field(description="one sentence: why is the bug in there?")
    function: str = Field(description="only the name of the function")


class State(TypedDict):
    bug: str
    issue: str                                 # what the person wrote on GitHub
    broken_before: list[str]                   # tests that never worked on this laptop
    test: str                                  # our own test for the bug
    test_works: bool                           # it's red on the old code, so it really shows the bug
    test_tries: int
    messages: Annotated[list, add_messages]    # the search for the right place
    place: str
    code: str                                  # the new version of the function
    spare: str                                 # the first version that broke nothing, in case none is perfect
    problem: str                               # what the tests said
    tried: list[str]                           # every repair that didn't work, and why
    fix_tries: int
    done: bool


def code_with(function, answer):
    """The AI likes to talk, and sometimes it writes more than one piece of code. Take the piece with this function in it."""
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", answer, re.S)
    return next((b for b in reversed(blocks) if f"def {function}" in b), "")


def brave(tries):
    """A bit more luck in every new try, or the AI writes the same thing again."""
    return {"temperature": 0.3 * tries, "seed": 1, "num_ctx": 8192, "num_predict": 1800}


# ---- the steps

async def read_issue(state: State):
    """No AI in here. Get the issue, a clean copy of the code, and run the old tests once."""
    b = repo.BUGS[state["bug"]]
    repo.fresh_copy(b["id"])
    return {"issue": f"{b['title']}\n{b['text'][:2500]}", "broken_before": repo.run_tests(b["id"])["failed"], "test_tries": 0, "fix_tries": 0, "problem": "", "code": "", "spare": "", "tried": [], "done": False, "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]}


async def write_test(state: State):
    """First show the bug. If our test is already green on the old code, it's a bad test."""
    prompt = f"""Somebody reported a bug in the Python library {state["bug"].split("-")[0]}:
{state["issue"]}

These functions from the issue are in the library: {where(state["bug"], state["issue"])}
{first_named(state["bug"], state["issue"])}

Write a tiny test for this bug, in one ```python block: the imports, and then def test_bug(): with a call and one assert.
The assert says what the person WANTS to get. So the test fails today, and it passes when the bug is repaired.
Use one example from the issue, with the same kind of values that the function needs. Don't guess: if the person doesn't say what should come out, only call the function, without an assert."""
    if state["problem"]:
        prompt += f"\n\nYour last test was no good:\n{state['test']}\n{state['problem']}"
    test = code_with("test_", (await model.ainvoke(prompt, options=brave(state["test_tries"]))).content) or "def test_bug(): there was no test in the answer"
    result = try_test(state["bug"], test)
    works, problem = bool(result["failed"]), ""
    if not works:
        problem = "It passed on the broken code, so it doesn't show the bug. Your assert has the answer that you get today. Ask for the answer that the person wants."
    elif re.search(r"NameError|SyntaxError|IndentationError|ImportError|ModuleNotFoundError|fixture", result["text"]):
        works, problem = False, "The test itself is broken:\n" + result["text"][-500:]
    elif wrong_error(result["text"], state["issue"]):
        works, problem = False, f"Your call itself is wrong. It stops with {wrong_error(result['text'], state['issue'])}, and the issue doesn't talk about that error."
    return {"test": test, "test_works": works, "problem": problem, "test_tries": state["test_tries"] + 1}


async def detective(state: State):
    """Which function is it? The AI may search and read, as long as it wants, but not more than 6 times."""
    messages = state.get("messages") or [HumanMessage(f"""Bug id: {state["bug"]}
{state["issue"]}

These functions from the issue are in the library: {where(state["bug"], state["issue"])}
Find the function that has to be changed. Search for a word from the issue, then read the function. It can also be a helper that is called inside.
Stop as soon as you are sure.""")]
    answer = await model.bind_tools([tools["search"], tools["read_function"]]).ainvoke(messages)
    return {"messages": [answer] if state.get("messages") else messages + [answer]}


def notes(form):
    """The AI can't see the descriptions in our form, so we add them to the prompt."""
    return "\n\nFill in the form:\n" + "\n".join(f"- {name}: {box.description}" for name, box in form.model_fields.items() if box.description)


async def choose_place(state: State):
    names = sorted({name for name, _, _ in repo.functions(state["bug"])})
    ask = state["messages"] + [HumanMessage("Which function has to be changed? Give its name." + notes(Place))]
    place = await model.with_structured_output(Place).ainvoke(ask)
    name = place.function.split("(")[0].split(".")[-1].strip()
    if name not in names:                       # an invented name, so take the last one it has read
        read = [c["args"].get("name") for m in state["messages"] if isinstance(m, AIMessage) for c in m.tool_calls if c["name"] == "read_function"]
        name = next((n for n in reversed(read) if n in names), names[0])
    return {"place": name, "problem": ""}


async def write_fix(state: State):
    repo.fresh_copy(state["bug"])
    old = repo.read_function(state["bug"], state["place"])
    must_pass = f"This test must pass:\n{state['test']}\n" if state["test_works"] else ""
    prompt = f"""Fix this bug in the function {state["place"]}.
{state["issue"]}

The function today:
```python
{old}
```
Other names in this file, and nothing else exists: {repo.names_in_file(state["bug"], state["place"])}
{must_pass}Change as little as possible, and copy all the other lines exactly. Think in one or two sentences first. Then write the whole new function in one ```python block, and nothing else in the block, no imports."""
    tried = state["tried"]
    if state["problem"]:
        tried = tried + [f"{changed_lines(old, state['code'])}\nResult: {state['problem'][:500]}"]
        prompt += "\n\nYou already tried this, and nothing of it worked. Change something else.\n\n" + "\n\n".join(f"Try {i}:\n{text}" for i, text in enumerate(tried, 1))
    answer = (await model.ainvoke(prompt, options=brave(state["fix_tries"]))).content
    return {"code": code_with(state["place"], answer), "fix_tries": state["fix_tries"] + 1, "tried": tried}


async def run_tests(state: State):
    """No AI in here. A clean copy, the new function, our test, and all the old tests."""
    bug = state["bug"]
    repo.fresh_copy(bug)
    if not state["code"]:
        return {"problem": f"There was no function called {state['place']} in your answer.", "done": False}
    try:
        repo.replace_function(bug, state["place"], state["code"])
    except (SyntaxError, IndexError, AttributeError, StopIteration) as error:
        return {"problem": f"That isn't a complete Python function: {error}", "done": False}
    old = repo.run_tests(bug)
    new_red = [name for name in old["failed"] if name not in state["broken_before"]]
    if new_red:
        why = repo.run_tests(bug, new_red[:3])["text"] if "::" in new_red[0] else old["text"]      # only the errors of these tests
        return {"problem": f"These old tests worked before, and now they fail: {new_red[:3]}\n{why[-700:]}", "done": False}
    if state["test_works"]:
        mine = try_test(bug, state["test"])
        if mine["failed"]:
            changed = changed_lines(repo_code(bug, state["place"]), state["code"]) != "You changed nothing."
            return {"problem": "The bug is still there:\n" + mine["text"][-600:], "done": False, "spare": state["spare"] or (state["code"] if changed else "")}
    return {"problem": "", "done": state["test_works"]}      # without a good test, we have no proof


async def save_patch(state: State):
    """The result is one small text file with the changed lines. A person decides what happens with it."""
    code = state["spare"] if state["problem"] else state["code"]
    folder = repo.fresh_copy(state["bug"])
    file = next(path for name, path, _ in repo.functions(state["bug"]) if name == state["place"])
    old = file.read_text()
    repo.replace_function(state["bug"], state["place"], code)
    name = file.relative_to(folder)
    lines = difflib.unified_diff(old.split("\n"), file.read_text().split("\n"), f"a/{name}", f"b/{name}", lineterm="")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"{state['bug']}.patch").write_text("\n".join(lines) + "\n")
    return {"code": code}


def repo_code(bug, place):
    """The function as it was before the AI touched it."""
    repo.fresh_copy(bug)
    return repo.read_function(bug, place)


def changed_lines(old, new):
    """Only the lines that are different, without comments and descriptions."""
    def clean(code):
        function = ast.parse(repo.code_at_left(code)).body[0]
        function.body = function.body[1:] if ast.get_docstring(function) else function.body
        return ast.unparse(function).split("\n")
    try:
        lines = difflib.unified_diff(clean(old), clean(new), lineterm="", n=0)
    except (SyntaxError, IndexError, AttributeError):
        return "That wasn't a complete Python function."
    return "\n".join(line for line in lines if not line.startswith(("---", "+++", "@@"))) or "You changed nothing."


def where(bug, issue):
    """In which file is a function that the issue talks about?"""
    words = set(re.findall(r"\w+", issue))
    found = {f"{name} in {path.relative_to(repo.WORK / bug)}" for name, path, _ in repo.functions(bug) if name in words}
    return ", ".join(sorted(found)[:8]) or "none"


def first_named(bug, issue):
    """The code of the first function that the issue talks about, so the AI sees how you call it."""
    names = {name for name, _, _ in repo.functions(bug) if not name.startswith("_")}
    name = next((w for w in re.findall(r"\w+", issue) if w in names), None)
    return f"The code of {name} today:\n{repo.read_function(bug, name)}" if name else ""


def wrong_error(text, issue):
    """A TypeError that the issue never mentions? Then our test calls the function in a wrong way."""
    errors = re.findall(r"^E\s+(\w+Error)\b", text, re.M)
    return next((e for e in errors if e in ("TypeError", "AttributeError") and e not in issue), None)


def try_test(bug, test):
    file = repo.WORK / bug / "test_our_bug.py"
    file.write_text(test)
    result = repo.run_tests(bug, ["test_our_bug.py"])
    file.unlink()
    return result


# ---- the arrows

def after_test(state: State) -> Literal["write_test", "detective"]:
    return "write_test" if not state["test_works"] and state["test_tries"] < MAX_TESTS else "detective"


def after_detective(state: State) -> Literal["tools", "choose_place"]:
    looks = sum(m.type == "tool" for m in state["messages"])
    return "tools" if state["messages"][-1].tool_calls and looks < MAX_LOOKS else "choose_place"


def after_run(state: State) -> Literal["save_patch", "write_fix", "__end__"]:
    if not state["problem"]:
        return "save_patch"
    if state["fix_tries"] < MAX_FIXES:
        return "write_fix"
    return "save_patch" if state["spare"] else END          # better than nothing, but it can't say done


STEPS = [read_issue, write_test, detective, choose_place, write_fix, run_tests, save_patch]


def build(memory=None):
    graph = StateGraph(State)
    for step in STEPS:
        graph.add_node(step.__name__, step)
    graph.add_node("tools", ToolNode([tools["search"], tools["read_function"]]))
    graph.add_edge(START, "read_issue")
    graph.add_edge("read_issue", "write_test")
    graph.add_conditional_edges("write_test", after_test)
    graph.add_conditional_edges("detective", after_detective)
    graph.add_edge("tools", "detective")
    graph.add_edge("choose_place", "write_fix")
    graph.add_edge("write_fix", "run_tests")
    graph.add_conditional_edges("run_tests", after_run)
    graph.add_edge("save_patch", END)
    return graph.compile(checkpointer=memory)


@asynccontextmanager
async def open_app(file="memory.db"):
    """Start the MCP server, open the file with the checkpoints, and build the graph."""
    client = MultiServerMCPClient(SERVER)
    async with client.session("repo") as session, AsyncSqliteSaver.from_conn_string(str(HERE / file)) as memory:
        tools.update({t.name: t for t in await load_mcp_tools(session)})
        yield build(memory)


async def work(app, bug, show=lambda name, change: None):
    """Start a new bug, or carry on with an old one."""
    config = {"configurable": {"thread_id": bug}, "recursion_limit": 60}
    saved = await app.aget_state(config)
    if saved.next:
        print(f"I know this bug. I carry on with: {saved.next[0]}", flush=True)
    start = None if saved.next else {"bug": bug}
    async for step in app.astream(start, config, stream_mode="updates", durability="sync"):
        for name, change in step.items():
            show(name, change or {})
    return (await app.aget_state(config)).values


def show(name, change):
    seconds = f"{time.time() - T0:4.0f} s"
    text = {"read_issue": lambda: change["issue"].split("\n")[0],
            "write_test": lambda: ("it's red on the old code. Good!" if change["test_works"] else "no good: " + change["problem"].split("\n")[0]) + "\n" + change["test"],
            "detective": lambda: ", ".join(f"{c['name']}({c['args'].get('word') or c['args'].get('name')})" for c in change["messages"][-1].tool_calls) or "I'm sure",
            "tools": lambda: " | ".join(part["text"].split("\n")[0] for m in change["messages"] for part in m.content if isinstance(part, dict)),
            "choose_place": lambda: change["place"],
            "write_fix": lambda: f"try {change['fix_tries']}",
            "run_tests": lambda: change["problem"].split("\n")[0] or ("all green" if change["done"] else "the old tests are green, but nothing proves the fix"),
            "save_patch": lambda: "saved in out/"}[name]()
    print(f"{seconds}  [{name}] {text}", flush=True)


async def main(bug, new):
    async with open_app() as app:
        if new:
            await app.checkpointer.setup()                   # makes the file, if this is the very first start
            await app.checkpointer.adelete_thread(bug)
        state = await work(app, bug, show)
        print("\nDone." if state["done"] else "\nI couldn't repair it. Nothing was saved." if state["problem"] and not state["spare"] else "\nI saved a patch, but I have no test that proves it.")


T0 = time.time()
if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], "new" in sys.argv))
