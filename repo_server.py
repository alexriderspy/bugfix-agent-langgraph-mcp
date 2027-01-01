"""MCP server: the workshop. It holds a copy of somebody else's project, from the day before the bug was fixed.
The AI may search and read. Only our own code calls the functions without @server.tool()."""
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

server = FastMCP("repo", log_level="ERROR")
HERE = Path(__file__).resolve().parent
DATA, WORK = HERE / "data", HERE / "work"
BUGS = {b["id"]: b for f in ("exam", "practice") if (DATA / f"{f}.json").exists() for b in json.loads((DATA / f"{f}.json").read_text())}


LANGUAGES = "import polib, sys, pathlib; [polib.pofile(str(p)).save_as_mofile(str(p.with_suffix('.mo'))) for p in pathlib.Path(sys.argv[1]).rglob('*.po')]"


def fresh_copy(bug, commit=None):
    """Always start from a clean copy. So it doesn't matter if a crash left half a file behind."""
    b, folder = BUGS[bug], WORK / bug
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    files = subprocess.run(["git", "-C", DATA / b["repo"], "archive", commit or b["fix"] + "^1"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", folder], input=files, check=True)
    if (folder / "src/humanize").exists():
        (folder / "src/humanize/_version.py").write_text('__version__ = version = "0"\n')
        subprocess.run([DATA / "venv/bin/python", "-c", LANGUAGES, folder / "src/humanize/locale"], check=True)
    return folder


def functions(bug):
    """Every function in the project, without the tests: name, file, piece of the syntax tree."""
    for path in sorted((WORK / bug).rglob("*.py")):
        where = str(path.relative_to(WORK / bug))
        if "test" in where or where.startswith(("docs", "scripts", "misc")):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef):
                yield node.name, path, node


def names_in_file(bug, name):
    """Everything that a function can use: the imports, and what stands at the top level of its file."""
    path = next(p for found, p, _ in functions(bug) if found == name)
    names = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "module", "") != "__future__":
            names.append(ast.unparse(node))
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names += [t.id for t in getattr(node, "targets", [getattr(node, "target", None)]) if isinstance(t, ast.Name)]
    return ", ".join(names)


@server.tool()
def search(bug: str, word: str) -> str:
    """Search all files of the project for a word. Gives back the function names and lines with that word."""
    hits = []
    for name, path, node in functions(bug):
        lines = path.read_text().split("\n")[node.lineno - 1:node.end_lineno]
        found = [line.strip() for line in lines if word.lower() in line.lower()]
        if found:
            hits.append(f"{name} in {path.name}: {found[0][:90]}")
    return "\n".join(hits[:15]) or "nothing found"


@server.tool()
def read_function(bug: str, name: str) -> str:
    """Read the code of one function."""
    for found, path, node in functions(bug):
        if found == name:
            return short(path, node)
    return f"there is no function called {name}"


def short(path, node):
    """The code of a function without its long description, so the AI has less to read."""
    lines = path.read_text().split("\n")
    first = node.body[0]
    if ast.get_docstring(node) and len(node.body) > 1:
        lines[first.lineno - 1:first.end_lineno] = [None] * (first.end_lineno - first.lineno + 1)
    return "\n".join(line for line in lines[node.lineno - 1:node.end_lineno] if line is not None)


def replace_function(bug, name, code):
    """Put the new code where the old function was. The description stays."""
    path, node = next((p, n) for found, p, n in functions(bug) if found == name)
    lines, first = path.read_text().split("\n"), node.body[0]
    code = code_at_left(code)
    start = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    new = [" " * node.col_offset + line if line else line for line in code.split("\n")]
    if ast.get_docstring(node) and not ast.get_docstring(start):
        shift = start.body[0].col_offset + node.col_offset - first.col_offset       # the AI may use more or less space at the left
        text = [" " * max(shift, 0) + line[max(-shift, 0):] for line in lines[first.lineno - 1:first.end_lineno]]
        new[start.body[0].lineno - 1:start.body[0].lineno - 1] = text
    lines[node.lineno - 1:node.end_lineno] = new
    path.write_text("\n".join(lines))


def code_at_left(code):
    lines = code.strip("\n").split("\n")
    n = len(lines[0]) - len(lines[0].lstrip())
    return "\n".join(line[n:] if not line[:n].strip() else line for line in lines)


def run_tests(bug, files=()):
    """Run their code in its own environment: no internet, it can only write in its own folder, and we stop it after 60 seconds."""
    folder = WORK / bug
    command = [str(DATA / "venv/bin/python"), "-m", "pytest", "-q", "-rfE", "--tb=short", "--disable-warnings", "-p", "no:cacheprovider", "-o", "addopts=", "-o", "filterwarnings=default", *files]
    if sys.platform == "darwin":
        rule = f'(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "{folder}") (subpath "/dev"))'
        command = ["sandbox-exec", "-p", rule, *command]
    path = {"PYTHONPATH": f"{folder / 'src'}:{folder}", "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(folder)}
    try:
        done = subprocess.run(command, cwd=folder, env=path, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return {"failed": ["TIMEOUT"], "text": "It never finished. We stopped it after 60 seconds."}
    out = done.stdout + done.stderr
    failed = re.findall(r"^(?:FAILED|ERROR) (.+?)(?: - .*)?$", out, re.M)
    if not failed and "passed" not in out:
        failed = ["NOTHING RAN"]
    errors = [line for line in out.split("\n") if re.match(r"E  |FAILED|ERROR|>", line)]
    return {"failed": sorted(set(failed)), "text": "\n".join(errors)[-1500:] or out[-1500:]}


if __name__ == "__main__":
    server.run()
