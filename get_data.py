"""python get_data.py : downloads three small libraries (MIT and BSD) and the bugs we use. Nothing is ever sent back to GitHub."""
import json
import subprocess
import urllib.request
import venv
from pathlib import Path

DATA = Path(__file__).parent / "data"
REPOS = {"humanize": "python-humanize/humanize", "inflection": "jpvanhal/inflection", "boltons": "mahmoud/boltons"}
# issue number: the commit with the real fix. All of these issues are closed, and the real fix sits in one function.
EXAM = {12: "e705e432", 17: "75abba2b", 18: "218a86ec", 21: "6871118b", 24: "0e6ef5aa", 86: "4304f46c",
        93: "e87f2e25", 122: "7abebbad", 154: "1399e049", 205: "56b4fa81", 239: "c11c08ad", 333: "b48b37b1"}
PRACTICE = [("boltons", 158, 298), ("inflection", 61, 81), ("boltons", 297, 302), ("boltons", 393, 394)]    # issue, pull request


def github(path):
    with urllib.request.urlopen(f"https://api.github.com/repos/{path}", timeout=30) as page:
        return json.load(page)


def make(repo, number, fix):
    issue = github(f"{REPOS[repo]}/issues/{number}")
    return dict(id=f"{repo}-{number}", repo=repo, fix=fix, title=issue["title"], text=issue["body"] or "", link=issue["html_url"], closed=issue["closed_at"][:10])


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, path in REPOS.items():
        if not (DATA / name).exists():
            subprocess.run(["git", "clone", "-q", f"https://github.com/{path}", DATA / name], check=True)
    if not (DATA / "venv").exists():                       # their code runs in its own throwaway environment
        venv.create(DATA / "venv", with_pip=True)
        subprocess.run([DATA / "venv/bin/pip", "install", "-q", "pytest<9", "freezegun", "humanize", "inflection", "polib"], check=True)
    exam = [make("humanize", number, fix) for number, fix in EXAM.items()]
    practice = [make(repo, number, github(f"{REPOS[repo]}/pulls/{pull}")["merge_commit_sha"]) for repo, number, pull in PRACTICE]
    (DATA / "exam.json").write_text(json.dumps(exam, indent=1))
    (DATA / "practice.json").write_text(json.dumps(practice, indent=1))
    print(len(exam), "exam bugs,", len(practice), "practice bugs")
