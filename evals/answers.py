"""Keeps every answer of the AI in a file. So the crash test can play them again, without the AI."""
import json
import pickle
import re
import sqlite3
from pathlib import Path

from langchain_core.caches import BaseCache
from langchain_core.globals import set_llm_cache


ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def key(prompt, settings):
    """Only what was really said. LangGraph also adds random ids and clock times, and they're different in every run."""
    said = [(m["id"][-1], m["kwargs"]["content"], [(c["name"], c["args"]) for c in m["kwargs"].get("tool_calls", [])]) for m in json.loads(prompt)]
    return ID.sub("id", json.dumps(said) + settings)


class Answers(BaseCache):
    def __init__(self, file, only_old=False):
        self.db = sqlite3.connect(file, check_same_thread=False)
        self.db.execute("create table if not exists answers (question text primary key, answer blob)")
        self.only_old, self.new = only_old, 0

    def lookup(self, prompt, llm_string):
        row = self.db.execute("select answer from answers where question = ?", (key(prompt, llm_string),)).fetchone()
        if row:
            return pickle.loads(row[0])
        if self.only_old:
            raise RuntimeError("This question is new, so the crash test isn't the same run anymore.")

    def update(self, prompt, llm_string, return_val):
        self.new += 1
        self.db.execute("insert or replace into answers values (?, ?)", (key(prompt, llm_string), pickle.dumps(return_val)))
        self.db.commit()

    def clear(self, **_):
        self.db.execute("delete from answers")


def use(name="answers", only_old=False):
    cache = Answers(Path(__file__).resolve().parent.parent / "out" / f"{name}.db", only_old)
    set_llm_cache(cache)
    return cache
