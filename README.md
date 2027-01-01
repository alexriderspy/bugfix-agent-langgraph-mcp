# bugfix-agent

A LangGraph agent that reads a real GitHub issue, finds the function with the bug, tries to fix it,
runs the tests and saves a patch. If it crashes in the middle, it carries on at the step where it died.
It runs on your laptop with qwen2.5:7b through Ollama.

**It only works on a local copy. It never opens an issue, a comment or a pull request, and please don't
send its patches to people who didn't ask for them.**

```
read_issue -> write_test -> detective <-> tools (MCP) -> choose_place -> write_fix -> run_tests -> save_patch
              must be red                                                   ^------------/ still red
```

- `agent.py`: the graph, and the checkpointer (`memory.db`, one thread id for every bug)
- `repo_server.py`: MCP server with `search` and `read_function`. It also runs the tests, locked in: own
  Python environment, no internet, it can only write in its own folder, 60 seconds at most.
  The lock uses `sandbox-exec`, so it needs a Mac. On Linux, use a container
- `evals/`: the exam, and the crash test

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b             # about 4.7 GB, once
python get_data.py                 # copies 3 libraries, and gets the issues
python agent.py humanize-12        # press Ctrl+C in the middle, and start it again
python -m pytest -q                # tests, no AI needed
python evals/truth.py              # are the bugs really there, and does the real fix repair them?
python evals/run.py practice       # 4 bugs from boltons and inflection
python evals/run.py exam           # 12 bugs from humanize
python evals/crash.py              # 24 crashes, after the exam
```

## Results

12 old, closed issues. A bug counts as fixed when the tests of the real fix are green and nothing else
broke. The agent never sees those tests. The prompts were tuned on 4 bugs from two other libraries.

| | fixed |
|---|---|
| asked once, no tools and no tests | 0 of 12 |
| agent | 0 of 12 |

So qwen2.5:7b is too small for these bugs. I ran it twice, and the second time it also got the names in the file
and a list of its own tries. It stayed at 0. For humanize-12 the patch is one word away from a working fix.

| the tests that the agent writes | |
|---|---|
| red on the old code | 12 of 12 |
| and green with the real fix | 7 of 12 |
| agent says "done" | 1, and that was wrong |

| 24 crashes, right before a step is saved | |
|---|---|
| same result as without a crash | 24 of 24 |
| steps done twice, with checkpoints | 24 |
| steps done twice, without checkpoints | 128 |

12 bugs is a small test. The library is well known, so the AI may have seen some of the fixes before.
The crash test plays the saved answers of the exam again, so it tests the checkpoints and not the AI.

## Data

- [humanize](https://github.com/python-humanize/humanize), MIT license
- [inflection](https://github.com/jpvanhal/inflection), MIT license
- [boltons](https://github.com/mahmoud/boltons), BSD license
