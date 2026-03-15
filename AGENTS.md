# Repository Notes

## Purpose
- `SlurmGPT` is a Python terminal UI for interacting with a SLURM cluster.
- The main application entry point is [`src/slurmgpt/app.py`](/home/shredder/repos/SlurmGPT/src/slurmgpt/app.py).
- The OpenAI Agents SDK integration lives in [`src/slurmgpt/agent.py`](/home/shredder/repos/SlurmGPT/src/slurmgpt/agent.py).

## Environment Setup
- Python requirement: `>=3.10`
- Dependencies are declared in [`pyproject.toml`](/home/shredder/repos/SlurmGPT/pyproject.toml).
- The package that provides `from agents import ...` is `openai-agents`, so if `agents` is missing, the environment has not been installed for this repo yet.

Recommended setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

If a virtualenv already exists, activate it before running any checks:

```bash
source .venv/bin/activate
```

## Run Commands
- Start the app module:

```bash
PYTHONPATH=src python -m slurmgpt.app
```

- Or use the installed console script:

```bash
slurmgpt
```

## Fast Verification
- Syntax check the main package files:

```bash
python -m py_compile src/slurmgpt/app.py src/slurmgpt/agent.py src/slurmgpt/config.py src/slurmgpt/router.py src/slurmgpt/tunnel.py
```

- If only one or two files changed, `python -m py_compile <files...>` is the quickest validation path.

## Config Files
- Runtime SLURM configuration is stored in `.env`.
- Agent provider configuration is stored in `.agent.env`.
- To enable the agent path, `.agent.env` needs at least:

```bash
OPENAI_API_KEY=...
```

- Optional:

```bash
OPENAI_MODEL=gpt-4.1-mini
OPENAI_BASE_URL=...
```

## Practical Notes For Future Edits
- When checking code that imports `agents`, first make sure the repo environment is activated and `pip install -e .` has been run.
- For quick codebase search, prefer `rg`.
- There is currently no dedicated test suite in this repository, so `py_compile` is the baseline verification command unless a broader manual run is needed.
