# SlurmGPT

A terminal UI for interacting with your SLURM cluster locally to get summarized insights about your jobs, resource utilizations, and next steps for optimization.

### V1

Initial features:
- Local Python Textual terminal UI for prompt-driven SLURM config and SSH tunneling

Setup:
- Initialize the following environment variables
    - $SLURM_USER_NAME
    - $SLURM_JWT
    - $SLURM_API_URL
    - $SLURM_API_PORT
    - $SLURM_CLUSTER_ENDPOINT
- Saves them into local .env file

### Run

Create a virtual environment if needed, install dependencies, then run:

```bash
pip install -e .
PYTHONPATH=src python -m slurmgpt.app
```

Or use the script entrypoint directly:

```bash
pip install -e .
slurmgpt
```

On startup the app:
- loads an existing `.env` when available
- otherwise prompts for each required SLURM value one line at a time
- saves the new `.env` and then starts the SSH tunnel
- defaults the SSH endpoint to `SLURM_USER_NAME@host` when you provide only a host
- keeps the session in a simple terminal-style Textual UI with slash commands and agent prompt routing

Agent scaffold:
- copy `.agent.env.example` to `.agent.env`
- set `OPENAI_API_KEY` there to enable provider-backed agent setup
- install the OpenAI dependencies with `pip install -e .`
- free-form input is routed into the OpenAI Agents SDK, which can call tool wrappers for:
  - tunnel status
  - tunnel retry
  - `squeue`
  - `sacct`
  - `sstat`
  - `sbatch` with a local script path and remote destination directory


## Future Work:
- Convert to Golang. Easier for deployment
- Better AI models either through prompt-engineering or fine-tuning.
