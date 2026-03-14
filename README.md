# SlurmGPT

A terminal UI for interacting with your SLURM cluster locally to get summarized insights about your jobs, resource utilizations, and next steps for optimization.

### V1

Initial features:
- Local Python TUI that ssh tunnels into provided cluster using environment variables

Setup:
- Initialize the following environment variables
    - $SLURM_USER_NAME
    - $SLURM_JWT
    - $SLURM_API_URL
    - $SLURM_API_PORT
    - $SLURM_CLUSTER_ENDPOINT
- Saves them into local .env file