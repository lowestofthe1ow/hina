import subprocess
import sys
from pathlib import Path

import questionary
from dotenv import dotenv_values

DEFAULT_CHECKPOINTS_PATH = "models/checkpoints"


def get_checkpoints(base_dir=DEFAULT_CHECKPOINTS_PATH):
    path = Path(base_dir)
    if not path.exists():
        print(f"Error: Directory '{base_dir}' does not exist.")
        sys.exit(1)
    checkpoints = [str(p) for p in path.rglob("*.ckpt") if p.is_file()]
    return sorted(checkpoints)


# Load environment variables from .env
env = dotenv_values(".env")

cedar_path = env.get("DATASET_PATH_CEDAR", "")
batch_size = env.get("TEST_BATCH_SIZE", "32")
num_workers = env.get("TEST_NUM_WORKERS", "4")

# List all available checkpoints
checkpoints = get_checkpoints()
if not checkpoints:
    print("No checkpoints found.")
    sys.exit(1)

# Prompt user to select a checkpoint
selected_checkpoint = questionary.select(
    "Choose a checkpoint to evaluate:", choices=checkpoints, use_indicator=True
).ask()

if not selected_checkpoint:
    print("Cancelled by user.")
    sys.exit(0)

cmd = [
    "uv",
    "run",
    "python",
    "-m",
    "src.scripts.hina_eval",
    "--cedar-path",
    cedar_path,
    "--ckpt-path",
    selected_checkpoint,
    "--batch-size",
    batch_size,
    "--num-workers",
    num_workers,
]

print(f"\nRunning command: {' '.join(cmd)}\n")
subprocess.run(cmd, check=True)
