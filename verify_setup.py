import platform
from pathlib import Path

import pandas as pd
import torch

from device import get_device


data_dir = Path("data/malrulelib")
raw_data_file = data_dir / "raw_data.csv"
experiment_pairs_file = data_dir / "experiment_pairs.csv"


def print_device(device):
    print(f"python: {platform.python_version()}")
    print(f"torch: {torch.__version__}")
    print(f"device: {device}")

    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        print(f"cuda: {torch.version.cuda}")
        print(f"gpu: {torch.cuda.get_device_name(device)}")
        print(f"vram: {properties.total_memory / 1024**3:.1f} GB")
    elif device.type == "mps":
        print(f"mps available: {torch.backends.mps.is_available()}")


def verify_data():
    missing = [
        path
        for path in (raw_data_file, experiment_pairs_file)
        if not path.exists()
    ]

    if missing:
        names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"missing dataset files: {names}\n"
            "run: uv run python get_data.py"
        )

    raw_data = pd.read_csv(raw_data_file)
    pairs = pd.read_csv(experiment_pairs_file, nrows=5)

    print(f"raw_data rows: {len(raw_data)}")
    print(f"raw_data columns: {', '.join(raw_data.columns)}")
    print(f"experiment_pairs columns: {', '.join(pairs.columns)}")


def main():
    device = get_device()
    print_device(device)
    verify_data()
    print("setup verified")


if __name__ == "__main__":
    main()
