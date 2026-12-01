import torch


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA acceleration")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon) acceleration")
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU acceleration available)")

    return device
