"""GPU detection and status reporting."""

from __future__ import annotations


def get_torch_device(requested: str | None = None) -> str:
    import torch

    if requested:
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but not available. PyTorch may be CPU-only; "
                "install GPU build: pip install torch --index-url "
                "https://download.pytorch.org/whl/cu128"
            )
        return requested

    return "cuda" if torch.cuda.is_available() else "cpu"


def print_device_info(config_device: str) -> None:
    import torch

    print("=" * 60)
    print("DEVICE CHECK")
    print("=" * 60)
    print(f"PyTorch version:     {torch.__version__}")
    print(f"CUDA available:      {torch.cuda.is_available()}")
    print(f"Configured device:   {config_device}")

    if torch.cuda.is_available():
        print(f"GPU count:             {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}:              {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"  VRAM (approx):       {props.total_memory / 1024**3:.1f} GB")
    else:
        print("WARNING: Running on CPU — install CUDA PyTorch to use RTX 5070.")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu128")
    print("=" * 60)
