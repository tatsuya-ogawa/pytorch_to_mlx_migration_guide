#!/usr/bin/env python3
"""
Export PyTorch state_dict metadata to JSON for MLX migration checks.

The script loads a PyTorch checkpoint (state_dict or Lightning checkpoint),
gathers parameter names, shapes, dtypes, and element counts, then serialises
the information so MLX tooling can compare structures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import torch


def load_state_dict(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(ckpt_path, map_location="cpu")

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]

    if isinstance(checkpoint, dict):
        tensor_like = {
            k: v for k, v in checkpoint.items() if isinstance(v, torch.Tensor)
        }
        if tensor_like:
            return tensor_like

    raise ValueError(f"Unsupported checkpoint structure: {ckpt_path}")


def build_analysis(state_dict: Dict[str, torch.Tensor]) -> Tuple[Dict, int]:
    analysis: Dict[str, Dict] = {}
    total_params = 0

    for name, tensor in state_dict.items():
        shape = list(tensor.shape)
        size = int(tensor.numel())
        total_params += size

        analysis[name] = {
            "shape": shape,
            "dtype": str(tensor.dtype),
            "size": size,
            "ndim": len(shape),
        }

    summary = {
        "total_parameters": total_params,
        "total_size_mb": total_params * 4 / (1024 * 1024),
    }
    return {"pytorch_parameters": analysis, "summary": summary}, total_params


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export PyTorch state_dict metadata for MLX migration"
    )
    parser.add_argument("checkpoint", type=Path, help="Path to PyTorch checkpoint")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("pytorch_analysis.json"),
        help="Destination for JSON output (default: pytorch_analysis.json)",
    )

    args = parser.parse_args()
    state_dict = load_state_dict(args.checkpoint)
    analysis, total_params = build_analysis(state_dict)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "analysis_source": str(args.checkpoint),
                "pytorch_parameters": analysis["pytorch_parameters"],
                "summary": analysis["summary"],
            },
            f,
            indent=2,
        )

    print(f"✅ Exported metadata for {len(state_dict)} tensors")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
