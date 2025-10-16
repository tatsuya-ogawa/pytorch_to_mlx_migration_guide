#!/usr/bin/env python3
"""
Convert a PyTorch checkpoint to MLX format for Swift integrations.

This script loads a PyTorch checkpoint (state_dict or Lightning checkpoint),
optionally inspects the structure, and writes out an MLX-friendly directory
containing `weights.npz`, `config.json`, and a helper loader script.
"""

import os
import sys
import argparse
import torch
import mlx.core as mx
import numpy as np
from pathlib import Path
import json

def load_pytorch_checkpoint(ckpt_path):
    """Load PyTorch checkpoint and extract state dict"""
    print(f"Loading PyTorch checkpoint from {ckpt_path}")

    # Load checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location='cpu')

    # Extract state dict - handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        # Assume the checkpoint is already a state dict
        state_dict = checkpoint

    print(f"Found {len(state_dict)} parameters in checkpoint")

    # Print some key information
    print("\nModel structure overview:")
    for key in sorted(state_dict.keys())[:10]:  # First 10 keys
        shape = list(state_dict[key].shape)
        print(f"  {key}: {shape}")
    if len(state_dict) > 10:
        print(f"  ... and {len(state_dict) - 10} more parameters")

    return state_dict, checkpoint

def convert_tensor_to_mlx(tensor):
    """Convert PyTorch tensor to MLX array"""
    if isinstance(tensor, torch.Tensor):
        # Convert to numpy first, then to MLX
        numpy_array = tensor.detach().cpu().numpy()
        return mx.array(numpy_array)
    else:
        # Already a numpy array or other format
        return mx.array(tensor)

def convert_state_dict_to_mlx(pytorch_state_dict):
    """Convert entire PyTorch state dict to MLX format"""
    mlx_state_dict = {}

    print("\nConverting parameters to MLX format...")
    for key, value in pytorch_state_dict.items():
        try:
            mlx_array = convert_tensor_to_mlx(value)
            mlx_state_dict[key] = mlx_array
            print(f"  ✓ {key}: {list(value.shape)} -> MLX array")
        except Exception as e:
            print(f"  ✗ Failed to convert {key}: {e}")
            continue

    print(f"\nSuccessfully converted {len(mlx_state_dict)} parameters")
    return mlx_state_dict

def analyze_model_structure(state_dict):
    """Analyze the model structure and create a summary"""
    structure = {
        "total_parameters": len(state_dict),
        "parameter_groups": {},
        "model_components": []
    }

    # Group parameters by component
    for key in state_dict.keys():
        if key.startswith('model.'):
            component = key.split('.')[1] if len(key.split('.')) > 1 else 'unknown'
        else:
            component = key.split('.')[0]

        if component not in structure["parameter_groups"]:
            structure["parameter_groups"][component] = []
        structure["parameter_groups"][component].append(key)

    # Identify main components
    if any('encoder' in key for key in state_dict.keys()):
        structure["model_components"].append("encoder")
    if any('decoder' in key for key in state_dict.keys()):
        structure["model_components"].append("decoder")
    if any('renderer' in key for key in state_dict.keys()):
        structure["model_components"].append("renderer")

    return structure

def save_mlx_model(mlx_state_dict, output_dir, model_info=None):
    """Save MLX model to directory"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving MLX model to {output_path}")

    # Save the main model weights
    weights_path = output_path / "weights.npz"

    # Convert MLX arrays to numpy for saving
    numpy_dict = {}
    for key, mlx_array in mlx_state_dict.items():
        numpy_dict[key] = np.array(mlx_array)

    np.savez(weights_path, **numpy_dict)
    print(f"  ✓ Saved weights to {weights_path}")

    # Save model configuration and metadata
    config = {
        "model_type": model_info.get("model_type", "GenericModel") if model_info else "GenericModel",
        "framework": "MLX",
        "total_parameters": len(mlx_state_dict),
        "parameter_keys": list(mlx_state_dict.keys()),
    }

    if model_info:
        config.update(model_info)

    config_path = output_path / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"  ✓ Saved config to {config_path}")

    # Create a simple loading script
    loader_script = '''
import mlx.core as mx
import numpy as np
import json

def load_mlx_model(model_dir):
    """Load MLX model assets produced by convert_checkpoint_to_mlx.py"""
    import os
    weights_path = os.path.join(model_dir, "weights.npz")
    config_path = os.path.join(model_dir, "config.json")

    # Load weights
    weights_data = np.load(weights_path)
    mlx_weights = {key: mx.array(weights_data[key]) for key in weights_data.keys()}

    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)

    return mlx_weights, config

if __name__ == "__main__":
    weights, config = load_mlx_model(".")
    print(f"Loaded {len(weights)} parameters")
    print(f"Model type: {config['model_type']}")
'''

    loader_path = output_path / "load_model.py"
    with open(loader_path, 'w') as f:
        f.write(loader_script)
    print(f"  ✓ Created loader script at {loader_path}")

    return output_path

def main():
    parser = argparse.ArgumentParser(
        description="Convert a PyTorch checkpoint to MLX format"
    )
    parser.add_argument("input_ckpt", help="Path to input PyTorch checkpoint (.ckpt)")
    parser.add_argument(
        "--output_dir",
        "-o",
        default="./mlx_model",
        help="Output directory for MLX model (default: ./mlx_model)",
    )
    parser.add_argument(
        "--model_type",
        default="GenericModel",
        help="Label stored in config.json (default: GenericModel)",
    )
    parser.add_argument("--analyze_only", action="store_true",
                       help="Only analyze the model structure without conversion")

    args = parser.parse_args()

    try:
        # Load PyTorch checkpoint
        pytorch_state_dict, original_checkpoint = load_pytorch_checkpoint(args.input_ckpt)

        # Analyze model structure
        structure = analyze_model_structure(pytorch_state_dict)
        print(f"\nModel Analysis:")
        print(f"  Total parameters: {structure['total_parameters']}")
        print(f"  Components found: {structure['model_components']}")
        print(f"  Parameter groups: {list(structure['parameter_groups'].keys())}")

        if args.analyze_only:
            print("\nDetailed parameter analysis:")
            for group, params in structure['parameter_groups'].items():
                print(f"\n{group}:")
                for param in params:
                    shape = list(pytorch_state_dict[param].shape)
                    print(f"    {param}: {shape}")
            return

        # Convert to MLX format
        mlx_state_dict = convert_state_dict_to_mlx(pytorch_state_dict)

        # Add metadata from original checkpoint
        model_info = {
            "conversion_source": args.input_ckpt,
            "original_keys": list(pytorch_state_dict.keys()),
            "structure_analysis": structure,
            "model_type": args.model_type,
        }

        # Save MLX model
        output_path = save_mlx_model(mlx_state_dict, args.output_dir, model_info)

        print(f"\n✅ Conversion completed successfully!")
        print(f"MLX model saved to: {output_path}")
        print(f"\nTo load the model in Swift/MLX:")
        print(f"1. Use the weights.npz file for parameter loading")
        print(f"2. Refer to config.json for model structure")
        print(f"3. Use load_model.py as a reference for loading")

    except Exception as e:
        print(f"\n❌ Conversion failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
