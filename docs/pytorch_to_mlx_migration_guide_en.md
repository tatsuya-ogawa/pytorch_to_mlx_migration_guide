# PyTorch to MLX Migration Guide

This document explains how to migrate a PyTorch model to Swift/MLX. When a network cannot be expressed cleanly with Core ML, MLX lets you rebuild the architecture in Swift, keep custom Metal components, and validate the port end to end.

## Table of Contents
- [1. Introduction](#1-introduction)
- [2. Environment Setup](#2-environment-setup)
- [3. Conceptual Differences](#3-conceptual-differences)
- [4. Migration Workflow](#4-migration-workflow)
  - [4.1 Porting Module Definitions](#41-porting-module-definitions)
  - [4.2 Mapping Layers and Operations](#42-mapping-layers-and-operations)
  - [4.3 Training Loops and Optimisation](#43-training-loops-and-optimisation)
  - [4.4 Data Loaders and Preprocessing](#44-data-loaders-and-preprocessing)
- [5. Verification & Debugging](#5-verification--debugging)
  - [5.1 Weight Graph Consistency](#51-weight-graph-consistency)
  - [5.2 Capturing Intermediate Tensors](#52-capturing-intermediate-tensors)
  - [5.3 Safetensor Reports](#53-safetensor-reports)
- [6. Performance Optimisation](#6-performance-optimisation)
- [7. Common Pitfalls](#7-common-pitfalls)
- [8. Additional Resources](#8-additional-resources)

## 1. Introduction

Even when a PyTorch model relies on bespoke layers or Metal shaders, Swift/MLX allows you to replicate the graph with near feature parity. This guide serves as a checklist for rebuilding, validating, and optimising that port.

## 2. Environment Setup

1. **Create an Xcode Project**  
   - Start a macOS App or Swift Package with Xcode 15 or later and target Apple Silicon (arm64).  
   - Support Swift 5.9+ and macOS 13+ to use the MLX Swift package.

2. **Add the MLX Swift Package**  
   - Use `File > Add Packages...` and point to `https://github.com/ml-explore/mlx-swift`.  
   - Link the package to your target under *Frameworks, Libraries, and Embedded Content*.

3. **Initial MLX Setup**  
   - Enable Metal GPU access (e.g., App Sandbox → Hardware → GPU) and adjust `Info.plist` as needed.  
   - Keep supporting Python tooling (conversion, comparison scripts) in a separate `uv` or `venv` environment, while Swift remains the authoritative implementation.  
   - Clone the original PyTorch repository next to the Xcode project and ignore it in the Swift repo so you can reference `state_dict` dumps without polluting your SCM history.

## 3. Conceptual Differences

MLX executes lazily; tensor operations are deferred until a value is consumed. During debugging, force evaluation with `tensor.asnumpy()` or `MLX.eval(_)` so you can see when memory is actually being allocated and kernels are launched.

## 4. Migration Workflow

Migrating mostly involves mirroring the PyTorch hierarchy inside Swift modules. Start by collecting `state_dict` keys, then recreate the nesting structure with `Module` and `@ModuleInfo`.

When the port is repetitive, consider drafting a migration prompt for an AI coding assistant (Codex, ChatGPT, etc.). Include:

- Source PyTorch class definitions and representative keys  
- The intended Swift/MLX module layout and naming scheme (`@ModuleInfo(key:)`)  
- Entry points (`callAsFunction`, helpers) and any custom behaviours

Review generated code carefully; it is a head-start, not a substitute for manual verification.

### 4.1 Porting Module Definitions

```swift
final class GenericMLP: Module {
    @ModuleInfo(key: "layers")
    var layers: [Linear]

    init(layerSizes: [Int]) {
        layers = layerSizes.windows(ofCount: 2).map { sizes in
            Linear(inputSize: sizes.first!, outputSize: sizes.last!)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        layers.dropLast().reduce(x) { $1($0).gelu() }
        return layers.last!(x)
    }
}
```

`@ModuleInfo(key: "layers")` ensures MLX serialises parameters as `layers.0.weight`, matching PyTorch. Split nested components (tokenisers, transformers, upsamplers) into their own `Module` types and annotate each level:

```swift
final class Transformer1D: Module {
    @ModuleInfo(key: "transformer_blocks")
    private var blocks: [BasicTransformerBlock]
}

final class BasicTransformerBlock: Module {
    @ModuleInfo(key: "attn1")
    private var selfAttention: Attention

    @ModuleInfo(key: "attn2")
    private var crossAttention: Attention

    @ModuleInfo(key: "ff")
    private var feedForward: FeedForward
}
```

### 4.2 Mapping Layers and Operations

Common tensor reshapes between PyTorch and MLX:

- `Conv2d`: `[out, in, h, w] → [out, h, w, in]`  
- `ConvTranspose2d`: `[in, out, h, w] → [out, h, w, in]`  
- `Linear`/`Embedding`: ensure the axes match; often a transpose is needed.

Run `python3 tools/pytorch_mlx/weight_mapping_analyzer.py --pytorch ... --mlx ... --export-plan weight_plan.json` to generate a transpose plan, then apply it in your Swift loaders (e.g., an `applyWeightTransformation` helper).

### 4.3 Training Loops and Optimisation

MLX Swift provides `Grad` and optimisers, so the usual `loss.backward()` / `optimizer.step()` pattern is achievable. If part of your training pipeline injects custom Metal kernels or non-differentiable operations, either replicate that logic in Swift/Metal or keep those steps in PyTorch.

### 4.4 Data Loaders and Preprocessing

Preprocessing mismatches are a frequent source of disagreement. Export the input batch as a safetensor first and confirm PyTorch and MLX receive identical tensors before comparing deeper outputs.

## 5. Verification & Debugging

Always export final or intermediate outputs as safetensors and compare them numerically against PyTorch to catch subtle regressions.

### 5.1 Weight Graph Consistency

1. Generate `pytorch_analysis.json` with `python3 tools/pytorch_mlx/export_state_metadata.py checkpoint.ckpt`.  
2. Produce `mlx_analysis.json` from the Swift model (or dump it via helper scripts). Ship the PyTorch JSON in your Swift bundle so apps can load it directly.  
3. Run `python3 tools/pytorch_mlx/structure_comparator.py --pytorch ... --mlx ...`.

The report highlights missing and extra keys, helping you spot naming or transpose issues quickly.

### 5.2 Capturing Intermediate Tensors

Register hooks in PyTorch to dump activations via `safetensors.torch.save_file`. On the Swift side, expose callbacks that capture arrays, convert them with `asnumpy()`, and save through `safetensors.numpy.save_file`. Ensure identical input ordering, dtype conversion, and normalisation across both implementations.

### 5.3 Safetensor Reports

Use `python3 tools/pytorch_mlx/comparison/safetensor_visualizer.py pytorch.safetensors mlx.safetensors` to obtain statistics and nine-panel visualisations. Check histogram alignment and diagonal scatter plots; misaligned axes indicate scale shifts that need further debugging.

## 6. Performance Optimisation

- **Autorelease Pools**: wrap heavy render or inference loops in `autoreleasepool { ... }` to drop temporary Metal objects promptly.  
- **Clear GPU Cache**: call `MLX.GPU.default.clearMemoryPool()` when memory pressure spikes.  
- **Chunk Large Workloads**: break high-resolution tokenisers or triplane renders into smaller tiles to reduce peak usage.  
- **CPU/GPU Coordination**: avoid holding GPU buffers longer than necessary and delay `asnumpy()` until you actually need host copies.

## 7. Common Pitfalls

- **Marching Cubes**: MLX has no built-in alternative; implement it in Metal if you only need forward passes.  
- **CUDA-Only Ops**: port custom CUDA kernels to Metal or Swift SIMD equivalents.  
- **Autograd Gaps**: confirm that every operation you use has gradient support; otherwise provide custom gradients or leave training in PyTorch.  
- **File Formats**: bridge `.pt` checkpoints to `.npz`/`.safetensors` with `tools/pytorch_mlx/convert_checkpoint_to_mlx.py`, then validate using the mapping tools.

## 8. Additional Resources

- Repository applying these steps: [TripoSRMlx](https://github.com/tatsuya-ogawa/TripoSRMlx)
