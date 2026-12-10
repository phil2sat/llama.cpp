# Control-vector projection mode

This branch adds a projection mode to the existing GGUF control-vector loader.

## Usage

```bash
llama-server \
    --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --control-vector-scaled /path/to/qwen4-35b-a3b-cvec-nht.gguf:1.0 \
    --control-vector-layer-range 1 39 \
    --cvec-mode project \
    --cvec-dir per-layer \
    -ngl 999
```

Pair the model with the matching second shard as required by its model repository. The control vector must match the
model architecture, hidden width, layer numbering, and residual stream where it is applied.

For the N/H/T vector, use `per-layer` over layers 1–39: the direction is cycled across layers, so each layer has its
own direction tensor.

## Modes

- `--cvec-mode add` preserves the existing behavior: add the loaded vector to each selected layer.
- `--cvec-mode project` applies `h' = h - s (h · v) v`. The loader stores a unit-normalized direction `v` and
  preserves the loaded vector magnitude as projection strength `s`.
- `--cvec-dir per-layer` uses each layer's direction (default).
- `--cvec-dir single:L` reuses direction `L` throughout the selected layer range.

The mode is selected before the vector is loaded. The public C API follows the same order:
call `llama_set_adapter_cvec_mode()` before `llama_set_adapter_cvec().

## Vulkan

Projection is represented with ordinary ggml operations: `MUL_MAT`, `SCALE`, `REPEAT`, `MUL`, and `SUB`.
The Vulkan backend already implements these operation families, so this feature does not add a Vulkan-specific
kernel or change Vulkan dispatch. Backend scheduling still decides where each graph node executes.

The code path is backend-generic. It has not been runtime-tested on every Vulkan device or driver; validate with a
short prompt on the target GPU before long-running use.

## Notes

- The default remains additive mode, so existing control-vector behavior is unchanged.
- Projection mode interprets the loaded vector magnitude as strength. Use a normalized vector scaled by the desired
  strength when producing the GGUF file or when passing a CLI scale.
- The selected layer range is inclusive. Control vectors are indexed from layer 1; layer 0 has no direction tensor.
