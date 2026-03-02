# Phase 0: TFJS Compatibility Spike — Results

> **Date**: 2026-03-01
> **Status**: PASSED — proceed to Phase 1

---

## Environment

| Component        | Version             |
| ---------------- | ------------------- |
| Node.js          | v22.22.0            |
| npm              | 10.9.4              |
| @tensorflow/tfjs | 4.22.0              |
| Vitest           | 4.0.18              |
| TypeScript       | ~5.9.3              |
| Test environment | jsdom (CPU backend) |

---

## Results Summary

| Test                                    | Status | Notes                                         |
| --------------------------------------- | ------ | --------------------------------------------- |
| V1 model loads from Google Storage      | PASS   | `mobilenet_v1_0.25_224/model.json`            |
| V2 model loads from Google Storage      | PASS   | `mobilenet_v2_..._0.35_224_no_top/model.json` |
| V1 layer extraction (`conv_pw_13_relu`) | PASS   | Layer exists and is accessible                |
| V2 layer extraction (`out_relu`)        | PASS   | Layer exists and is accessible                |
| V1 truncated + Flatten prediction       | PASS   | Output shape: `[1, 12544]`                    |
| V2 truncated + GAP prediction           | PASS   | Output shape: `[1, 1280]`                     |
| URL construction (v1, all alphas)       | PASS   | Including `1.00 → 1.0` edge case              |
| URL construction (v2, all alphas)       | PASS   | Standard `toFixed(2)` formatting              |
| Tensor memory leak check                | PASS   | No leaked tensors after predict+dispose       |

**8/8 tests passed** in ~2.3s (excluding model download time).

---

## Key Findings

### 1. TFJS 4.22.0 is fully compatible

No changes needed to the model loading logic. Both Google-hosted checkpoint URLs respond correctly, and the model topology is unchanged from what the original library expects.

### 2. Output shapes confirmed

| Backbone              | Post-truncation layer | Post-processing          | Output shape |
| --------------------- | --------------------- | ------------------------ | ------------ |
| MobileNet V1 (α=0.25) | `conv_pw_13_relu`     | `Flatten`                | `[1, 12544]` |
| MobileNet V2 (α=0.35) | `out_relu`            | `GlobalAveragePooling2D` | `[1, 1280]`  |

These shapes determine the input size of the trainable classification head.

### 3. Shared layer disposal is a real footgun

When creating a truncated model via `tf.model({ inputs, outputs })`, it shares layer instances with the original model. Disposing both causes "Layer already disposed" errors. The original library has this bug in `CustomMobileNet.dispose()`.

**Fix for our implementation**: Only dispose the outermost model (the sequential wrapper), which cascades to shared layers. Never dispose both the base and truncated model.

### 4. Backend falls back gracefully

In jsdom (no WebGL), TFJS falls back to the CPU backend automatically. The WebGL initialization failure is a warning, not an error. In the browser, WebGL will be used and performance will be significantly better.

### 5. No version pinning needed

Unlike the original library (pinned to TFJS 1.3.1), we can use the latest TFJS 4.x without issues. The `^4.22.0` range in package.json is fine.

---

## Decision

**Use `@tensorflow/tfjs@^4.22.0`** — no version pinning, no compatibility shims needed.

Proceed to Phase 1 (Foundation: Types & Definitions).
