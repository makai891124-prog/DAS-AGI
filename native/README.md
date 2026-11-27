# BTEC v1: a bounded binary transition engine

The CLI consumes a program and a batch of tapes. It does not import Python, load a model, download anything or execute bytes as CPU instructions. The optional Python bridge runs the CPU core in process. Read the [M4 evaluation](./evaluation.md) before choosing a backend.

For exact nearest-neighbor recall over tapes or four-feature rules compiled to SME2 LUTI4, see the separately built [M4 kernels and held-out evaluation](./m4/README.md). These are opt-in extensions, not new default VM opcodes.

## Run a complete example

From the repository root, with a C++17 compiler:

```sh
make -C native
python3 -m native.program q8 12 native/build/q8.btec native/build/input.bin
native/build/btec native/build/q8.btec once 1 4 \
  < native/build/input.bin > native/build/output.bin
shasum -a 256 native/build/output.bin
```

Expected output SHA-256: `0a16bd3d2ecbc5410300f51fc82b90aea4e7a106c2e4740ce6636e34c1cb7e1a`. This is the entire output tape for all 4,096 length-12 words, not just an accuracy count. Python is used here to **generate** input. Any producer implementing the format below can replace it.

- Replace `4` by `1` for the serial interpreter, `metal` for the single-pass Apple GPU, or `q8` for the single-threaded fused CPU implementation. The last option rejects anything other than the exact supported Q8 instruction sequence, including changes to its masks. There is no silent fallback.
- The [M4 executable and CPU library](./prebuilt/macos-m4/) are provided with [SHA-256 checksums](./prebuilt/macos-m4/SHA256SUMS). Verify with `(cd native/prebuilt/macos-m4 && shasum -a 256 -c SHA256SUMS)`. These are ad-hoc signed, not notarized releases. If the OS does not trust them, build from source. They were tested on M4/macOS 27.2.1; the deployment target is macOS 14, not a compatibility test on every version. Other CPUs should build from source. The CPU implementation requires little-endian; Metal is optional outside macOS.
- The CLI writes raw tapes to stdout, one JSON timing/stop summary to stderr, and exits nonzero on invalid input. `dispatch_ms` excludes file/pipe I/O; on Metal it **includes** pipeline creation and buffer preparation. `gpu_ms` is the GPU command buffer time, not end-to-end latency.

## Connect an existing learned pattern

The [compiler](./program.py) accepts the same `n`, `bias`, `weights` dictionary stored in `LocalAGI.patterns[name]`. It queries the existing `SpectralLearner` on every binary input, preserves its `score >= 0.5` decision, and emits three-input LUTs and multiplexers. There is no training or floating-point inference inside the native runtime. Export is deliberately limited to 1–8 binary features because enumeration is exponential. The continuous score, embedding and training dynamics are **not** preserved.

```python
from native.runtime import PatternPredictor

# Substitute agi.patterns[name] after learning; this fixture means "copy bit 0".
pattern = {"n": 1, "bias": 0.5, "weights": {"1": -0.5}}
predict = PatternPredictor(pattern)  # compile once; defaults to the locally built library
assert predict.labels([[0], [1], [1]]).tolist() == [0, 1, 1]
```

For a standalone export, `python3 -m native.program pattern pattern.json pattern.btec` accepts **one pattern**, not a whole agent snapshot. Each input feature occupies a slot starting at 0; read labels from slot `n`. For a prebuilt library, set `BTEC_LIB` to its absolute path. The default project inference path is unchanged.

## Binary contract

No header. Each 64-bit descriptor is **little-endian** on disk. A tape has 16 slots of 256 bits (512 bytes total); bit 0 is the least significant bit of the first byte of a slot. Concatenate tapes to make a batch. Except for rotations, 256 independent examples can be evaluated as bit planes.

| Bits | Field | Semantics |
|---|---|---|
| 63..56 | LUT | Output bit is `(lut >> ((A<<2) \| (B<<1) \| C)) & 1`. |
| 55..44 | A, B, C | Three consecutive 4-bit source slots, high to low. All read **before** the destination is changed. |
| 43..36 | route | Rotate the complete 256-bit LUT result left by 0–255 bits, including across machine words. |
| 35..32 | destination | One of 16 slots. Frames are applied in program order. |
| 31..16 | write mask | Repeat the 16-bit mask across the cell. A zero bit retains the previous destination bit. |
| 15..0 | signature | At the **end of a pass**, optionally compare the last frame's destination low 16 bits with this value. |

`once 1` applies exactly one pass. `fixed N` compares the **entire tape** before/after each pass; `resonance N` checks the signature; `both N` gives fixed-point detection priority. Stops are per tape. Reaching the host limit is reported as `limit`, **not** convergence. A matching signature is not proof of stability. Metal, fused Q8, and the library entry point currently support only one pass; CPU CLI accepts all policies.

There are no file, network, pointer, jump, or host-call operations in the format. Programs must contain 1–4,096 complete frames, inputs 1–16,384 complete tapes. The host rejects more than 65,536 rounds, 16 requested workers, or 32 million tape-frames before execution. These are work limits, not a wall-clock deadline or a security proof of the native host. A fixed-size tape with bounded rounds is a finite-state transducer, not an unbounded universal machine.

## Verify or reproduce the measurements

```sh
make -C native test                          # Python + NumPy for reference tests
BTEC_TEST_METAL=1 make -C native test        # also exercises the actual Apple GPU
python3 -m native.bench --metal --repeats 9  # omit --metal on non-Apple hardware
```

The compiler emits data descriptors only. The GPU driver compiles a **fixed, repository-owned** Metal shader; descriptor contents never become shader source. The Apple build uses Foundation/Metal from the system SDK; it does not require the offline `metal`/`metallib` command-line tools.
