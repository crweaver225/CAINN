# CAINN Roadmap (2027–2028)

A plan for the next one to two years. The goal is a library I understand top to bottom: fix it,
prove it correct, make it fast, then use it to train a small language model. After that it can
grow toward embedded, assembly or the GPU.

## Ground rules
- **I write every line of code.** LLMs explain, review and give hints; they don't write the solutions.
- **No third-party libraries** except nlohmann/json. Libraries outside the repo (NumPy, PyTorch)
  are fine as test oracles that check my numbers.
- **Measure everything.** Every fix or optimization gets a before/after number in the log at the
  bottom of this file.
- **Each phase ends with a tagged release** (`v0.1`, `v0.2`, ...) and a working notebook.

Time estimates assume hobby pace (about 5–10 hours a week).

---

## Phase 1: Bug fixes (~1 month)
**Goal:** every feature that exists either works correctly or is removed.

*Tip:* a basic gradient checker (Phase 2) makes several of these fixes easy to verify. It's worth
writing one early, even a rough version.

### Training correctness
- [X] Reported loss divides by batches + 1: `_batchesInIteration` starts at 1 (Output_Layer)
- [X] Output layer bias is never trained or saved
- [X] Partial final batch: weight gradients divide by the full batch size, the FC bias by the
      active size; make them consistent
- [X] Leaky ReLU derivative uses 0.001; the forward pass uses 0.01
- [X] `Tanh` is in the enum but silently acts as `Pass`: implement it or remove it

### Convolution and pooling
- [ ] Conv weight gradient with stride > 1 indexes `input[kr + oy]` instead of
      `input[oy*stride + kr]` and writes past its buffer
- [ ] Maxpool on non-square inputs uses rows where it should use columns
- [ ] Dropout after a conv layer loses channels (`SetBatchDimensions` forces channels to 1)

### Embedding layer
- [ ] Gradient index is wrong for every sample after the first in a batch
- [ ] Forward/backward loop over the full batch, not the active one
- [ ] Plain SGD update with no division by batch size (make it consistent with the other layers)
- [ ] Token 0 is hard-wired as padding: make it explicit or configurable

### Save / load (Network_Saver)
- [ ] Conv weights save only k×k of the kernels×channels×k×k values
- [ ] Layer parameters load from fixed indices; conv followed by maxpool reloads wrongly
      (use a running index)
- [ ] Conv bias and output bias aren't saved
- [ ] Embedding loads with the wrong index and the wrong size

### Memory and undefined behaviour
- [ ] `Tensor` copy and move assignment leak the old buffer
- [ ] `std::unique_ptr<float>` holding `new float[]` (bias, input arrays, batch pointer arrays):
      switch to `std::unique_ptr<float[]>`
- [ ] `memset` on the batch pointer arrays uses `sizeof(float)` instead of `sizeof(float*)`
- [ ] `Tensor::UpdateTensor` leaves channels out of its copy size
- [ ] Softmax starts its max at `-infinity`, which `-ffast-math` assumes never happens
- [ ] Thread pool silently skips work queued while stopped: add an assert
- [ ] `Dimensions.h` uses `std::vector` without including `<vector>`
- [ ] Python `__del__` doesn't free the C++ object

### Done when
- [ ] The project builds and trains cleanly under `-fsanitize=address,undefined`
- [ ] A conv network saves, reloads and gives identical predictions
- [ ] Fashion-MNIST accuracy is recorded in the log
- [ ] Tagged `v0.1`

---

## Phase 2: Test suite for regression and speed (~1–2 months)
**Goal:** any future change can be checked for correctness and speed in one command.

### Correctness tests
- [ ] A tiny test runner of my own (no framework): register tests, run them, report pass/fail
- [ ] **Gradient checker:** compare each layer's backward pass with finite differences
      (`(f(x+h) - f(x-h)) / 2h`) for inputs, weights and biases
- [ ] Per-layer reference tests against hand-computed or NumPy results: FC, conv (strides 1 and 2,
      several channel counts), maxpool (square and non-square), dropout (mask and scaling),
      flatten, embedding, softmax + cross-entropy, MSE
- [ ] Optimizer tests: Adam and SGD steps on a known quadratic
- [ ] Save/load round trip for every layer type
- [ ] End-to-end smoke tests: XOR converges; a small MNIST subset reaches a minimum accuracy
- [ ] Partial-batch tests (batch size that doesn't divide the dataset)
- [ ] Deterministic mode: fixed random seeds so results can be reproduced exactly

### Speed benchmarks
- [ ] Benchmark harness: run each kernel at fixed sizes and print GFLOP/s and milliseconds
- [ ] Kernels: matmul (forward, input gradient, weight gradient shapes), conv (the notebook's
      four conv shapes), full training step for the Fashion-MNIST network
- [ ] Calculate the CPU's theoretical peak GFLOP/s and report each kernel as a % of it
- [ ] Save results to a file so runs can be compared over time

### Tooling
- [ ] CMake targets: `cainn_tests`, `cainn_bench`
- [ ] A sanitizer build configuration (ASan + UBSan)
- [ ] A script that runs tests, then benchmarks, and compares against the last saved results

### Done when
- [ ] Every layer passes the gradient checker
- [ ] One command runs all tests; another runs all benchmarks
- [ ] Tagged `v0.2`

---

## Phase 3: Code cleanup and architecture (~2–3 months)
**Goal:** a codebase that's easy to extend, ready for faster kernels (Phase 4) and transformer
layers (Phase 5). The test suite protects every change.

### Separate concerns
- [ ] **Move the optimizer out of the layers.** Layers compute gradients only; an `Optimizer`
      (SGD, Adam, later AdamW) updates every parameter. This removes the duplicated Adam code.
- [ ] Each layer exposes its parameters and gradients (e.g. a list of parameter/gradient tensor
      pairs), so the optimizer, saver and gradient checker can treat all layers the same way
- [ ] Use the standard gradient sign convention (gradient = d loss / d output, update with `-=`)

### Shapes
- [ ] Make tensor shapes explicit and checked: assert shapes in every `Build`, and
      `[batch, sequence, features]` support for future sequence models
- [ ] Remove the "one row per sample" assumption from the layers

### Network structure
- [ ] Design how layers with more than one input will work (needed for residual connections
      in Phase 5): a small layer graph, or a residual-block layer
- [ ] Rework save/load around the parameter list so new layers need no special saver code

### Cleanup
- [ ] Remove dead code: the L2 flag (or implement it), `clipData`, `ShuffleTrainingDataPerEpoch`
- [ ] Fisher–Yates shuffle (the current swap chain isn't uniform and never moves the last element)
- [ ] Python bindings: pass one contiguous buffer plus a stride, not ctypes arrays built element
      by element; remove the extra copies in `AddInputInBatches` / `SetData`
- [ ] Fix names: `Propogate` → `Propagate`, `droppout`, `iteartions`, `SetPrintLossEverIterations`
- [ ] Consistent style and formatting across files

### Done when
- [ ] All tests still pass, and Fashion-MNIST accuracy matches the Phase 1 log
- [ ] Adding a new layer type touches only that layer's files
- [ ] Tagged `v0.3`

---

## Phase 4: Optimization for dense and convolutional networks (~3–4 months)
**Goal:** learn performance engineering by making matmul and convolution fast. Predict each
speedup before measuring it, and log why it helped.

### Easy wins first
- [ ] Multithread the weight-gradient computation (currently serial): split weight rows
      across threads
- [ ] Use threads when batch < core count (split into `min(batch, cores)` chunks)
- [ ] Remove the per-value global mutex in the conv kernel gradient: per-thread buffers, then sum

### GEMM (one step at a time, benchmarking each)
- [ ] Treat the whole batch as one matrix: one matrix-matrix product instead of 64
      matrix-vector products
- [ ] Try all six loop orders; explain the results using cache lines and strides
- [ ] Cache blocking for L1/L2/L3; measure with `perf stat -e cache-misses`
- [ ] Pack panels into contiguous buffers
- [ ] Register micro-kernel with SIMD (GCC vector types or AVX2 intrinsics)
- [ ] Multithread over output tiles
- [ ] Read the compiler's assembly for the inner loop at each step (`objdump -d`, `g++ -S`)

### Convolution
- [ ] im2col + GEMM for forward, input gradient and weight gradient
- [ ] Per-thread scratch buffers; threading across samples
- [ ] Compare against direct convolution for the small first layer (1 input channel)

### Targets
- [ ] Compare against the reference numbers in `~/Desktop/gemm_reference` *only after* finishing:
      GEMM 41–145 GFLOP/s depending on shape, conv 100–110 GFLOP/s on the 32/64-channel layers
- [ ] Fashion-MNIST training: record the speedup over Phase 3 with identical accuracy

### Done when
- [ ] Matmul and conv reach a recorded % of theoretical peak
- [ ] All tests pass; speed benchmarks show no regressions
- [ ] Tagged `v0.4`

---

## Phase 5: Transformer layers for a small LLM (~4–6 months)
**Goal:** train a small GPT-style model that produces slightly coherent text.

### Building blocks (each with gradient-checker tests)
- [ ] Token embedding + learned positional embedding
- [ ] LayerNorm
- [ ] GELU
- [ ] Causal self-attention, single head first, then multi-head
- [ ] Residual connections
- [ ] Transformer block (LayerNorm → attention → residual → LayerNorm → MLP → residual)
- [ ] Per-token softmax cross-entropy over the vocabulary
- [ ] Weight tying between the input embedding and the output projection

### Training
- [ ] AdamW (decoupled weight decay)
- [ ] Learning-rate warmup and cosine decay
- [ ] Global gradient-norm clipping
- [ ] Gradient accumulation (larger effective batches)
- [ ] Checkpointing: save and resume training, including optimizer state
- [ ] Evaluation on held-out data during training

### Data and text
- [ ] Character-level tokenizer
- [ ] BPE tokenizer (train and encode/decode)
- [ ] Streaming data loader for text files bigger than memory
- [ ] Sampling: temperature, top-k; stop at a newline or end token

### Milestones
- [ ] Overfit one small batch (proves the model can learn)
- [ ] Character-level Shakespeare model, ~1–5M parameters: recognizable words and play format
- [ ] Simple-English stories (TinyStories-style data), ~10–30M parameters: fluent short stories
- [ ] Character dialogue: train or fine-tune on `HUMAN:` / `BOT:` style conversations for an
      animatronic personality

### Done when
- [ ] A small model trains on my machine and generates slightly coherent text
- [ ] Tagged `v1.0`

---

## After v1.0: options
- **Embedded:** a trained-network exporter (weights as `const` arrays in a C header) plus a
  static-memory, inference-only runtime; int8 quantization; an eye-tracking CNN on an ESP32-S3.
- **Assembly:** `rdtsc`/`cpuid` helpers, an x86 GEMM micro-kernel in a `.S` file, and int8
  kernels for the ESP32-S3's vector instructions.
- **GPU:** hand-written CUDA kernels for the RTX 2060 (matmul, attention, softmax), aiming at a
  model around GPT-2 small (~124M parameters).

---

## Log
Record measurements here: date, change, accuracy, speed, and why it helped (or didn't).

| Date | Change | Result |
|---|---|---|
| | | |
