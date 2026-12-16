# Citron on Radeon RX 7900 XT (20 GB)

> Thanks to [Kazuho Oku](https://github.com/kazuho) ([kazuho/citron](https://github.com/kazuho/citron)) for the original Citron inference engine and the DFlash2 speculative-decoding architecture this fork builds on.

A minimal fork of [kazuho/citron](https://github.com/kazuho/citron) that runs Citron on a **Radeon RX 7900 XT** (Navi 31, gfx1100, 84 CU, 20 GB VRAM). Upstream targets the 7900 XTX; this fork adds four small patches so XT owners get the same benefit, with DFlash2 speculative decoding tuned for the GSQ-RCO IQ3_XXS model.

> **MacOS port is available in the [macOS](https://github.com/kazuho/citron/tree/macOS#readme) branch.**

> This fork is listed on the upstream [Ports wiki](https://github.com/kazuho/citron/wiki/Ports). The small-batch temporary-aliasing bug ([#6](https://github.com/kazuho/citron/issues/6)) that `acb7578` worked around by forcing `prefill_batch = 4096` was addressed upstream by Kazuho Oku in [`b88ec9e`](https://github.com/kazuho/citron/commit/b88ec9e9d10df19ec34f27f41ffada1f3f506a4b) and is cherry-picked here. Note: on this fork's GSQ-RCO checkpoint, GPU output at batch 512 and 1024 is still corrupted after the cherry-pick even though `diagnostics/check-temporary-aliasing` reports 0 conflicts, so the forced-4096 override is kept for now (see the `b88ec9e` row in the patch table).

## What is Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon GPU. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response).

## Model

- Target: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ3_XXS, 2 shards, ~37 GB total)
- Drafter: `Qwen4-35B-A3B-DFlash2` converted to Q8_0 (551 MB), keeping its selector tables in BF16:

  ```sh
  llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf Qwen4-35B-A3B-DFlash2-Q8_0.gguf q8_0
  ```

## Patches (4 commits on top of upstream `main`, plus upstream fixes cherry-picked)

| Commit | Description |
|---|---|
| `acb7578` | **Adapt Citron to the Radeon RX 7900 XT (20 GB).** `select_gpu()` accepts `"7900 XT"` as well — upstream only matches `"7900 XTX"`, so the XT was rejected with "No Radeon RX 7900 XTX is visible to Vulkan". `Qwen4.prefill_batch` always used batch 4096 for GSQ-RCO checkpoints (file_type 23): the small-batch path (`batch < 1024`, temporary aliasing) produced **wrong logits when group >= 5 layers** → garbage output. Verified with `diagnostics/check-tile-matvec`, `fixed-logits`, `check-prompt-cycle` (batch 32 + 8-layer slice = garbage; batch 4096 + 8-layer slice = correct). `dflash2_confidence` default `0.35` → `0.7` (at 0.35 the drafter proposes mostly junk under sampling: 21% acceptance vs 44% at 0.7). Diagnostics GPU rename. **The forced-4096 override is still in effect** — see the cherry-picked `b88ec9e` row below for why it was not removed. |
| `b88ec9e` (upstream, cherry-picked) | **Fix the temporary-aliasing race at small prefill batches ([#6](https://github.com/kazuho/citron/issues/6)).** Temporaries shared memory when their lifetimes were disjoint in the generic ops, but decode, short prefill tails and verification widths run fused row units instead, where they need not be: the `qwen4_mix_q8` row unit reads `normalized` while writing `qx`, which placement had given the same address, so at prefill batch 64–768 a workgroup's packing could overwrite channels another had yet to read. Both packings (Graph's interval packing and the prompt graphs' largest-first) now let two temporaries share memory only if their lifetimes are disjoint in the generic ops **and** in each recorded sequence that runs. Cherry-picked together with its prerequisite `02d703b` (the placement-schedule recording and `diagnostics/check-temporary-aliasing` tool). **Caveat:** with the GSQ-RCO checkpoint on this fork, `diagnostics/check-temporary-aliasing` reports 0 conflicts at batches 64–2048 after the cherry-pick, yet real GPU generation at batch 512 and 1024 still produces corrupted logits (batch 4096 output is correct) — the diagnostic apparently does not cover every sequence that runs. The forced `prefill_batch = 4096` override from `acb7578` is therefore kept until the remaining discrepancy is understood. |
| `d49c27f` | Stub `/metrics` and `/mcp` so PolyStrata monitors stop 404-spamming the log (581 `/metrics` + 58 `/mcp` errors before the stub). |
| `f4ef4f7` | Map OpenAI/OpenCode reasoning efforts onto Citron's scale: `none→off`, `minimal→low`, `low→low`, `medium→high`, `high→high`, `xhigh→xhigh`; unknown values fall back to the server default instead of 400. Fixes OpenCode `unknown reasoning effort`. |
| `5ff4974` | Sanitise reserved turn delimiters in chat content instead of rejecting: content containing `[im_start]`/`[im_end]`/`[endoftext]` is rendered so it cannot forge turn boundaries. Fixes OpenCode `message contains a reserved turn delimiter` (agent history / tool output often mentions these tokens). |

## Benchmarks (RX 7900 XT, ctx 262144, batch 4096)

| Metric | No draft | With DFlash2 (width 8, conf 0.7) |
|---|---:|---:|
| Prefill, 65k prompt | 3,588–3,736 tok/s | ~2,750 tok/s (−23%) |
| Decode, code (greedy, via API) | 143 tok/s | **239 tok/s (+67%)** |
| Decode, code (temp 0.2) | 141 tok/s | 208 tok/s (+48%) |
| Decode, Vietnamese prose (greedy) | 153 tok/s | 342 tok/s (+124%) |
| Decode, English prose (greedy) | 153 tok/s | 173 tok/s (+13%) |
| VRAM | 16.5 GiB arena | ~18.3 GB resident |

Everything fits in 20 GB. Compared to the author's XTX benchmark (4,556 prefill / 180 decode @65k), the XT reaches ~82% prefill / ~80% decode — consistent with 84 vs 96 CU and 800 vs 960 GB/s.

### Measured speeds vs llama.cpp Q3_K_XL (same card)

| Workload | Citron GSQ IQ3_XXS + DFlash2 | llama.cpp Q3_K_XL (Strata) |
|---|---:|---:|
| Prefill (65k prompt, no draft) | 3,588–3,736 tok/s | 1,156–1,247 tok/s |
| Prefill by length (with draft) | 3.6k tok: 1,524 tok/s · 21.6k tok: 3,198 tok/s | — |
| Decode, code temp 0 | **204.6–205.0 tok/s** | 92–110 tok/s |
| Decode, chat temp 0.5–0.7 | 136–184 tok/s | — |
| VRAM resident | ~18.34 GB | ~20.7 GB |

## DFlash2 experience

- **Greedy is lossless**: output is byte-for-byte identical to non-draft decoding (verified on Python, Vietnamese, English prose). No quality trade-off.
- Big wins on structured content: code, JSON, tool calls, Vietnamese (+100–124%).
- English creative prose gains little (+13%, ~43% acceptance).
- **Sampling (temp 0.7) gains almost nothing** — adaptive verification requires greedy, and low confidence proposes junk. If you mostly chat at temp > 0, drop `--draft` (you also get 23% faster prefill back).
- Prompt cache works well (65k-token repeat request: 1 token prefill, 65,262 cached), which offsets the slower speculative prefill for agentic workloads.

## Two gotchas worth knowing

1. **Lazy VRAM load — not MoE expert loading.** The server starts vocab-only (`vocab only - skipping tensors`, ~48 MB VRAM) and builds the GPU arena on the **first generation request** (~18.3 GB after). All weights (including every MoE expert) are uploaded once when the graph is built; expert routing happens inside the FFN shaders (`src/compute.c`: "The selected experts themselves are discovered entirely inside the FFN shaders"). Send one short request to warm up after restart.
2. **`rocm-smi --showpids` shows nothing** while Citron is running — Citron uses Vulkan/RADV, not the ROCm KFD path. Use `rocm-smi --showmeminfo vram` instead.

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

```sh
git submodule update --init
rake
```

A reproducible container build (Debian trixie):

```sh
docker run -d --name citron-build -v "$PWD":/work -w /work debian:trixie sleep infinity
docker exec citron-build bash -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends \
  ruby ruby-dev rake cmake make g++ git libvulkan-dev mesa-vulkan-drivers vulkan-tools \
  glslc git-lfs spirv-tools libomp-dev unzip webrick"
docker exec citron-build bash -c "cd /work && gem install webrick && git lfs pull && rake"
```

Download the GSQ-RCO model files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (IQ3_XXS, 2 shards). Set `model` to the path of the first shard; Citron finds the second shard in the same directory.

## Run

```sh
bin/citron --listen 0.0.0.0:8080 \
  --model /models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --reasoning high --temperature 0.5 --context-size 262144 \
  --draft /models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
```

The OpenAI-compatible endpoint is at `http://127.0.0.1:8080/v1`; the bundled chat UI at `http://127.0.0.1:8080/`. Reasoning defaults to `high` (`--reasoning off|low|high|xhigh`). Use `--langfix` to reduce unintended language switching in the answer.

## Multilingual LoRA fix (anti language-contamination)

For the GSQ-RCO IQ3_XXS model, a multilingual-fix LoRA can be applied to `output.weight` (lm_head, 248320 × 2048, Q6_K) to reduce language contamination in answers. The delta (rank 37, alpha 37) is shared with the UD-Q3_K_XL variant: mean |Δ| between the two `output.weight` tensors is ≈ 0.00003–0.00025 (requantize noise) while the LoRA delta norm is ~0.15, so the same LoRA is valid for both.

The patch script is [`scripts/apply-lora-gsq.py`](scripts/apply-lora-gsq.py). It dequantizes the `output.weight` region from Q6_K, adds the LoRA delta `B @ A`, and requantizes Q6_K in place (248,320 rows in ~17 s, worst requantize error 0.00509). Before writing, it verifies the region's SHA256 against a backup and aborts if the tensor has already changed.

**Prerequisites**

- Python packages `numpy` and `gguf` (GGUF reader/quantization).
- A backup of the original `output.weight` region plus its JSON metadata (`data_offset`, `nbytes`, `sha256`) — the script refuses to run unless the current region still matches the backup.
- Set the three path constants at the top of the script to your local files:
  - `SHARD` — the GSQ-RCO IQ3_XXS model shard 1 (`…-00001-of-00002.gguf`)
  - `LORA` — the multilingual-fix LoRA GGUF
  - `BACKUP_META` — the backup metadata JSON

**Run**

```sh
python scripts/apply-lora-gsq.py
```

**Restore** — copy the backed-up region back over the `output.weight` region (offset/length from the backup metadata); no model re-download needed.

## Notes & trade-offs

- **Why IQ3_XXS is the reference configuration.** It is the quantization that keeps the full model plus the 256K-token context inside the card's 20 GB VRAM: measured resident is ~18.3 GB (benchmark table above), leaving headroom for scratch buffers and the DFlash2 drafter. Heavier quantizations do not fit — UD-Q3_K_XL is ~30.9 GB on disk, larger than the card's entire 20 GB VRAM (measured resident ~20.7 GB, already past the limit), so it cannot hold the full model plus the full context on this card. IQ3_XXS is therefore the configuration this fork targets and benchmarks against.
- **DFlash2 only helps at low temperature.** Adaptive verification requires greedy decoding; at high temperature the drafter's proposals are mostly rejected. For high-temperature creative chat, disable `--draft` — prefill is also ~23% faster without it.
- **Minimal local fork.** Upstream only matches the 7900 XTX, so the GPU name is patched here. The prefill-batch override from `acb7578` (always 4096 for GSQ-RCO) is still in effect: upstream [`b88ec9e`](https://github.com/kazuho/citron/commit/b88ec9e9d10df19ec34f27f41ffada1f3f506a4b) (kazuho/citron#6, cherry-picked here with its prerequisite `02d703b`) makes `diagnostics/check-temporary-aliasing` report 0 conflicts, but GPU output at batch 512/1024 on this checkpoint is still corrupted, so the override stays until that gap is explained. This fork is listed on the upstream [Ports wiki](https://github.com/kazuho/citron/wiki/Ports). Watch for upstream updates.
- **No vision support.** Citron hard-codes `modalities: {vision: false}` and has no image/mmproj code path; image input is not available in this build.

---

Original project: [kazuho/citron](https://github.com/kazuho/citron). Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands are in [benchmark.md](benchmark.md).