# Pretraining Plan: Sub-16B DeepSeek-V4-style Model on Apertus Data

## Goal

Pretrain a **<16B-parameter** decoder-only LLM that reproduces the **DeepSeek-V4** architectural recipe (released April 24, 2026) at small scale, using the **Apertus** pretraining data and the **Apertus / swiss-ai Megatron-LM** training stack, with **Muon** as the matrix-parameter optimizer.

## 1. Reference points (what we are copying from)

| Source | What we take |
|---|---|
| **DeepSeek-V4 Preview** (Apr 2026, Pro 1.6T-A49B / Flash 284B-A13B) | High-level recipe: MoE + sparse attention + Muon + FP8/FP4 mixed precision; aux-loss-free routing |
| **DeepSeek-V3** (open arch, the immediate ancestor of V4) | Concrete, reproducible config: MLA, fine-grained MoE, shared experts, sigmoid router, aux-free bias, MTP head |
| **Moonlight-16B-A3B** (Moonshot, Feb 2025) | Existence proof of DeepSeek-V3-small + Muon at 15.29B-total / 2.24B-active on 5.7T tokens — this is our size target |
| **Apertus 8B / 70B** (swiss-ai, Sep 2025) | Pretrain data pipeline, Megatron-LM fork, WSD LR schedule, goldfish loss, batch ramp-up, multi-stage data curriculum |
| **Muon paper** (Moonshot 2502.16982) | Optimizer hyperparameters, RMS-matching, Newton-Schulz coefficients, ZeRO-1 distributed impl |

> **Caveat on "V4 architecture"**: V4's two novel pieces — (a) hybrid Compressed Sparse Attention + Heavily Compressed Attention (DSA), (b) Engram conditional-memory hash lookup — were announced April 24, 2026 but full implementation details are still landing. The plan therefore uses **V3 architecture as the implemented baseline** and adds the V4 ingredients that are already concrete (Muon, FP8 routed-expert path, optionally a DSA prototype). DSA / Engram are tracked as **stretch features** in §7.

## 2. Target model config (~15B total / ~2.5B active)

Base it on Moonlight-16B-A3B's `config.json` (DeepSeek-V3 family). Stays well under the 16B budget on total params, far under on activated params.

```python
# config (HF DeepseekV3-style, registered in Megatron via --multi-latent-attention + MoE flags)
hidden_size            = 2048
num_hidden_layers      = 27
num_attention_heads    = 16
num_key_value_heads    = 16          # MLA; KV is compressed via kv_lora_rank
kv_lora_rank           = 512
q_lora_rank            = None         # (Moonlight-style; enable for V3-large variant)
qk_nope_head_dim       = 128
qk_rope_head_dim       = 64
v_head_dim             = 128
intermediate_size      = 11264        # used in first dense layer
moe_intermediate_size  = 1408         # per-expert FFN size
n_routed_experts       = 64
n_shared_experts       = 2
num_experts_per_tok    = 6            # top-k
first_k_dense_replace  = 1            # layer 0 stays dense
moe_layer_freq         = 1
scoring_func           = "sigmoid"
topk_method            = "noaux_tc"   # aux-loss-free with bias term (V3/V4)
routed_scaling_factor  = 2.446
rope_theta             = 50000.0
max_position_embeddings = 8192        # stage-1; long-context extension separately
vocab_size             = 163840       # use Apertus tokenizer instead → see §4
```

Param budget sanity-check (Moonlight numbers): **15.29B total, 2.24B activated** → fits under 16B.

## 3. Repo & code layout

Working directory: `/Users/tianyi/fireworks/pretrain/`

```
pretrain/
├── PLAN.md                                  # this doc
├── apertus-pretrain-code/   (cloned)        # Apertus slurm launch scripts ✓
├── apertus-pretrain-data/   (cloned)        # data reconstruction pipelines ✓
├── apertus-tech-report/     (cloned)        # arXiv 2509.14233 reference ✓
├── Megatron-LM/             (to clone)      # fork of swiss-ai/Megatron-LM
│                                            #   → adds DeepSeek MLA+MoE + Muon
├── Moonlight/               (to clone)      # MoonshotAI/Moonlight, source of Muon
└── scripts/
    ├── submit_dsv4_small.sh                 # adapted from submit_apertus_8b.sh
    ├── tokenize_data.sh
    └── prepare_data.sh
```

Confirmed from the clone: `apertus-pretrain-code/pretraining/submit_apertus_8b.sh` already wires up Megatron `pretrain_gpt.py` with WSD LR, batch ramp-up, goldfish loss, async dist checkpointing, slurm auto-requeue. We copy and edit it.

Confirmed from `swiss-ai/Megatron-LM/megatron/training/arguments.py`:
- ✅ `--multi-latent-attention`, `--q-lora-rank`, `--kv-lora-rank` (MLA)
- ✅ `--num-experts`, `--moe-router-topk`, `--moe-router-score-function`, `--moe-router-enable-expert-bias`, `--moe-router-bias-update-rate` (DeepSeek-V3 MoE)
- ❌ `--optimizer` only accepts `{adam, sgd, ademamix}` — **Muon is not yet upstreamed**. We need to port it (see §5).

## 4. Data — Apertus pipeline

Use `apertus-pretrain-data/` to reconstruct the Apertus mixture, then tokenize to Megatron `mmap` indexed format.

### 4a. Sources to reconstruct (verified in repo)
- `pipelines/fineweb-edu/` — English educational web (FineWeb-Edu)
- `pipelines/fineweb/` — English web
- `pipelines/fineweb-2/` — multilingual web (1800 langs, ~40% non-English in Apertus)
- `pipelines/dclm-edu/` — DCLM filtered edu
- `pipelines/finemath/` + `pipelines/megamath/` — math
- `examples/code_pipeline/` — code (StarCoder-derived, with quality classifier + tokenizer)
- `pipelines/gutenberg/`, `pipelines/europarl/`, `pipelines/paradocs/`, `pipelines/euroblocks/`, `pipelines/provenance-flan/` — books / parallel / instruction-style data (cooldown phase)

### 4b. Filters & formatters applied (from `src/data_pipeline_pretrain/pipeline/`)
- `filters/toxic_filter.py`, `filters/robots_filter.py`, `filters/code_quality_filter.py`, `filters/embeddings_filter.py`
- `formatters/pii_formatter.py` — PII redaction
- `annotators/xlmr_embedding_annotator.py` — XLM-R quality scores

### 4c. Tokenization
- `examples/tokenize_megatron/preprocess_megatron.py` produces `.bin/.idx` mmap files consumed by Megatron's `--data-path`.
- **Tokenizer choice:** start with `swiss-ai/Apertus-8B-2509` HF tokenizer (`--tokenizer-type HuggingFaceTokenizer --tokenizer-model swiss-ai/Apertus-8B-2509`) to match Apertus data exactly. If we want DeepSeek-V3 vocab semantics later, retokenize with `deepseek-ai/DeepSeek-V3` tokenizer — but we must retokenize the **whole** corpus.

### 4d. Curriculum (mirrors Apertus 8B's 5 phases, scaled)

| Phase | Token budget | Mix highlight |
|---|---|---|
| 1. Bulk web | ~4T | FineWeb-Edu + FineWeb-2 (multi) + StarCoder + FineMath + Gutenberg + small "poison" anti-memorization set |
| 2. (skip for small model — Apertus 8B also skipped) | — | — |
| 3. Higher-quality web | ~1T | adds full FineWeb-Edu and FineWeb 1.3.0 quality_33; reseed all datasets |
| 4. Math+code emphasis | ~0.4T | DCLM-Edu fine, MegaMath-web-pro, InfiWebMath |
| 5. **Cooldown** | ~0.2T | + clean Wikipedia, parallel data, FLAN, EuroBlocks, Stack v2 — slow LR decay |

Total target: **~5.6T tokens** (matches Moonlight-16B's 5.7T). Adjust down to ~3T if compute is tight; Chinchilla-optimal for 15B-A2.5B is ≪ 5T anyway, so 3T already covers compute-optimal training.

## 5. Optimizer — port Muon to swiss-ai/Megatron-LM

The Apertus fork uses ademamix; the model we want trains with Muon. Two paths:

**Path A (recommended): cherry-pick Moonshot's Muon PR.**
1. `git remote add moonshot https://github.com/MoonshotAI/Megatron-LM` (the fork that hosts PR #1428).
2. Cherry-pick the Muon commits into a local branch on top of `swiss-ai/Megatron-LM` `main`.
3. Add `'muon'` to the `--optimizer` choices in `arguments.py:1538`.
4. Resolve conflicts in `megatron/core/optimizer/__init__.py` (factory) and the distributed-optimizer wiring.

**Path B (fallback):** drop in Moonshot's reference single-process Muon from `MoonshotAI/Moonlight/examples/toy_train.py` and pair with PyTorch's `DistributedShampoo`-style `ZeRO-1` wrapper. Simpler but no tensor-parallel support, so it caps us at ~7B on a single node.

### 5a. Muon hyperparameters (from Moonlight 16B-A3B)
- **Apply to:** all 2-D matrix weights — attention proj (q, k, v, o), MLA up/down, MoE expert MLPs, dense FFN, router weight.
- **Use AdamW for:** embedding, LM head (untied), all norms (RMSNorm scale), MoE router bias, expert-bias counters.
- `momentum = 0.95`, Newton-Schulz steps `N=5` with `(a,b,c) = (3.4445, -4.7750, 2.0315)`.
- Update RMS scaling: `0.2 * sqrt(max(fan_in, fan_out))` so RMS matches AdamW's typical 0.2–0.4.
- `weight_decay = 0.1` (shared with AdamW group).
- Distributed impl: ZeRO-1 — gather full matrix on the DP group, run NS, scatter the orthogonalized update.

## 6. Training recipe

| Knob | Value | Source |
|---|---|---|
| Sequence length (stage 1) | 8192 | Moonlight / Apertus stage-1 |
| Global batch size | 1024 → 2048 (ramp at ~7B tokens) → 4096 (ramp at 200B tokens) | Apertus + Moonlight |
| Micro batch size | 4 | Apertus 8B |
| TP / PP / EP | TP=2, PP=1, EP=8 (for 64 routed experts) | Adjust to cluster |
| Precision | bf16 main, FP8 routed-expert GEMMs (TE), fp32 main grads | Apertus + V3 |
| LR (peak, Muon group) | 4.2e-4 | Moonlight |
| LR (peak, AdamW group) | same 4.2e-4, betas (0.9, 0.95), eps 1e-8 | Moonlight |
| LR schedule | **WSD**: 2k-step warmup → constant → 1-sqrt cooldown over the last ~10% of tokens | Apertus |
| Min LR | 4.2e-5 (10×) | Moonlight |
| Weight decay | 0.1 (both groups) | Moonlight + Apertus |
| Grad clip | 1.0 (Muon is robust; can lower to 0.5) | Moonlight |
| MoE aux-free bias update rate | 1e-3 (drop to 0 in cooldown) | Moonlight / V3 |
| MoE routed scaling factor | 2.446 | Moonlight |
| Goldfish loss (anti-memorization) | `--goldfish-loss --goldfish-k 50 --goldfish-h 50` | Apertus |
| Cross-doc attention reset | `--reset-position-ids --reset-attention-mask --eod-mask-loss` | Apertus |
| Total tokens | ~5.6T (or ~3T compute-optimal) | Moonlight / Chinchilla |
| Checkpoint cadence | every 2,000 steps, `torch_dist` async | Apertus |

## 7. Stretch: V4-only features (skip in v0.1, add in v0.2)

These are listed as later iterations, not blockers — we can ship v0.1 without them.

1. **DSA (DeepSeek Sparse Attention)** — token-wise compression + top-k indexer. V4-Pro's reported recipe interleaves CSA blocks (every m tokens, plus top-k sparse) with HCA blocks (every m'≫m). Wait for V4 reference code; otherwise prototype as a single CSA layer-type behind a flag and validate at 8K → 32K → 128K via the Apertus `long_context/` pipeline.
2. **Engram conditional memory** — hash-keyed static-knowledge table sized at 20–25% of sparse capacity. Defer until Moonshot/DeepSeek release a reference impl; risky to implement blind on a small model where the data slice that benefits is small.
3. **FP4 routed-expert weights with QAT** — wait for TE / Megatron support; FP8 already gives most of the win at this scale.
4. **MTP (multi-token prediction) head** — already in V3; cheap to add via `num_nextn_predict_layers=1`.

## 8. Compute budget (rough)

For 15B-A2.5B at 5.6T tokens, ~9.6e22 FLOPs (using `6 * activated * tokens`).
- ~256 H100s × 30 days at 40% MFU ≈ ~6.6e22 FLOPs → would need ~45 days, **or scale to ~512 GPUs**.
- For a feasibility run, train ~300B tokens (~3.5e21 FLOPs) on 64 H100s in ~7 days to validate the recipe before committing to the long run.

## 9. Milestones

1. **M1 — env + data (week 1):** clone `swiss-ai/Megatron-LM`, build NGC 25.05 container per `apertus-pretrain-code/container/Dockerfile`, run `pipelines/fineweb-edu/main.py` end-to-end on a small shard, tokenize with `preprocess_megatron.py`, sanity-check with `--mock-data` first then a 1B-token slice.
2. **M2 — arch (week 2):** instantiate the §2 config in Megatron via `--multi-latent-attention --num-experts 64 --moe-router-topk 6 --moe-shared-expert-intermediate-size 2816 --moe-router-enable-expert-bias --moe-router-score-function sigmoid --first-k-dense-replace 1 --kv-lora-rank 512 --qk-head-dim 128 --qk-pos-emb-head-dim 64 --v-head-dim 128`. Verify activated-param count == ~2.5B. Train 5B tokens with **AdamW** to baseline.
3. **M3 — Muon (week 3):** land the Muon port (§5 path A), verify loss curve matches the AdamW baseline within ~1% by 5B tokens then diverges in Muon's favor by 20B tokens (Moonlight result).
4. **M4 — feasibility run (weeks 4–5):** 300B tokens on phase-1 data, all 5 phases scripted but only phase 1 executed. Eval on MMLU, GSM8K, HumanEval, ARC-C, multilingual XNLI/XCOPA.
5. **M5 — full run (weeks 6–14):** all 5 phases, ~5.6T tokens, with cooldown.
6. **M6 — long context (week 15):** YaRN + the `apertus-pretrain-code/long_context/` recipe to go 8K → 16K → 32K → 64K.

## 10. Open questions for you

1. **Compute envelope** — how many GPUs, what type (H100/H200/MI300/B200), what wall-clock are we targeting? The recipe scales but the curriculum and total tokens should match.
2. **License posture** — Apertus filters `robots.txt` exclusions and PII for compliance (the whole point of the project). Do we keep that, or is this for an internal model where compliance is not the constraint?
3. **Tokenizer** — Apertus tokenizer (cleanly matches the data) vs. DeepSeek-V3 tokenizer (matches the reference architecture and lets us hot-start from V3 checkpoints). I recommend **Apertus**; flag if you'd rather we retokenize.
4. **Stretch features** — confirm we ship v0.1 with V3-arch + Muon and treat DSA/Engram as v0.2. Otherwise we are blocked on the V4 reference code release.

---

### Sources
- DeepSeek V4 Preview: <https://api-docs.deepseek.com/news/news260424>, <https://www.digitalapplied.com/blog/deepseek-v4-preview-launch-1m-context-efficiency>, <https://dasroot.net/posts/2026/04/deepseek-v4-hybrid-attention-massive-contexts/>
- Apertus pretrain code: <https://github.com/swiss-ai/pretrain-code>, data: <https://github.com/swiss-ai/pretrain-data>, tech report: <https://arxiv.org/abs/2509.14233>
- swiss-ai Megatron-LM: <https://github.com/swiss-ai/Megatron-LM>
- Muon / Moonlight: <https://arxiv.org/abs/2502.16982>, <https://github.com/MoonshotAI/Moonlight>, config: <https://huggingface.co/moonshotai/Moonlight-16B-A3B>
