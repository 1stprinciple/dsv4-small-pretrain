# dsv4-small-pretrain

Pretraining a sub-16B DeepSeek-V4-style MoE model on the Apertus dataset, using the Apertus / swiss-ai Megatron-LM training stack with the Muon optimizer.

See [`PLAN.md`](./PLAN.md) for the full recipe, sizing, data curriculum, and milestones.

## Quick start

```bash
git clone --recurse-submodules https://github.com/1stprinciple/dsv4-small-pretrain.git
# or, if you already cloned without --recurse-submodules:
./scripts/setup.sh
# then edit scripts/submit_dsv4_small.sh DATAROOT/MEGATRON_LM_DIR and sbatch it
```

## Vendored repos (git submodules)

- [`swiss-ai/Megatron-LM`](https://github.com/swiss-ai/Megatron-LM) — training framework (DeepSeek-V3 MLA + MoE supported; Muon to be ported in)
- [`swiss-ai/pretrain-code`](https://github.com/swiss-ai/pretrain-code) — reference Apertus 8B/70B launch scripts
- [`swiss-ai/pretrain-data`](https://github.com/swiss-ai/pretrain-data) — data reconstruction pipelines
- [`MoonshotAI/Moonlight`](https://github.com/MoonshotAI/Moonlight) — Muon optimizer source (16B-A3B reference)
- [`swiss-ai/apertus-tech-report`](https://github.com/swiss-ai/apertus-tech-report) — arXiv 2509.14233

## Status

v0.1 — planning + scaffolding. See `PLAN.md` §9 for milestones.
