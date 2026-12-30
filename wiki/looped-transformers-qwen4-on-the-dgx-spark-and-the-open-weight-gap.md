---
title: "Looped Transformers, Qwen4 on the DGX Spark, and the Open Weight Gap"
type: summary
source: "raw/looped-transformers-qwen4-on-the-dgx-spark-and-the-open-weight-gap.md"
date_ingested: 2026-12-28
tags: [llm-architecture, evaluation, training]
concepts: [looped-transformers, hybrid-attention, swa, gqa, moe, positional-encoding, rlvr, test-time-compute, reasoning-effort-control]
entities: [qwen, amazon-ergo, deepseek, deepseek-v41-flash, kimi-k3-1-pro, inkling-2-mini, gpt-6-astra, anthropic, mistral, meta-ai, google, openai]
status: draft
related: [gpt-6-astra-looped-transformers-and-hidden-reasoning.md, a-visual-guide-to-attention-variants-in-modern-llms.md, understanding-positional-embeddings-in-modern-llms.md, the-big-llm-architecture-comparison.md, deepseek-v41-flash-pushing-the-limits-of-kv-cache-compression.md, understanding-the-4-main-approaches-to-llm-evaluation-from-scratch.md, beyond-standard-llms.md]
---

# Looped Transformers, Qwen4 on the DGX Spark, and the Open Weight Gap -- Wiki

> Based on Sebastian Raschka's December 2026 research roundup (Ahead of AI, 19 Dec 2026)
> Source: https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4

---

## Table of Contents

- [Overview](#overview)
- [Open October: Ten Architecture Releases](#open-october-ten-architecture-releases)
- [The Ten Releases](#the-ten-releases)
- [The Shift from Full to Hybrid Attention](#the-shift-from-full-to-hybrid-attention)
- [The US-China Open-Weight Feedback Loop](#the-us-china-open-weight-feedback-loop)
- [Pre-Training Is (Still) Not Plateauing](#pre-training-is-still-not-plateauing)
- [Algorithmic Secrets and the Ladder](#algorithmic-secrets-and-the-ladder)
- [Amazon Ergo 1.1T](#amazon-ergo-11t)
- [Architecture](#architecture)
- [Size Ranking](#size-ranking)
- [How Far Behind Are Open-Weight Models?](#how-far-behind-are-open-weight-models)
- [Lag at Release](#lag-at-release)
- [Qwen4 on the DGX Spark](#qwen4-on-the-dgx-spark)
- [Architecture](#architecture-1)
- [Local Inference Benchmarks](#local-inference-benchmarks)
- [The N-Gram Table and Lazy Mode](#the-n-gram-table-and-lazy-mode)
- [What Post-Training Buys on the Loss Curve](#what-post-training-buys-on-the-loss-curve)
- [Learning to Code Alongside Agents](#learning-to-code-alongside-agents)
- [Looped Transformers: Inkling 2 Mini](#looped-transformers-inkling-2-mini)
- [Model Card](#model-card)
- [Cost of Extra Passes](#cost-of-extra-passes)
- [Looping vs. More Layers](#looping-vs-more-layers)
- [Reasoning Without Chain of Thought](#reasoning-without-chain-of-thought)
- [Europe in the Open-Weight Timeline](#europe-in-the-open-weight-timeline)
- [The LLM Memory Calculator](#the-llm-memory-calculator)
- [Kimi K3.1 Pro vs. DeepSeek V4.1 Flash](#kimi-k31-pro-vs-deepseek-v41-flash)
- [Intelligence vs. Cost](#intelligence-vs-cost)
- [The Harness Confound](#the-harness-confound)
- [Native Harness Comparison](#native-harness-comparison)
- [Evidence Trail](#evidence-trail)
- [Key Takeaways](#key-takeaways)
- [Evolution](#evolution)
- [References](#references)

---

## Overview

This is Raschka's first monthly roundup, collecting the shorter notes he posted between long-form *Ahead of AI* articles from 3 November to 16 December 2026. The notes are listed chronologically because several build on each other: the "Open October" architecture survey feeds the hybrid-attention trend analysis, the Ergo notes feed the open-weight lag measurement, and the lag measurement feeds the final Kimi-vs-DeepSeek comparison.

The through-line is that open-weight releases in late 2026 are (a) architecturally converging on hybrid attention with no full-attention layers, (b) measured against a proprietary frontier that stays roughly two to six months ahead, and (c) increasingly hard to rank, because benchmark index scores move by several points depending on the agent harness used. Looped transformers appear twice — as a released base model (Inkling 2 Mini) and as a hypothesis for closed models (Anthropic's Model 7).

For mechanism-level detail on looped transformers, see [[gpt-6-astra-looped-transformers-and-hidden-reasoning|GPT-6 Astra, Looped Transformers, and Hidden Reasoning]]. For the attention variants referenced throughout, see [[a-visual-guide-to-attention-variants-in-modern-llms|A Visual Guide to Attention Variants in Modern LLMs]].

---

## Open October: Ten Architecture Releases

Ten open-weight architecture releases landed in October 2026, prompting the label "Open October."

### The Ten Releases

| Model | Size (total / active) | Attention / sequence mix | Notable |
|---|---|---|---|
| Kolibri-1 | 78B | GQA + SWA | German release; deliberately classic design |
| Ling 3.1 Flash | 560B | Kimi Delta Attention | Hybrid sequence mixing |
| Muse Spark Open | 816B / 42B | GQA + SWA + LatentMoE | First major Meta open-weight release since Llama |
| Nemotron 3.5 Super VL | 120B / 12B | Mamba-2 layers + only 8 attention layers | LatentMoE; heavily state-space |
| Dory1.0 | 4B | Looped transformer | Small-scale looped design |
| Reflection Beam | 501B | GQA + SWA | Classic hybrid at large scale |
| Recursive Flint | 40B / 2.5B | GQA + SWA MoE | "Recursive" is the company name, not an architecture |
| MiniMax M3.1-Flash | 428B | MiniMax Sparse Attention | Vendor-proprietary sparse attention |
| LFM3 | 1.7B | Short convolutions + attention | Convolution-attention hybrid |
| Mistral Large 4 | 1T | MLA + sparse attention | Largest release of the batch |

The batch is dominated by two patterns: GQA + sliding-window hybrids, and attention variants with vendor-specific sparse selection (Ling's KDA, MiniMax's sparse attention, Mistral's MLA-plus-sparse). The only looped design is the tiny 4B Dory1.0. Raschka's per-model fact sheets live in his [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/).

Note: the source bullet for Ling 3.1 Flash conflates two entries, reading "Uses Kimi Delta Attention and the eighth uses gated Multi-head Latent Attention (MLA) inspired by DeepSeek." The eighth entry's own bullet credits MiniMax's sparse attention instead, so the roundup is ambiguous on where the gated-MLA attribution belongs (rated `low` confidence; see [Evidence Trail](#evidence-trail)).

---

## The Shift from Full to Hybrid Attention

Using the gallery's per-release attention classification, Raschka reports that full attention has essentially disappeared from new open-weight architectures:

| Period | Dominant pattern |
|---|---|
| 2025 | Many full-attention models; a shift toward "some full attention" hybrids begins |
| H1 2026 | "Some full attention" hybrids continue to grow |
| H2 2026 | Roughly 50/50 split between "some full attention" and **no full attention at all**; zero full-attention models |

The classification used for the chart:

| Category | Definition |
|---|---|
| **Full attention throughout** | Global MHA, GQA, dense MLA, or CCA in every layer |
| **Some full attention** | Full global attention mixed with sliding-window/chunked attention, Gated DeltaNet, KDA, Mamba-2, Lightning Attention, convolutions, or sparse attention |
| **No full attention** | Zero dense global layers |

Two distinct efficiency gains drive the trend:

1. **Less attention computation.** Sparse attention and similar schemes select tokens or blocks and run the expensive operation only over that subset. This does not prevent retrieval from distant positions — the selection is content-based, not a hard local window.
2. **Less memory for retained context.** Recurrent layers such as Gated DeltaNet maintain a fixed-size state, so memory stops growing with context. Compressing history hurts exact retrieval, which is why these layers are intermixed with sparse or full attention rather than used alone.

The practical implication is cheaper long contexts for long documents, large code bases, and agent loops that accumulate many tool calls. See [[a-visual-guide-to-attention-variants-in-modern-llms|A Visual Guide to Attention Variants in Modern LLMs]] for the individual mechanisms, and [[beyond-standard-llms|Beyond Standard LLMs]] for the linear-attention hybrid background.

---

## The US-China Open-Weight Feedback Loop

Raschka's argument: US open-weight models would not be as good without Chinese open-weight models, Chinese models would not be as good without US ones, and proprietary models would not be as good or as cheap without open weights. Competition, not geography, is doing the work.

The evidence is a shared-idea timeline. Ideas that crossed from Chinese labs to US models include:

| Idea | Origin | Later adoption |
|---|---|---|
| **RoPE** (Rotary Position Embedding) | RoFormer, Zhuiyi (2021) | Near-universal in modern LLMs |
| **GRPO** | DeepSeekMath (2024) | Used to train DeepSeek-R1; now standard for reasoning RL |
| **MLA** | DeepSeek-V2 (2024) | Kimi K2, GLM-5, Mistral Large 3/4, AMD Instella-MoE |

For the mechanics of these mechanisms, see [[understanding-positional-embeddings-in-modern-llms|Understanding Positional Embeddings in Modern LLMs]] and [[a-technical-tour-of-the-deepseek-models-from-v3-to-v32|A Technical Tour of the DeepSeek Models from V3 to V3.2]].

---

## Pre-Training Is (Still) Not Plateauing

Raschka treats OpenAI's publication of base-model log-perplexity over time as rare and valuable transparency, and reads it as confirmation that pre-training has not plateaued. His framing of the capability stack:

| Layer | What it contributes |
|---|---|
| **Pre-training** | Equips the model with knowledge |
| **Post-training (SFT + RLVR)** | Lets the model access that knowledge |
| **Harness** | Lets the model apply that knowledge |

The metric is next-token prediction, not task success. For a token the model assigns probability `p`, the loss is `-ln(p)`; averaging over target tokens gives cross-entropy, which is the log-perplexity plotted. Perplexity itself is `exp(loss)`. Raschka notes the continuing correlation between this "boring" pre-training metric and perceived real-world performance after post-training rounds, while wishing the plot had training FLOPs on the x-axis.

Pre-training work in 2026 is unglamorous — deciding how much code belongs in the training mix, for example — but he expects labs to keep funding it because some remaining gains live there.

See [[from-gpt-2-to-gpt-oss-analyzing-the-architectural-advances|From GPT-2 to gpt-oss]] for the architectural side of the same scaling story.

---

## Algorithmic Secrets and the Ladder

Dario Amodei's *We Must Pace the Frontier, Part 2* argues for protecting "algorithmic secrets" alongside model weights. Raschka is skeptical: Anthropic itself was built on the public Transformer architecture, scaling laws, and published training advances, and would the 2017 Transformer have qualified as an algorithmic secret?

His position is that protecting weights from theft is uncontroversial, but treating research ideas the same way is "pulling up the ladder." For contrast, he lists US labs that have shared weights — Google's Gemma, OpenAI's gpt-oss, xAI's Grok-1, Meta's Muse Spark Open — and the Chinese-origin ideas that US models absorbed (RoPE, GRPO, MLA, above).

The argument matters for the vault because it is a claim about how fast the open-weight gap closes: if labs stop publishing mechanisms, the observed two-to-six-month lag in [How Far Behind Are Open-Weight Models?](#how-far-behind-are-open-weight-models) would presumably widen.

---

## Amazon Ergo 1.1T

Amazon released a 1.1T-parameter open-weight model with little warning on 1 December 2026. Jeff Bezos's public framing — "Fine-tune it, modify it, and build it into your commercial products" — was read as a deliberate counterpoint to the "pacing the frontier" letter published days earlier.

### Architecture

| Property | Choice |
|---|---|
| Total / active parameters | 1.1T / 55B |
| Attention | SWA + GQA (classic combination) |
| Positional encoding | RoPE + NoPE hybrid |
| FFN / expert activation | Squared ReLU instead of SwiGLU |
| Comparison models | Nemotron 3 Nano 30B-A3B and Nemotron 3 Super 120B-A12B also use squared ReLU |

Raschka's assessment is that this is a conservative, proven design whose performance speaks for itself; the squared-ReLU expert activation is the main departure from the SwiGLU default. It also adds another data point to the growing RoPE/NoPE-hybrid group documented in [[understanding-positional-embeddings-in-modern-llms|Understanding Positional Embeddings in Modern LLMs]].

### Size Ranking

Ergo ranks fifth among open-weight models by total parameters and took the lead among US open-weight models on the Artificial Analysis Intelligence Index at launch, behind only Kimi K3.1 Pro overall.

| Rank | Model | Total / active |
|---|---|---|
| 1 | Kimi K3 | 2.8T / 104B |
| 2 | Kimi K3.1 Pro | 2.8T / 104B |
| 3 | DeepSeek V4-Pro | 1.6T / 49B |
| 4 | LongCat-2.5 | 1.6T / ~48B |
| 5 | Amazon Ergo | 1.1T / 55B |

Note the sparsity ratios: Ergo activates 55B of 1.1T (5%), while Kimi K3 activates 104B of 2.8T (3.7%) and DeepSeek V4-Pro 49B of 1.6T (3.1%).

---

## How Far Behind Are Open-Weight Models?

To compare models across time, Raschka uses the Artificial Analysis **Progress Index v1**, which holds evaluation content fixed while the main Intelligence Index changes between versions. The method: for each open-weight release, take the date its weights became public, look back to the first date a publicly available proprietary model matched or exceeded its score, and report the difference.

### Lag at Release

| Model | Lag at release (days) |
|---|---|
| Kimi K3.1 Pro | 64 (matched Claude Fable 5.1, released 1 Sep) |
| Llama 3.1 405B | 71 |
| Kimi K3 | 95 |
| DeepSeek-R1 | 130 |
| Amazon Ergo | 175 |

The spread is roughly two to six months. The chart, created on 3 December, puts the Chinese and US open-weight leaders about three months apart.

Two caveats from the article:

- **Lag grows while a model stays the leader.** Kimi K3.1 Pro's 64 days is the lag at its 4 November weights release; by 3 December the same comparison read 93 days (64 + 29), and by 16 December, 106 days (93 + 13), because no open-weight model had closed the gap.
- **Private models may be ahead of their public releases.** Labs like Anthropic and OpenAI are said to hold more capable internal models, so the measured lag is against the proprietary *release* frontier, not the proprietary *research* frontier.

That 106-day figure is the headline number carried into the Kimi-vs-DeepSeek comparison below. See [[understanding-the-4-main-approaches-to-llm-evaluation-from-scratch|Understanding the 4 Main Approaches to LLM Evaluation]] for how composite indices of this kind are constructed and what they hide.

---

## Qwen4 on the DGX Spark

Qwen4-35B-A3B was released on 3 December 2026, one day before Raschka's note.

### Architecture

| Property | Qwen3.6-35B-A3B | Qwen4-35B-A3B |
|---|---|---|
| Layers | 40 (unspecified mix) | 40 total: 30 Gated DeltaNet + 10 Qwen Sparse Attention |
| Heavy layers | Full gated attention | Qwen Sparse Attention (QSA) |
| N-gram table | None | 20B-parameter n-gram table |
| Nominal parameters | 35B | "35B" (about 55B including core model and embeddings) |
| Context | — | 40-layer hybrid, long-context oriented |

Qwen4 keeps Gated DeltaNet in 30 of 40 layers but replaces the periodic full gated-attention layers with **Qwen Sparse Attention (QSA)**. The same design appeared earlier in Qwen3.8-Flash-Next at 125B; Qwen4's contribution is bringing it to a compact 35B model.

The parameter label is misleading: the 20B n-gram table is counted outside the "35B," so the real footprint is about 55B once the core model and embeddings are included. (Raschka covered n-gram embeddings in Section 19 of his US/China open-weight article.)

### Local Inference Benchmarks

Measured on a DGX Spark with `llama.cpp`, 8K context, 4-bit `Q4_K_M` weights:

| Metric | Qwen4-35B-A3B | Qwen3.8-27B (dense) | Ratio |
|---|---|---|---|
| Token generation | ~55 tok/s | 11.5 tok/s | 4.8x faster |
| Prompt processing | — | — | 2.5x faster |
| Peak RAM | 32.5 GiB | 20.2 GiB | 1.6x |

Against its closest sibling at identical 4-bit settings, the memory cost of the n-gram table is stark: simply loading Qwen4 took about `12 GiB` more than Qwen3.6-35B-A3B (`32.0` vs `20.4` GiB), before any prompt was entered.

### The N-Gram Table and Lazy Mode

The 20B n-gram table accounts for most of the extra 12 GiB. Using `--lazy-mode on`, the table stays on the DGX Spark's SSD and rows load on demand:

| Setting | Peak RAM | Generation penalty |
|---|---|---|
| Lazy mode, 512-token prompt | 10.9 GiB at peak (≈11 GiB reclaimed) | ~5% slower |
| Lazy mode, 4,096-token prompt | 10.9 GiB at peak | ~3.5% slower |
| No lazy mode | ~32 GiB | baseline |

Protocol: 256 generated tokens per run, median over 6 warm runs. Raschka's conclusion is that Qwen4-35B-A3B could become his daily local model on the DGX Spark, with lazy mode as the default memory setting.

---

## What Post-Training Buys on the Loss Curve

Raschka plots OpenAI's base-model log-perplexity on held-out code against the Artificial Analysis Progress Index v1 scores of the *post-trained* releases. Axes are aligned to the GPT-3.5/GPT-4 slope, with the caveat that log-perplexity and index scores need not relate linearly.

The key observation: GPT-4o and o1-preview sit at almost identical base-model loss on held-out code, but o1-preview lands far higher on the index at the same x-coordinate. Since pre-training did not move, the gap is attributable to post-training (and its interaction with test-time compute).

Caveats and follow-ups:

- The index is on a rescaled log-odds scale, so a fixed index increase multiplies success odds uniformly across the scale.
- Raschka suspects pre-training progress still supplies the steep overall slope; post-training explains vertical offsets within a base-model generation.
- His suggested experiment: freeze the GPT-4o base model and apply every post-training method from Q2 2024 to today, to isolate how much of the slope is post-training.

---

## Learning to Code Alongside Agents

On whether learning to code is still worthwhile when agents write code, Raschka's two-pronged answer:

1. **Understand code and fundamentals** — to ask the right questions, develop taste, and steer the agent.
2. **Understand developing with agents** — to automate the tedious parts, move faster, and not get left behind.

This is a judgment call, not an empirical claim (rated `low` confidence in the [Evidence Trail](#evidence-trail)).

---

## Looped Transformers: Inkling 2 Mini

Thinking Machines released **Inkling 2 Mini Base**, a rare open base-model release (before SFT and RL) that happens to be a looped transformer. Base checkpoints are useful testbeds: researchers can check how much looping benefit already exists after pre-training versus what post-training adds.

### Model Card

| Property | Value |
|---|---|
| Layers | 24, with the middle 12 (layers 7-18) run 3 times, shared weights = 48 layer applications per token |
| MoE | 8 of 128 experts per token |
| Attention | Hybrid local/global |
| Parameters | 26.4B total, 5.4B active (3.4B single pass + ~1.0B per extra loop) |
| Checkpoint | ~20 GB in NVFP4/MXFP8; runs on a single DGX Spark |

The active-parameter split is the interesting part: each additional loop adds about 1.0B active parameters, so looping converts parameter budget into per-token compute.

### Cost of Extra Passes

Measured with Thinking Machines' variable-loop research checkpoint (`TML-d24-varloop-research`) on a DGX Spark, vLLM 0.35.0, 4,096-token prompt:

| Passes | Throughput | ms/token | Marginal cost per extra pass |
|---|---|---|---|
| 1 | 68.0 tok/s | 14.7 | — |
| 2 | 48.6 tok/s | 20.6 | +5.9 ms |
| 3 | 37.8 tok/s | 26.4 | +5.8 ms |

Protocol: 128 generated tokens per run, batch size 1, no speculative decoding, median of 5 runs. Throughput drops non-linearly (19.4 tok/s from pass 1 to 2, then 10.8 tok/s from 2 to 3) but the marginal *time* per pass is nearly constant — the apparent speedup curve flattens because tok/s is a reciprocal. At 37.8 tok/s, the model is still usable as a local LLM.

### Looping vs. More Layers

Raschka's central claim: looping does not inherently give more latent reasoning capacity than adding the equivalent number of layers. Both increase computation before the next token. The differences are parameter storage and the option to trade passes at inference time.

The evidence is Saunshi et al. (ICLR 2025), which compared a 12-layer transformer looped twice against a regular 24-layer transformer at the same compute budget:

| Evaluation | 12-layer looped x2 | 24-layer standard |
|---|---|---|
| Math word problems | 34.3% | 29.3% |
| Reasoning primitives | 51.2% | 47.5% |
| Closed-book QA | Worse | Better |
| Validation perplexity | Worse | Better |

The looped model solved 5 more math problems per 100 despite worse validation perplexity and half as many distinct parameter sets in its transformer blocks. This is the cleanest available evidence that perplexity and reasoning are not the same axis, and that depth-reuse can beat depth-stacking on multi-step tasks while losing on memorization-heavy ones.

For the full mechanism background — Universal Transformers, adaptive halting, Mixture-of-Recursions, Ouro, SMELT compute-matched results — see [[gpt-6-astra-looped-transformers-and-hidden-reasoning|GPT-6 Astra, Looped Transformers, and Hidden Reasoning]].

---

## Reasoning Without Chain of Thought

Anthropic's December 2026 Alignment Risk Update reports that **Model 7** scores well above the trend of earlier models on no-chain-of-thought evaluations. Two of Raschka's observations:

- **The chart alone is not proof of a looped architecture.** Astra, known to be looped, produced a similar-looking jump months earlier. Without knowing whether Model 7 reuses layers, the gain is consistent with several explanations.
- **No-CoT gains do not make CoT obsolete.** In separate evaluations, GPT-6 Astra scores higher with CoT than without it, so latent computation and explicit reasoning tokens are additive rather than substitutes.

His forecast: more architectures will adopt looping designs in 2027, CoT will remain important but become more token-efficient. This is a prediction, not a measured result (rated `low` confidence).

---

## Europe in the Open-Weight Timeline

Raschka's US/China heritage chart, extended to Europe, is lopsided: ideas flow *into* Europe easily and *out* of it rarely. Of the many Europe-to-US transfers he could find only two:

| Idea | Origin | Downstream use |
|---|---|---|
| **RMSNorm** | Biao Zhang and Rico Sennrich, Edinburgh/Zurich (2019) | Replaced LayerNorm in the original LLaMA (2023) and became the modern default |
| **DeltaNet** | Schlag, Irie, Schmidhuber, IDSIA (2021) — delta rule applied to linear attention | Gated DeltaNet (Yang et al., 2024) added a Mamba-2 decay gate; Qwen3-Next uses it in 36 of its 48 layers |

The reverse direction is far richer: Mistral 7B, for instance, combines GQA from Google and RoPE from the RoFormer team. Raschka explicitly asks readers for a third Europe-to-US example, which remains an open request at time of writing.

---

## The LLM Memory Calculator

Raschka refreshed the memory calculator in his gallery; it is one of the most-visited pages. Selecting a model now shows its architecture diagram alongside the memory estimate for a given token budget, batch size, weight precision, and KV precision. Useful for answering the recurring "what hardware do I need for model X" question, and the natural companion to the Qwen4 DGX Spark measurements above.

---

## Kimi K3.1 Pro vs. DeepSeek V4.1 Flash

As of 16 December 2026, Kimi K3.1 Pro led open-weight models on the Artificial Analysis Intelligence Index while DeepSeek V4.1 Flash 1214 was much cheaper per task. The best open-weight model was **106 days behind** the proprietary frontier.

### Intelligence vs. Cost

| Metric | DeepSeek V4.1 Flash 1214 | Kimi K3.1 Pro | Ratio |
|---|---|---|---|
| Intelligence Index v5.0.2 | 40.6 | 46.6 | +6.0 for Kimi |
| API cost per task | $0.86 | $3.68 | 4.3x cheaper for DeepSeek |
| Output tokens per task | 208k | 72k | 2.9x more for DeepSeek |
| Coding Agent Index v2.1 (native harness) | 48.99 | 48.64 | +0.35 for DeepSeek |
| Coding-agent API cost per task | $0.43 | $2.94 | 6.8x cheaper for DeepSeek |

Two facts worth separating:

- **DeepSeek's 32.4 → 40.6 jump (1017 → 1214) came with no architecture change.** It is a post-training and data result, consistent with the loss-curve argument above.
- **DeepSeek generates almost 3x the output tokens and still costs under a quarter as much.** Token efficiency and price efficiency point in opposite directions here; the cheaper model is the chattier one.

Architecturally, DeepSeek V4.1 Flash moved back to an encoder-decoder setup in September 2026, while Kimi K3.1 Pro stays decoder-only. DeepSeek reports training V4.1 Flash on both NVIDIA GPUs and Huawei Ascend 950DT chips, with its open-source `DeepInfer` engine running on both — Raschka wonders how much the Ascend hardware shaped the encoder-decoder choice. See [[deepseek-v41-flash-pushing-the-limits-of-kv-cache-compression|DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression]] for the Causal Encoder-Decoder mechanism.

### The Harness Confound

Within hours of publishing the chart, readers argued DeepSeek's 40.64 was too low. The cause: two of the nine benchmarks — **Terminal-Bench 4.1** (10% weight) and **Terminal-Bench-Science** (15% weight) — run under `mini-swe-agent`, a minimal harness that feeds raw shell output back into the context.

Without **context compaction**, repeated long Python tracebacks fill the window. Artificial Analysis reported that about **41% of DeepSeek's Terminal-Bench-Science attempts hit the 1-million-token limit** and were counted as failures, against a measured success rate of about 30%. DeepSeek itself reported 46.5% on the same benchmark using Claude Code, which compacts context.

Index arithmetic (unrounded AA scores, all other benchmarks held fixed):

| Adjustment | Weight x delta | New index score |
|---|---|---|
| AA baseline | — | 40.64 |
| Swap in DeepSeek's own Terminal-Bench-Science (46.5% vs 30.48%) | 0.15 x 16.02 = +2.40 | 43.05 |
| Also swap Terminal-Bench 4.1 (61.1% vs 53.03%) | 0.10 x 8.07 = +0.81 | 43.85 |
| Also swap FrontierCode-AA 2.0 (29.49% vs 28.40%) | 0.15 x 1.09 = +0.16 | ~44.01 |
| Credit *every* context-exhausted TBS attempt as a success | 0.15 x 41 = +6.15 | ~46.8 |

The upper-bound row shows why the +6.15 figure is not a real correction: making room for a sixth test run does not mean the same `KeyError` disappears, so the score would not reach 46.8. Raschka presents 43.85 as an estimate, explicitly not an upper bound, since context exhaustion may also have hit the other seven benchmarks.

The methodological point generalizes: **a composite index's score is a property of (model, harness) pairs, not of the model alone.** Two models separated by six index points can be separated by less than a harness choice's worth of error. See [[understanding-the-4-main-approaches-to-llm-evaluation-from-scratch|Understanding the 4 Main Approaches to LLM Evaluation]] for where agentic benchmarks fit in the broader taxonomy.

### Native Harness Comparison

Artificial Analysis also publishes a **Coding Agent Index v2.1** that evaluates each model in its own vendor harness — DeepSeek Harness (DSH, which compacts context, and where no run hit the token limit) and Kimi Code CLI. It weights three benchmarks equally:

| Benchmark | DeepSeek (DSH) | Kimi (Code CLI) |
|---|---|---|
| SWE-Atlas-QnA-AA | 63% | 57% |
| FrontierCode-AA 2.0 | 29% | 22% |
| Terminal-Bench 4.1 | 54% | 67% |
| **Composite** | **48.99** | **48.64** |

DeepSeek leads by 6 and 7 points on the first two; Kimi makes up all 13 on Terminal-Bench 4.1. For context, the same index places Claude Fable 5.2 at 58.47 and GPT-6.3 Astra at 55.29, so both open-weight leaders remain several points behind the proprietary frontier on agentic coding.

One structural caveat: the Coding Agent Index **excludes Terminal-Bench-Science** — precisely the benchmark where DeepSeek's harness deficit was largest. A per-benchmark view and a composite view can therefore disagree about which model is better, and both are defensible.

---

## Evidence Trail

| Claim | Source artifact | Metric / benchmark | Confidence |
|---|---|---|---|
| Ten open-weight architecture releases in October 2026; nine of ten use a hybrid or non-full attention scheme | Roundup, "Open October" note (3 Nov); gallery fact sheets | Architecture classification | high (fact sheets are per-model) |
| Zero full-attention models in H2 2026 releases; ~50/50 split between "some" and "no" full attention | Roundup, "From Full to Hybrid Attention" (10 Nov), Figure 2 | Gallery share of releases | medium (curated gallery, not peer-reviewed) |
| Ling 3.1 Flash vs. MiniMax M3.1-Flash attention attribution is ambiguous in the source | Roundup, "Open October" bullets 2 and 8 | Textual discrepancy | low (source ambiguity, unresolved) |
| GPT-4o and o1-preview have near-identical base-model log-perplexity on held-out code, but o1-preview scores much higher on the Progress Index | Roundup, "Post-training From OpenAI's Loss Curve" (8 Dec), Figures 11-12; OpenAI *Perplexity and Intelligence* | Log-perplexity; AA Progress Index v1 | medium (author's alignment of two sources; axes nonlinearly related) |
| Amazon Ergo: 1.1T total / 55B active, SWA + GQA, RoPE + NoPE hybrid, squared ReLU, 5th largest open-weight model at launch | Roundup, "Amazon Ergo 1.1T" (2 Dec), Figure 6 | Size ranking; AA Intelligence Index at launch | high (model card + public leaderboard) |
| Open-weight lag at release: 64 days (Kimi K3.1 Pro) to 175 days (Amazon Ergo); 106 days as of 16 Dec | Roundup, "How Far Behind" (3 Dec) and "Kimi vs. DeepSeek" (16 Dec) | AA Progress Index v1 (fixed evaluation set) | medium (single index; private models may be ahead of releases) |
| Qwen4-35B-A3B: ~55 tok/s vs 11.5 tok/s for dense Qwen3.8-27B at 8K ctx, `Q4_K_M`; 4.8x faster; 2.5x faster prompt processing; 32.5 vs 20.2 GiB peak RAM | Roundup, "Good morning, Qwen4" (4 Dec), Figures 8-9 | DGX Spark + `llama.cpp` throughput and peak RAM | medium (single machine, single quant, author's own runs) |
| N-gram table adds ~12 GiB at load (32.0 vs 20.4 GiB); lazy mode reclaims 10.9 GiB peak at 5% (512-token) and 3.5% (4,096-token) slowdown | Roundup, Qwen4 note, Figure 10 | Peak RAM; generation throughput, median of 6 warm runs | medium (same as above) |
| Inkling 2 Mini: 24 layers, middle 12 run 3x (48 applications), 26.4B total / 5.4B active, 8 of 128 experts, ~20 GB NVFP4/MXFP8 | Roundup, "Inkling 2 Mini" (11 Dec); model card | Model card | high (vendor model card) |
| Extra loop pass costs ~5.8-5.9 ms/token (68.0 → 48.6 → 37.8 tok/s at 1/2/3 passes, 4,096-token prompt, vLLM 0.35.0) | Roundup, "Timing the extra passes" (12 Dec) | DGX Spark decode throughput, median of 5 runs, batch 1 | medium (single machine, variable-loop research checkpoint) |
| 12-layer looped x2 solves 34.3% vs 29.3% of math word problems against 24-layer standard at equal compute, despite worse validation perplexity | Saunshi et al., ICLR 2025, Table 3 (as reported in roundup) | Math word problems; reasoning primitives; closed-book QA | medium (peer-reviewed, but one study and one table) |
| DeepSeek V4.1 Flash: 40.6 index at $0.86/task and 208k output tokens; Kimi K3.1 Pro: 46.6 at $3.68 and 72k tokens | Roundup, "Kimi vs. DeepSeek" (16 Dec), Figure 21 | AA Intelligence Index v5.0.2; cost per task | high (published leaderboard values) |
| ~41% of DeepSeek's Terminal-Bench-Science attempts hit the 1M-token limit and counted as failures; 30% measured success vs 46.5% in DeepSeek's own harness | Roundup, update (17 Dec); AA public statement | Terminal-Bench-Science under `mini-swe-agent` | high (AA-published measurement) |
| Harness swaps move DeepSeek's index from 40.64 to ~43.9 (43.85 with TBS + TB4.1; ~44.01 adding FrontierCode); full context credit would give ~46.8, an overestimate | Roundup, update (17 Dec), Figure 23 | Index-weight arithmetic (0.15, 0.10, 0.15) | medium (arithmetic on published weights; assumes independence) |
| Coding Agent Index v2.1 in native harnesses: DeepSeek 48.99 vs Kimi 48.64; Claude Fable 5.2 58.47; GPT-6.3 Astra 55.29 | Roundup, update (17 Dec), Figures 24-25 | AA Coding Agent Index v2.1 (equal weights, three benchmarks) | high (published leaderboard values) |
| DeepSeek V4.1 Flash 1017 → 1214 improved 32.4 → 40.6 with no architecture change | Roundup, "Kimi vs. DeepSeek", Figure 21 | AA Intelligence Index v5.0.2 | high (published leaderboard values) |
| Looping designs will spread in 2027 and CoT will become more token-efficient | Roundup, "Reasoning without CoT" (11 Dec) | Author forecast | low (prediction) |
| Learning to code alongside agents is still worthwhile | Roundup, "Learning to code" (9 Dec) | Author judgment | low (opinion) |

---

## Key Takeaways

1. **Looping converts parameters into per-token time at a nearly constant marginal cost.** Inkling 2 Mini's second and third passes each cost ~5.8-5.9 ms/token on a DGX Spark; the apparent flattening of the throughput curve is just the reciprocal of a linear time cost. You pay at decode for what you saved in weights.

2. **Depth reuse can beat depth stacking on reasoning while losing on perplexity.** Saunshi's 12-layer looped model solved 34.3% vs 29.3% of math word problems against a 24-layer model at equal compute, with worse validation perplexity. Perplexity and multi-step reasoning are different axes — the same lesson the post-training loss-curve plot teaches at a larger scale.

3. **Qwen4 is the most practical local-model result in the roundup.** 4.8x the generation throughput of a dense 27B at 8K context, paid for by ~12 GiB of n-gram-table RAM that `--lazy-mode on` recovers at a 3.5-5% speed cost. Hybrid attention plus a disk-backed n-gram table is a genuinely new local-serving recipe.

4. **Full attention is effectively gone from new open-weight releases.** By H2 2026 the gallery shows no full-attention models, split evenly between "some full attention" hybrids and stacks with zero dense global layers. Long-context and agentic workloads, not benchmark scores, are driving it.

5. **The open-weight gap is two to six months at release, and it grows while a model stays on top.** Kimi K3.1 Pro's lag went 64 → 93 → 106 days between its release and 16 December purely because no open-weight model closed the distance.

6. **Composite index scores are harness-dependent by roughly three index points, which is larger than most headline deltas.** DeepSeek's 40.6 becomes ~43.9 when its own harness scores are substituted, and the 6-point gap to Kimi is not symmetric across indices: DeepSeek actually leads on the native-harness Coding Agent Index. Treat single-index rankings as (model, harness) measurements.

7. **Pre-training is not plateauing, but its contribution is off the benchmark chart.** Base-model loss sets the ceiling; post-training and the harness determine how much of that ceiling shows up in scores. The GPT-4o vs. o1-preview vertical gap at identical base loss is the cleanest demonstration.

8. **Looping does not kill chain of thought; they are additive.** Astra scores higher with CoT than without, and no-CoT gains from looped architectures (Inkling-style, or Model 7 if it is looped) stack on top of explicit reasoning rather than replacing it.

---

## Evolution

- **2026-12-28**: Initial extraction of Raschka's December 2026 roundup. Documented the ten "Open October" releases; the gallery-level shift to zero full-attention models in H2 2026; the US-China idea-exchange argument and the "algorithmic secrets" critique; Amazon Ergo's 1.1T squared-ReLU SWA+GQA design; the AA Progress Index lag methodology (64-175 days at release, 106 days as of 16 Dec); Qwen4's QSA hybrid and DGX Spark numbers including n-gram lazy mode; the post-training loss-curve argument; Inkling 2 Mini's looped base model with per-pass timing and the Saunshi et al. depth-reuse results; the no-CoT Model 7 / Astra comparison; Europe's two-document contribution to modern LLM design (RMSNorm, DeltaNet); and the harness/compaction confound in the Kimi-vs-DeepSeek comparison (40.64 → ~43.9 index points, Coding Agent Index 48.99 vs 48.64).

---

## References

- Raschka, "Looped Transformers, Qwen4 on the DGX Spark, and the Open-Weight Gap" (Dec 2026): https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4
- Raschka, "Open October LLM Architecture Roundup": https://sebastianraschka.com/blog/2026/open-october-llm-architecture-releases.html
- Raschka, "From Full to Hybrid Attention in LLMs": https://sebastianraschka.com/blog/2026/full-to-hybrid-attention.html
- Raschka, "The US-China Open-Weight Feedback Loop": https://sebastianraschka.com/blog/2026/us-china-open-weight-feedback-loop.html
- Raschka, "How US and Chinese LLMs Build on Each Other": https://magazine.sebastianraschka.com/p/how-us-and-chinese-llms-build-on
- Raschka, "Pre-training is (still) not plateauing": https://sebastianraschka.com/blog/2026/pretraining-is-still-not-plateauing.html
- Raschka, "Pacing the Frontier or Pulling Up the Ladder?": https://sebastianraschka.com/blog/2026/algorithmic-secrets-in-llm-research.html
- Raschka, "Amazon Ergo 1.1T Architecture Notes": https://sebastianraschka.com/blog/2026/amazon-ergo-1-1t-architecture-notes.html
- Raschka, "How Far Behind Are Open-Weight Models?": https://sebastianraschka.com/blog/2026/how-far-behind-are-open-weight-models.html
- Raschka, "Good morning, Qwen4!": https://sebastianraschka.com/blog/2026/good-morning-qwen4.html
- Raschka, "What Can We Learn About Post-training From OpenAI's Loss Curve?": https://sebastianraschka.com/blog/2026/openai-pretraining-loss-vs-benchmark-scores.html
- Raschka, "Learning to Code With Agents": https://sebastianraschka.com/blog/2026/learning-to-code-with-agents.html
- Raschka, "Inkling 2 Mini Base, a Looped Transformer": https://sebastianraschka.com/blog/2026/inkling-2-mini-base-looped-transformer.html
- Raschka, "Anthropic's Model 7 in context": https://sebastianraschka.com/blog/2026/gpt-competition-math-without-chain-of-thought.html
- Raschka, "Where Does Europe Fit Into the Open-Weight LLM Timeline?": https://sebastianraschka.com/blog/2026/open-weight-llms-mistral-llama-qwen.html
- Raschka, "Kimi Wins on Intelligence, DeepSeek on Efficiency": https://sebastianraschka.com/blog/2026/kimi-k3-1-pro-vs-deepseek-v4-1-flash.html
- OpenAI, "Perplexity and Intelligence": https://openai.com/index/perplexity-and-intelligence/
- Dario Amodei, "We Must Pace the Frontier, Part 2": https://darioamodei.com/post/we-must-pace-the-frontier-part-2
- Anthropic, December 2026 Alignment Risk Update: https://assets.claude.com/3199356bf2d4d9dcf89f3d15d1eea9c3e40e2d40.pdf
- Saunshi et al., "Looped Transformers" (ICLR 2025): https://arxiv.org/pdf/2502.17416
- Thinking Machines, `Inkling-2-Mini-Base`: https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base
- Thinking Machines, variable-loop research checkpoint: https://huggingface.co/thinkingmachines/TML-d24-varloop-research
- DeepSeek-V4.1-Flash model card (Terminal-Bench scores): https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- Artificial Analysis Progress Index: https://artificialanalysis.ai/evaluations/artificial-analysis-progress-index
- Artificial Analysis Intelligence Index: https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index
- Artificial Analysis Coding Agent Index: https://artificialanalysis.ai/agents/coding-agents
- LLM Architecture Gallery: https://sebastianraschka.com/llm-architecture-gallery/
- LLM Memory Calculator: https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/
- RoFormer (RoPE): https://arxiv.org/abs/2104.09864
- DeepSeekMath (GRPO): https://arxiv.org/abs/2402.03300
- DeepSeek-V2 (MLA): https://arxiv.org/abs/2405.04434
- Zhang and Sennrich (RMSNorm): https://arxiv.org/abs/1910.07467
- Schlag, Irie, Schmidhuber (DeltaNet): https://proceedings.mlr.press/v139/schlag21a.html
- Yang et al. (Gated DeltaNet): https://arxiv.org/abs/2412.06464
