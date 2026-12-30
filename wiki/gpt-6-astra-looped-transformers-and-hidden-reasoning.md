---
title: "GPT-6 Astra, Looped Transformers, and Hidden Reasoning"
type: summary
source: "raw/gpt-6-astra-looped-transformers-and-hidden-reasoning.md"
date_ingested: 2026-09-10
tags: [llm-architecture]
concepts: [looped-transformers, hidden-reasoning, test-time-compute]
entities: [openai, gpt-6-astra]
status: draft
related: [looped-transformers-qwen4-on-the-dgx-spark-and-the-open-weight-gap.md]
---

# GPT-6 Astra, Looped Transformers, and Hidden Reasoning -- Wiki

> Based on Sebastian Raschka's article (September 2026)
> Source: https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and

---

## Table of Contents

- [GPT-6 Astra Overview](#gpt-6-astra-overview)
- [Looped Transformers](#looped-transformers)
- [Flexible Loop Counts](#flexible-loop-counts)
- [Performance and Trade-offs](#performance-and-trade-offs)
- [Hidden Reasoning Traces](#hidden-reasoning-traces)
- [Recent Research](#recent-research)
- [Key Takeaways](#key-takeaways)
- [References](#references)

---

## GPT-6 Astra Overview

**GPT-6 Astra** is OpenAI's frontier model released in September 2026. It achieves state-of-the-art performance across math, coding, and computer use benchmarks, with particularly strong gains in graphical rendering and animation tasks.

### Benchmark Performance

| Benchmark | GPT-6 Astra | GPT-5.6 Sol | Notes |
|---|---|---|---|
| **ARC-AGI-3** | 99.9% | 7.8% | Logic puzzles and generalization |
| **Coding Agent Index v1.4** | Frontier | Strong | Blends multiple agentic coding tasks |
| **Intelligence Index v4.2** | Leading | Competitive | Blends diverse task types |

Astra's advantage is most pronounced in **computer use** — operating graphical user interfaces through mouse/keyboard actions. This capability is enabled by training on tens of thousands of Mac Minis and Mac Studios, where macOS serves as the environment for reinforcement learning with verifiable rewards (RLVR).

### Computer Use Training Pipeline

The training workflow follows this loop:

1. Prompt the model with a task (e.g., "open app xyz and do abc")
2. Provide screenshots of the macOS interface
3. LLM predicts mouse/keyboard actions (clicks, key presses, scrolling)
4. Execute actions on the Mac via the harness
5. Feed new screenshots of the updated environment
6. Repeat until task succeeds or fails
7. Use success/failure signals as RLVR training feedback

The model runs on NVIDIA GPUs (reportedly ~100,000 Grace Blackwell GPUs for Astra) and is fed via API to the Macs during training.

---

## Looped Transformers

**Looped transformers** (also called **recurrent depth**) reuse the same transformer blocks multiple times instead of adding more distinct blocks. This increases effective depth without proportionally increasing parameter count.

### Core Mechanism

In a standard transformer, each block has unique weights. In a looped transformer, intermediate representations pass through the same blocks multiple times, with weights shared across passes.

**Example: Nanbeige 4.2-3B**
- 22 transformer blocks applied twice = 44 block applications
- Only 22 distinct sets of transformer weights
- Embedding and output layers make up ~25% of total 3B parameters (reducible to 12.5% with weight sharing between them)

### Parameter and Compute Trade-offs

| Aspect | Standard Transformer (44 blocks) | Looped Transformer (22 blocks × 2 passes) |
|---|---|---|
| **Transformer-block parameters** | Full | ~50% reduction |
| **Memory for weights** | Higher | Lower (fewer distinct weights) |
| **Forward pass compute** | Same | Same (44 block applications) |
| **Backward pass** | 44 distinct parameter sets | 22 distinct parameter sets (but still through 44 applications) |
| **KV cache** | 44 separate caches needed | 44 separate caches needed (no savings) |

**Key insight:** Looping reduces parameter count but does not reduce compute or KV cache requirements. Each pass through a block produces different intermediate states, so KV cache entries must be kept separate for each application.

### Training Considerations

- Training looped architectures from scratch outperforms converting pre-trained transformers via upcycling
- Two passes provide the best efficiency trade-off; more passes yield diminishing returns with increased training instability
- KV cache sharing between passes halves cache size but degrades performance

---

## Flexible Loop Counts

Instead of fixed loop counts, some architectures adapt the number of passes per token.

### Universal Transformer (2018)

The original looped transformer concept applies the **same single transformer block** repeatedly (not a stack). Key features:

- **Adaptive halting:** A learned function outputs a halting probability at each position and step. Probabilities accumulate across loops; looping stops when the sum exceeds a threshold.
- **Per-token flexibility:** Different positions can undergo different numbers of loops (e.g., one token loops 2×, another loops 4×).
- **Maximum loop count:** Caps computation to prevent runaway loops.

### Nanbeige 4.2-3B vs Universal Transformer

| Feature | Nanbeige 4.2-3B | Universal Transformer |
|---|---|---|
| **Looping unit** | Stack of 22 blocks | Single block |
| **Loop count** | Fixed at 2 | Adaptive per token |
| **Halting mechanism** | None | Learned halting probability |
| **Max loops** | 2 | Configurable |

### Ouro (ByteDance)

**Ouro-Thinking 2.6B** applies a stack of 48 transformer blocks four times = 192 block applications with only 48 distinct weight sets. It uses a learned exit gate to assign probabilities to different exits, with a threshold on cumulative probability determining which pass supplies the output.

**Caveat:** The released Hugging Face implementation computes all configured passes before selecting output, effectively hard-coding 4 loops despite the adaptive mechanism.

### Mixture-of-Recursions (2025)

A more sophisticated approach using a **learned router** to decide per-token loop counts, similar to mixture-of-experts routing but for recursion depth.

**Two routing strategies:**

| Strategy | Mechanism |
|---|---|
| **Expert-choice routing** | Each recursion step selects which tokens to process; exited tokens are excluded from later steps |
| **Token-choice routing** | Router makes one decision at the start, assigning each token to a path with 1, 2, or 3 passes |

The router operates on token hidden representations, so the same word can receive different loop counts depending on context.

---

## Performance and Trade-offs

### Mixture-of-Recursions Results

At small model scales, standard transformers outperform looped variants. At larger scales, Mixture-of-Recursions catches up and often surpasses standard transformers, especially at lower training compute budgets.

**Key finding:** Looping improves model quality at fixed compute budgets, but only for sufficiently large models. Small models (e.g., 135M parameters) show the opposite trend.

### Relationship to RNNs

Looped transformers share conceptual similarity with **recurrent neural networks (RNNs)** — both reuse weights across iterations. The critical difference:

| Aspect | RNN | Looped Transformer |
|---|---|---|
| **Recurrence direction** | Across time steps (sequence) | Across depth (architecture) |
| **Information flow** | Hidden state carries forward token-by-token | Attention still passes information between tokens |
| **Processing** | One token at a time | All tokens processed in parallel per pass |

### Inference Cost of Extra Passes (Inkling 2 Mini, December 2026)

Thinking Machines released **Inkling 2 Mini Base**, an open pre-SFT/pre-RL checkpoint with 24 layers whose middle 12 (layers 7-18) run 3 times with shared weights, for 48 layer applications per token. It is 26.4B total / 5.4B active (3.4B for a single pass plus ~1.0B for each extra loop), 8 of 128 experts, ~20 GB in NVFP4/MXFP8, and fits on a single DGX Spark.

Timing with the variable-loop research checkpoint on a DGX Spark, vLLM 0.35.0, 4,096-token prompt, 128 generated tokens, batch 1, median of 5 runs:

| Passes | Throughput | ms/token | Marginal cost per extra pass |
|---|---|---|---|
| 1 | 68.0 tok/s | 14.7 | — |
| 2 | 48.6 tok/s | 20.6 | +5.9 ms |
| 3 | 37.8 tok/s | 26.4 | +5.8 ms |

The throughput drop looks non-linear (19.4 tok/s then 10.8 tok/s) but the marginal *time* per pass is constant, because tok/s is the reciprocal of per-token latency. Looping is therefore a linear per-token cost that can be traded at inference time — and 37.8 tok/s remains usable for a local model.

See [[looped-transformers-qwen4-on-the-dgx-spark-and-the-open-weight-gap|Looped Transformers, Qwen4 on the DGX Spark, and the Open Weight Gap]] for the full roundup context.

---

## Hidden Reasoning Traces

### The Claim

The Information reported that Astra uses recurrent depth to obscure reasoning traces (chains of thought). The concern: if computation happens inside looped blocks rather than in explicit reasoning tokens, the model's reasoning process becomes less interpretable.

### Analysis

**Reasoning models** generate intermediate text tokens (reasoning traces or chains of thought) before producing final answers. These traces serve as scratchpads, adding computation before the output. OpenAI has hidden most reasoning traces from users since o1.

**Does looping hide reasoning?** Not significantly, for several reasons:

1. **Shorter traces ≠ hidden traces:** Astra uses fewer output tokens than GPT-5.6 Sol at similar accuracy, but this likely reflects greater capability (fewer mistakes, less backtracking) rather than obscured reasoning.

2. **Historical precedent:** Within model families, larger models consistently use fewer tokens. GPT-5.6 Luna uses 80% more tokens than Sol at similar performance — this doesn't make Sol less interpretable, just more efficient.

3. **Internal vs external computation:** Looping provides more compute inside the architecture, potentially reducing the need for external reasoning tokens. But this is analogous to a skilled mathematician needing less scratch paper, not hiding their work.

4. **Faithfulness concerns:** Reasoning traces are not guaranteed to faithfully describe model internals regardless of architecture. The valid concern would be if looped transformers purposefully produce misleading traces, but there's no strong evidence this is happening.

### OpenAI's Response

Jakub Pachocki (OpenAI Chief Scientist) clarified:

> "The depth of the computation graph for our present frontier models, including Astra, is within a factor of two of GPT-4. OpenAI has worked to preserve and utilize chain-of-thought monitoring since our very first reasoning models. I do think it is fragile and unfortunately trending in a negative direction, for reasons not contingent on architecture changes."

Astra's system card notes reduced monitorability of reasoning traces (mostly shorter, less informative), but this doesn't establish looping as the root cause.

### Anthropic Model 7 (December 2026)

Anthropic's December 2026 Alignment Risk Update reports that Model 7 scores well above the trend of earlier models on no-chain-of-thought reasoning evaluations. Raschka's reading is cautious on two counts:

- **The curve alone does not identify a looped architecture.** Astra, known to be looped, produced a comparable jump; without knowing whether Model 7 reuses layers, no-CoT gains are consistent with several mechanisms.
- **No-CoT gains do not make CoT obsolete.** In separate evaluations Astra scores higher *with* CoT than without, so latent computation and explicit reasoning tokens are additive, not substitutes.

His forecast is that more architectures adopt looping in 2027 and that CoT survives but becomes more token-efficient.

---

## Recent Research

### Latent Reasoning (2025)

**Scaling up Test-Time Compute with Latent Reasoning** trains a 3.5B model on 800B tokens with a looped architecture:
- 2 initial blocks → 4 shared blocks (repeated) → 2 final blocks
- Shared stack receives both the previous loop's hidden state and the initial blocks' output (concatenated and projected)
- Loop count varied during training; at inference, fixed budgets (8, 32, 64 loops) or adaptive stopping based on KL-divergence between successive rounds

**Results:** HellaSwag performance levels off after ~8 loops; GSM8K and HumanEval benefit from more loops. Despite the "latent reasoning" title, the model can still generate textual chains of thought — looping just provides additional computation before each output token.

### Knowledge Retrieval vs Reasoning (June 2025)

**Beyond Parameters: Exploring Virtual Logic Depth** separates memorization from reasoning:

| Task | Effect of Looping |
|---|---|
| **Memorization** | No significant change when parameter count is fixed |
| **Multi-step reasoning** | Improves performance without adding parameters |

**Conclusion:** Looping increases computational capacity for reasoning but doesn't expand knowledge storage. Information retrieval doesn't benefit; multi-step problem-solving does.

### Depth Looping vs. Depth Stacking (Saunshi et al., ICLR 2025)

The cleanest test of whether looping adds anything beyond equivalent depth stacks a 12-layer transformer looped twice (24 block applications) against a regular 24-layer transformer of the same width at the same compute budget.

| Evaluation | 12-layer looped x2 | 24-layer standard |
|---|---|---|
| Math word problems | 34.3% | 29.3% |
| Reasoning primitives | 51.2% | 47.5% |
| Closed-book QA | Worse | Better |
| Validation perplexity | Worse | Better |

The looped model solved 5 more math problems per 100 while carrying half as many distinct parameter sets in its transformer blocks — and with *worse* validation perplexity. Perplexity and multi-step reasoning therefore respond differently to depth reuse: looping helps computation-heavy reasoning and hurts memorization-heavy retrieval.

### SMELT (September 2026)

**Scaling Laws for Compute-Matched MoE Looped Transformers** provides the fairest comparison yet by matching:
- Compute per token
- Total non-embedding parameters
- KV cache requirements

**Method:** Apply middle half of transformer blocks twice (similar to Nanbeige but sandwiched). Narrow hidden dimension to compensate for extra compute, then add MoE experts to recover parameter count. Adjust attention heads to keep KV cache comparable.

**Results:** At 54B non-embedding parameters, SMELT requires **6.8-18% less training compute** to reach the same validation loss. Looping provides genuine efficiency gains.

### Full-Bandwidth Transformer (August 2026)

Studies recurrence **across token positions** rather than depth:
- At each decoding step, combines previous token's final hidden state with new token's embedding via learned gate
- 1B base model produces shorter reasoning traces on MATH500 while maintaining accuracy
- Shortening effect disappears after instruction tuning

**Caveat:** Doesn't test whether increasing model size conventionally (more blocks) has similar effects on trace length.

---

## Key Takeaways

1. **GPT-6 Astra likely uses looped transformers**, but this is primarily an efficiency optimization, not a fundamental architectural shift. The real gains come from improved training recipes and data.

2. **Looped transformers reduce parameter count without reducing compute.** They're an alternative to making models bigger, trading memory for the same computational depth.

3. **KV cache is not reduced by looping.** Each pass through a shared block produces different intermediate states, requiring separate cache entries — same as a standard transformer with equivalent depth.

4. **Flexible loop counts (adaptive halting, routing) add sophistication** but the core insight remains: reuse weights to increase effective depth cheaply.

5. **Shorter reasoning traces are a side effect of capability, not obfuscation.** More capable models make fewer mistakes and need less scratchpad computation. This trend predates Astra and appears across model families.

6. **Looping improves reasoning but not memorization.** It increases computational capacity for multi-step problem-solving without expanding knowledge storage.

7. **At matched compute budgets, looped transformers win.** SMELT demonstrates 6.8-18% compute savings, confirming the efficiency hypothesis at scale.

8. **Computer use is the next frontier.** Astra's strength in graphical UI tasks, enabled by RLVR on macOS environments, points toward broader computer use capabilities in future models.

---

## Evolution

- **2026-09-10**: Initial extraction documenting GPT-6 Astra's looped transformer architecture and hidden reasoning. Established pattern: internal loops over same layer weights enable test-time compute scaling without visible reasoning tokens. Represents architectural evolution beyond standard feed-forward decoder stacks.
- **2026-12-28**: Added open-weight looped-transformer evidence from Raschka's December 2026 roundup. Inkling 2 Mini Base supplies the first clean measurement of marginal loop cost (~5.8-5.9 ms/token per extra pass on a DGX Spark, so looping is a linear decode-time cost). Saunshi et al. (ICLR 2025) separates depth reuse from depth stacking: 34.3% vs 29.3% on math word problems at equal compute with worse validation perplexity. Anthropic Model 7's no-CoT improvements are consistent with, but do not establish, a looped architecture, and Astra's with-vs-without-CoT gap shows looping does not replace chain of thought. Cross-linked to [[looped-transformers-qwen4-on-the-dgx-spark-and-the-open-weight-gap|Looped Transformers, Qwen4 on the DGX Spark, and the Open Weight Gap]].

---

## References

- GPT-6 Astra release blog: https://openai.com/index/gpt-6-astra/
- The Information report on Astra: https://www.theinformation.com/articles/secret-technique-behind-openais-astra-model-sparks-security-concerns
- Universal Transformers: https://arxiv.org/abs/1807.03819
- Nanbeige 4.2-3B: https://arxiv.org/abs/2607.22083
- Ouro (ByteDance): https://arxiv.org/abs/2510.25741
- Mixture-of-Recursions: https://arxiv.org/abs/2507.10524
- Latent Reasoning: https://arxiv.org/abs/2502.05171
- Beyond Parameters (Virtual Logic Depth): https://arxiv.org/abs/2506.18233
- SMELT: https://arxiv.org/abs/2609.01343
- Full-bandwidth transformer: https://arxiv.org/abs/2608.08888
- Saunshi et al., "Looped Transformers" (ICLR 2025): https://arxiv.org/pdf/2502.17416
- Thinking Machines, `Inkling-2-Mini-Base`: https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base
- Thinking Machines, variable-loop research checkpoint: https://huggingface.co/thinkingmachines/TML-d24-varloop-research
- Anthropic, December 2026 Alignment Risk Update: https://assets.claude.com/3199356bf2d4d9dcf89f3d15d1eea9c3e40e2d40.pdf
- Sebastian Raschka's LLM Architecture Gallery: https://www.sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/
- Artificial Analysis Intelligence Index: https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index
- ARC-AGI-3 benchmark: https://arcprize.org/arc-agi/3
- Build a Reasoning Model From Scratch (book): https://amzn.to/4aAKiFY
