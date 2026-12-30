---
title: "Understanding Positional Embeddings in Modern LLMs"
type: summary
source: "raw/understanding-positional-embeddings-in-modern-llms.md"
date_ingested: 2026-11-19
tags: [llm-architecture, attention, positional-encoding]
concepts: [positional-encoding, rope, partial-rope, nope, sinusoidal-encoding, absolute-position-embeddings, attention]
entities: [gpt-2, minimax-m3, smollm3, inkling, xlstm, llama, qwen, t5]
status: draft
related: [the-big-llm-architecture-comparison.md, from-gpt-2-to-gpt-oss-analyzing-the-architectural-advances.md, a-visual-guide-to-attention-variants-in-modern-llms.md, beyond-standard-llms.md, looped-transformers-qwen4-on-the-dgx-spark-and-the-open-weight-gap.md]
---

# Understanding Positional Embeddings in Modern LLMs -- Wiki

> Based on Sebastian Raschka's article (Nov 2026)
> Source: https://magazine.sebastianraschka.com/p/understanding-positional-embeddings

---

## Table of Contents

- [Overview](#overview)
- [Where Position Information Enters an LLM](#where-position-information-enters-an-llm)
- [Why Positional Information Is Needed](#why-positional-information-is-needed)
- [Absolute Positional Methods](#absolute-positional-methods)
- [Learned Absolute Position Embeddings (GPT-2)](#learned-absolute-position-embeddings-gpt-2)
- [Fixed Sinusoidal Encodings (Original Transformer)](#fixed-sinusoidal-encodings-original-transformer)
- [Learned vs. Fixed Comparison](#learned-vs-fixed-comparison)
- [RoPE: Rotary Position Embedding](#rope-rotary-position-embedding)
- [Applying Rotations Inside Attention](#applying-rotations-inside-attention)
- [Rotating One Feature Pair](#rotating-one-feature-pair)
- [Relative Offsets and Attention Scores](#relative-offsets-and-attention-scores)
- [Rotation Frequencies](#rotation-frequencies)
- [Feature-Pairing Conventions](#feature-pairing-conventions)
- [PyTorch Implementation Notes](#pytorch-implementation-notes)
- [Positional Choices in Modern Architectures](#positional-choices-in-modern-architectures)
- [Partial RoPE](#partial-rope)
- [NoPE Layers](#nope-layers)
- [Learned Relative Position Bias](#learned-relative-position-bias)
- [2025 to 2026 Gallery Trends](#2025-to-2026-gallery-trends)
- [Method Comparison](#method-comparison)
- [Evidence Trail](#evidence-trail)
- [Key Takeaways](#key-takeaways)
- [Evolution](#evolution)
- [References](#references)

---

## Overview

This article explains how LLMs encode token position information, progressing from the two classic absolute methods (GPT-2's learned position table and the original transformer's fixed sinusoids) to the relative method that dominates modern open-weight models: **Rotary Position Embedding (RoPE)**. It includes a worked numerical example, a compact PyTorch implementation, and a survey of how 2026 architectures modify or omit RoPE.

For broader architecture context, see [[the-big-llm-architecture-comparison|The Big LLM Architecture Comparison]] and [[from-gpt-2-to-gpt-oss-analyzing-the-architectural-advances|From GPT-2 to gpt-oss]]. This page focuses on the positional mechanism itself, which those pages cover only briefly.

---

## Where Position Information Enters an LLM

An LLM pipeline maps text to token IDs, looks up token embeddings, passes them through transformer blocks, and projects to next-token logits. Position information can enter at two distinct points:

| Injection point | Method | Example |
|---|---|---|
| Before the first transformer block | Position vector added element-wise to token embeddings | GPT-2, original Transformer |
| Inside each attention block | Queries and keys rotated by position-dependent angles | RoPE (MiniMax-M3, LLaMA lineage) |

GPT-2's positional embedding layer has the same output width as the token embedding layer so the two vectors can be summed. MiniMax-M3, by contrast, adds no position vector at input and injects position only inside attention via RoPE. (Side note from the article: MiniMax-M3's first 3 of 60 feedforward layers are dense rather than MoE.)

### Why Positional Information Is Needed

With a toy vocabulary, "The red fox jumps over the gray fox" and "The gray fox jumps over the red fox" tokenize identically per word, and both occurrences of "fox" receive the same token embedding (ID 2). Without positional handling, swapping words produces identical embeddings and identical attention scores.

A causal mask supplies *implicit* order: position 5 can attend to positions 0-5 while position 2 can attend to 0-2. This is enough to distinguish some sentences, but it does not distinguish a one-position gap from a ten-position gap. Explicit positional methods supply that distance signal. The idea that the causal mask alone may suffice is revisited under [NoPE](#nope-layers).

---

## Absolute Positional Methods

Both classic methods add a position vector to the token embedding before the first transformer block:

`h_m = E_token(x_m) + P_m`

where `m` is the position index, `E_token` the embedding lookup, `P_m` the position vector, and `h_m` the modified input to the first block. Absolute methods derive `P_m` from the token's own absolute position.

### Learned Absolute Position Embeddings (GPT-2)

GPT-2 learns a table `pos_emb = nn.Embedding(context_length, emb_dim)` trained alongside all other weights. The two "fox" tokens start with identical token embeddings but receive different position vectors `P_2` and `P_7`, so their query, key, and value projections differ from the first block onward.

The design's critical limitation is context-length coupling:

- The original GPT-2 has `1,024` learned position vectors, so inputs are capped at 1,024 tokens.
- The table must be sized before training and extended (expensively) to grow the context.
- For GPT-2 Medium at 1,024 positions, positional embedding weights are `0.30%` of total parameters. At a modern `100k` context, they would exceed `22%` -- economically untenable.

GPT-2 initializes token embeddings with standard deviation `0.02` and position embeddings with `0.01`, keeping both roughly on the same scale.

### Fixed Sinusoidal Encodings (Original Transformer)

The 2017 "Attention Is All You Need" transformer uses the same additive mechanism but computes fixed position vectors from sine and cosine functions, and scales token embeddings first:

`h_m = sqrt(d_model) * E_token(x_m) + P_m`

The scaling factor is not explained in the paper; the article's interpretation is that it puts token and sinusoidal vectors on comparable magnitudes at initialization so position does not dominate the sum. The original small model used `d_model = 512`; the larger model used `1,024`.

Each position vector is built from feature pairs:

```text
P_(m, 2i) = sin( m / 10000^(2i/d_model) )
P_(m, 2i+1) = cos( m / 10000^(2i/d_model) )
```

For an 8-feature vector there are 4 pairs with frequencies `1`, `0.1`, `0.01`, and `0.001` radians per position. At position 2, the first pair is `(sin 2, cos 2) ≈ (0.909, -0.416)` and the second `(sin 0.2, cos 0.2) ≈ (0.199, 0.980)`.

Sinusoidal encodings remain **absolute** because each vector is computed from absolute position `m`, but they have a useful structural property: a fixed offset `k` corresponds to a fixed rotation within each sine/cosine pair, so `PE_(pos+k)` is a linear function of `PE_pos`. The authors hypothesized this would help attention learn "three tokens earlier"-style relationships. The functions are fixed (not trained) and can be evaluated beyond the training length, though generalization is not guaranteed. This rotation property is the direct conceptual ancestor of RoPE.

### Learned vs. Fixed Comparison

| Property | Learned absolute (GPT-2) | Fixed sinusoidal (original Transformer) |
|---|---|---|
| Position vector source | Trained embedding table | Fixed sine/cosine formula |
| Parameters | `context_length x d_model` | None |
| Context extension | Requires resizing and retraining | Can extrapolate formula, but unseen positions may degrade |
| Relative-offset structure | None explicitly | Fixed rotation per offset within each pair |
| Injection point | Added to input embeddings | Added to input embeddings |
| Used by | GPT-2 | Original 2017 Transformer |

---

## RoPE: Rotary Position Embedding

RoPE (Su et al., RoFormer, 2021) encodes **relative** position directly in the attention computation. Instead of adding a position vector at the input, it rotates each query and key vector by an angle proportional to the token's position. Value vectors are not rotated. Architectures using RoPE therefore have no explicit position vector alongside the token embedding; the position signal is injected inside attention.

Compared with the sinusoidal method, the shared-rotation property moves from the *input position vectors* to the *query and key vectors inside attention*. This is what makes attention scores depend on relative offset rather than absolute position.

### Applying Rotations Inside Attention

- Query, key, and value vectors are split into heads.
- Within each query and key head, features are grouped into pairs.
- Pair `i` in a head with dimension `d` gets its own frequency `θ_i`.
- The query pair at position `m` and key pair at position `n` use the same frequency, rotated by `mθ_i` and `nθ_i` respectively.
- The rotated query/key vectors produce attention scores in the usual way; softmax weights mix the unrotated values.

For a pair `(a, b)` at position `m`:

```text
a' = a cos(mθ) - b sin(mθ)
b' = a sin(mθ) + b cos(mθ)
```

For the key at position `n`, substitute `nθ`. The transformation preserves vector length -- only the angle changes.

### Rotating One Feature Pair

Worked example from the article: head features `[1, 2, 3, 4, 5, 6, 7, 8]`, split-half pairing gives `(1,5)`, `(2,6)`, `(3,7)`, `(4,8)`. Using the first pair `(1, 5)` in both query and key and a toy frequency of `20°` per position:

| Token | Position | Rotation angle | Rotated pair |
|---|---|---|---|
| Key ("fox") | `n = 2` | `40°` | `(-2.448, 4.473)` |
| Query ("the") | `m = 5` | `100°` | `(-5.098, 0.117)` |

Both rotated vectors retain length `sqrt(26)`. The dot product is `26 × cos(60°) = 13`, because the two vectors started in the same direction and ended 60° apart.

### Relative Offsets and Attention Scores

Moving the key from position 2 to position 3 (keeping features fixed) changes its rotation from 40° to 60°. The query still rotates 100°, the angle between the pair shrinks to 40°, and the dot product becomes `26 × cos(40°) ≈ 19.92`. Position therefore modulates attention scores even with identical feature values.

Shifting *both* tokens by the same amount leaves the score unchanged:

```text
nθ - mθ = (n - m)θ
```

Adding a 100-token system prompt moves positions 2 and 5 to 102 and 105; both vectors gain the *same* additional rotation, so the relative angle is preserved and the pair's dot product stays 13 (holding the pre-rotation vectors fixed; in a real model, a new prefix changes what tokens attend to, which can change those vectors). This is the defining property of RoPE as a relative method.

In matrix form, all pair rotations for one head can be written as a block-diagonal rotation matrix: `q' = R_m q`.

### Rotation Frequencies

Standard full RoPE assigns one frequency per feature pair:

```text
θ_i = b^(-2i/d)
```

- `d` = head dimension (must be even).
- `i` = pair index, `0` to `d/2 - 1`.
- `b` = base hyperparameter controlling frequency spacing.
- RoFormer uses `b = 10,000`, reusing the transformer's frequency formula with head dimension in place of `d_model`.

With `d = 8` and `b = 10,000`, the four frequencies are `[1, 0.1, 0.01, 0.001]` radians per position. Low-index pairs rotate quickly (fine-grained local position); high-index pairs rotate slowly (coarse long-range position) -- the same multi-scale design as sinusoidal encodings.

### Feature-Pairing Conventions

| Convention | Pairing of `[1..8]` | Used by |
|---|---|---|
| **Split-half** | First half with second half: `(1,5)`, `(2,6)`, `(3,7)`, `(4,8)` | Most modern implementations (including Raschka's Qwen3 implementation) |
| **Interleaved** | Adjacent features: `(1,2)`, `(3,4)`, `(5,6)`, `(7,8)` | Original RoFormer paper, original LLaMA v1 implementation |

The two layouts are mathematically equivalent up to feature order. Permuting `[1,2,3,4,5,6,7,8]` to `[1,5,2,6,3,7,4,8]` makes split-half pairs adjacent; applying the same permutation to queries and keys yields identical dot products. Split-half is now preferred because all pairs can be rotated at once with element-wise sine/cosine operations.

---

## PyTorch Implementation Notes

The article's minimal implementation has two functions:

1. **`rope_params(head_dim, positions, base=10_000)`** computes `inv_freq = base ** (-indices / head_dim)` for `indices = [0, 2, 4, ...]`, multiplies by each position, and returns cosine and sine tables of shape `(num_positions, head_dim/2)`.
2. **`rope_split_half(x, cos, sin)`** chunks the last dimension into two halves and returns `[first * cos - second * sin, first * sin + second * cos]`, concatenated back into original feature order.

Operational details:

- For `1,024` positions and head dimension `128`, the tables have shape `(1024, 64)` -- one column per feature pair.
- Tables have no batch or head dimension; the same tables broadcast across batch and all heads. Pair 0 at position 2 uses the same angle in every head, but each head rotates its own feature values.
- The same tables are reused across queries, keys, and heads, so they are computed once per model up to the maximum context length. They are cheap enough that storing them on disk is unnecessary.
- In causal attention, only `q` and `k` pass through RoPE; `v` does not. Scores are `q_rot @ k_rot^T / sqrt(d)`, future positions are masked to `-inf`, softmax is applied, and the context is `weights @ v`.
- Asserting that `rope_params(positions)` and `rope_params(positions + 3)` produce identical score matrices is a direct numerical check of relative-offset invariance.

The interleaved implementation selects even/odd features (`x[..., 0::2]`, `x[..., 1::2]`), applies the same equations, interleaves the outputs, and matches split-half after the permutation `[0, 4, 1, 5, 2, 6, 3, 7]`.

For a complete model, the article points to Raschka's end-to-end Qwen3 from-scratch implementation.

---

## Positional Choices in Modern Architectures

Full RoPE rotates **every** feature pair in **every** query and key head of **every** attention layer. Recent architectures increasingly deviate from that baseline in three ways: rotate fewer features (partial RoPE), skip RoPE in some layers (NoPE layers), or add a learned bias to attention scores (relative position bias). A fourth pattern, NoPE everywhere, appears only in recurrent hybrids.

### Partial RoPE

Partial RoPE rotates only a subset of each head's features and leaves the rest unchanged. MiniMax-M3 uses `64` rotary dimensions inside each `128`-dimensional head: 32 rotated pairs and 64 unrotated dimensions.

The motivation is memory for the precomputed cosine/sine tables. Halving the rotated dimension halves table width:

| Table format | Savings at 1M-token context (MiniMax-M3) |
|---|---|
| BF16 | `0.134 GB` (`128 MiB`) |
| NVFP4 (including block scales) | `0.038 GB` (`36 MiB`) |

The KV cache still stores the full key and value vectors, so partial RoPE does **not** shrink KV cache memory. Unrotated features in later layers can still carry position information inherited from earlier blocks.

Accuracy: the *Fractional Rotation, Full Potential?* paper (arXiv `2603.11611`) trained 1B-8B models and found that rotating roughly `10%` of each head's features often matched full RoPE on training loss and benchmark accuracy, though full RoPE won on some evaluations. The article's judgment: partial RoPE is "hardly worth it" given the modest savings and possible quality cost.

For cross-page context on which models use partial RoPE, see [[the-big-llm-architecture-comparison|The Big LLM Architecture Comparison]] (MiniMax-M1/M2 at 50%, Gemma 4 at 25%, Qwen3-Next, MiniMax-M2) and [[a-visual-guide-to-attention-variants-in-modern-llms|A Visual Guide to Attention Variants in Modern LLMs]].

### NoPE Layers

**NoPE** means *no explicit positional encoding* -- the term comes from *The Impact of Positional Encoding on Length Generalization in Transformers* (arXiv `2305.19466`). The causal mask already limits each query to itself and earlier tokens, which is an implicit position signal.

The paper's toy argument: suppose one value feature is `1` at "The" and `0` elsewhere. With uniform attention over the visible prefix, the output at position `p` is `1/(prefix length)`. At "fox" (position 2) the feature is `1/3`; at "jumps" (position 3) it is `1/4`. A later layer can read this as an implicit position signal.

Empirical results from the NoPE paper:

- A `107M`-parameter decoder-only model trained on copying, sorting, and addition ranked **first overall across ten tasks** on length generalization, ahead of RoPE, when tested beyond training lengths.
- A separate `1.3B`-parameter code model also handled contexts beyond its training length, but next-token prediction quality degraded at the longest lengths tested.

In practice, full NoPE is rare in softmax-attention models. The common pattern is **NoPE in some layers**:

- **SmolLM3** (`3B`): applies RoPE in three of every four layers across its `36` transformer blocks. The authors report this improved long-context performance.
- Later NoPE layers still receive inputs from earlier RoPE layers, so their queries and keys retain some position information.

Related cross-page examples: Kimi Linear uses NoPE in MLA layers, and Trinity Large uses NoPE in global layers (see [[the-big-llm-architecture-comparison|The Big LLM Architecture Comparison]] and [[beyond-standard-llms|Beyond Standard LLMs]]).

**Amazon Ergo (1.1T, December 2026)** is the largest recent addition to the RoPE + NoPE hybrid group. Its otherwise conservative design (sliding-window attention plus GQA, squared ReLU in the FFN/MoE experts) makes the mixed RoPE/NoPE choice stand out as a deliberate long-context decision at trillion-parameter scale. See [[looped-transformers-qwen4-on-the-dgx-spark-and-the-open-weight-gap|Looped Transformers, Qwen4 on the DGX Spark, and the Open Weight Gap]].

### Learned Relative Position Bias

Instead of rotating vectors, this method adds a learned scalar bias to each scaled query-key dot product before softmax. The bias depends on the query token's hidden state and the distance (number of positions back) to the key.

- **Inkling** (Thinking Machines; `975B`) uses a learned relative position bias in both sliding-window and global attention layers.
- **T5** (Google, 2019) used a simpler version of the same idea.

Position information is kept out of the query and key vectors entirely: the signal acts directly on the pre-softmax scores, conditioned on the learned relationship between key distance and the query's hidden state.

### 2025 to 2026 Gallery Trends

The article groups entries in Raschka's LLM Architecture Gallery by release date and compares 2025 releases with 2026 entries (each gallery card counts once, so multiple variants of an architecture each contribute):

| Trend | 2025 | 2026 |
|---|---|---|
| RoPE in every softmax attention layer | Most common | Still most common, but share fell through 2026 |
| Mixed RoPE + NoPE layers | Small group | Growing, but groups remain small |
| Partial RoPE among RoPE-using models | Minority | Majority in both 2026 groups |
| NoPE only | Recurrent hybrids | Recurrent hybrids only |
| Other | xLSTM 7B (no softmax attention) | Inkling (learned relative bias) |

Caveats: the trend data is a snapshot of one maintained gallery, not a benchmark study, and the mixed RoPE/NoPE groups are still small enough that the direction is uncertain.

### Method Comparison

| Method | Position signal | Injection point | Cost / limitation | Representative models |
|---|---|---|---|---|
| Learned absolute | Absolute | Added to input embeddings | Table tied to max context; can dominate parameter count | GPT-2 |
| Fixed sinusoidal | Absolute (with rotation structure) | Added to input embeddings | Fixed; extrapolation unverified | Original Transformer (2017) |
| Full RoPE | Relative | Rotates all Q/K feature pairs inside attention | Full cos/sin tables | LLaMA lineage; most open-weight LLMs |
| Partial RoPE | Relative | Rotates subset of Q/K features | Small table savings; KV cache unchanged | MiniMax-M3 (`64/128`), MiniMax-M2, Qwen3-Next, Gemma 4 (`25%`) |
| NoPE layers | Implicit (causal mask) | None | Relies on earlier layers for position | SmolLM3 (every 4th layer), Kimi Linear (MLA), Trinity Large (global) |
| Learned relative bias | Relative | Added to attention scores before softmax | Learned bias parameters | Inkling, T5 (simpler) |
| NoPE only | Implicit (causal mask) | None | Only viable in recurrent/hybrid stacks per gallery | Recurrent hybrids |

Model attributions for partial RoPE and NoPE layers beyond this article (MiniMax-M1/M2, Gemma 4, Qwen3-Next, Kimi Linear, Trinity Large) are drawn from [[the-big-llm-architecture-comparison|The Big LLM Architecture Comparison]] and [[beyond-standard-llms|Beyond Standard LLMs]].

---

## Evidence Trail

| Claim | Source artifact | Metric / benchmark | Confidence |
|---|---|---|---|
| GPT-2 Medium positional weights are `0.30%` of parameters at 1,024 positions; would exceed `22%` at `100k` | Article Section 2.1 (arithmetic from GPT-2 configs) | Parameter share | high (derived from published configs) |
| Sinusoidal encoding's fixed offset equals a fixed rotation per pair | *Attention Is All You Need* quote + worked example | Algebraic identity | high |
| RoPE dot product for pair `(1,5)` falls from 26 to 13 at 60° offset; `19.92` at 40° | Article Section 3.3-3.4 (Figures 17-20) | Worked numerical example | high |
| Shifting both positions preserves scores | Article Section 5.2 code assertion; Section 3.5 | `torch.testing.assert_close` | high |
| Partial RoPE saves `0.134 GB` (BF16) or `0.038 GB` (NVFP4) at 1M context | Article Section 6.1, MiniMax-M3 config | Table memory | high (arithmetic from config) |
| Rotating ~`10%` of features often matches full RoPE | *Fractional Rotation, Full Potential?* (arXiv `2603.11611`), `1B`-`8B` models | Training loss + benchmark accuracy | medium (single paper) |
| NoPE ranks first on length generalization across 10 tasks | NoPE paper (arXiv `2305.19466`), `107M` model | Copying/sorting/addition length generalization | medium (small scale; single study) |
| NoPE at `1.3B` degrades at the longest contexts | NoPE paper, `1.3B` code model | Next-token prediction | medium |
| SmolLM3's 1-in-4 NoPE pattern improves long context | SmolLM3 model blog (author claim) | Long-context evaluations, unreported detail | low-medium (vendor claim) |
| Gallery share of RoPE-everywhere declined from 2025 to 2026 | Author's LLM Architecture Gallery counts (Figure 35) | Share of gallery entries | medium (curated, not peer-reviewed) |
| Amazon Ergo (1.1T) uses a RoPE + NoPE hybrid at trillion-parameter scale | Raschka, "Amazon Ergo 1.1T Architecture Notes" (2 Dec 2026) | Architecture fact sheet | high (published model architecture) |

---

## Key Takeaways

1. **Position information is not strictly necessary, but distance information is.** A causal mask already encodes order implicitly, which is why NoPE can work at all; explicit encodings add distance and let attention reason about gaps.

2. **Absolute position tables do not scale.** GPT-2's learned table is `0.30%` of GPT-2 Medium's weights at 1,024 positions but would exceed `22%` at `100k`, which is the economic argument behind relative methods.

3. **Sinusoidal encodings are the conceptual bridge to RoPE.** Their fixed-rotation-per-offset property is exactly what RoPE moves from input position vectors into the query/key vectors inside attention.

4. **RoPE's core invariant is relative.** The query-key dot product depends on `(n - m)θ`, so shifting both tokens equally leaves attention scores unchanged -- verified numerically in the article's PyTorch code.

5. **Implementation conventions differ only by permutation.** Split-half (modern default) and interleaved (original RoFormer/LLaMA v1) are equivalent once feature order is aligned; the split-half layout makes vectorized rotation trivial.

6. **RoPE remains dominant in 2026 but is no longer universal.** Full RoPE in every softmax layer is still the most common gallery choice, yet its share is falling; partial RoPE is now the majority among RoPE users, and NoPE layers keep spreading.

7. **Partial RoPE buys little.** Halving rotated dimensions saves only `0.134 GB` of BF16 tables at a 1M context, does not shrink the KV cache, and the Fractional Rotation paper finds near-parity with full RoPE rather than an improvement -- the author judges it "hardly worth it."

8. **Watch learned relative position bias.** Inkling revives a T5-style idea (hidden-state-conditioned bias added to attention scores). The author expects RoPE to remain dominant through 2027, with Inkling-like designs as the most likely challenger.

---

## Evolution

- **2026-11-19**: Initial extraction. Documented the full positional-encoding lineage (learned absolute, fixed sinusoidal, RoPE, partial RoPE, NoPE, learned relative bias), the relative-offset invariance proof, a PyTorch implementation walkthrough, and 2025-2026 gallery trends showing RoPE's share declining while partial RoPE and mixed RoPE/NoPE designs grow.
- **2026-12-28**: Added Amazon Ergo (1.1T) as the largest recent RoPE + NoPE hybrid, confirming the mixed design reached trillion-parameter scale in December 2026.

---

## References

- Raschka, "Understanding Positional Embeddings in Modern LLMs" (Nov 2026): https://magazine.sebastianraschka.com/p/understanding-positional-embeddings
- Vaswani et al., "Attention Is All You Need" (2017): https://arxiv.org/abs/1706.03762
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021): https://arxiv.org/abs/2104.09864
- "The Impact of Positional Encoding on Length Generalization in Transformers" (NoPE, 2023): https://arxiv.org/abs/2305.19466
- "Fractional Rotation, Full Potential?" (2026): https://arxiv.org/abs/2603.11611
- GPT-2 implementation: https://github.com/openai/gpt-2/blob/master/src/model.py
- GPT-2 XL config: https://huggingface.co/openai-community/gpt2-xl/blob/main/config.json
- MiniMax-M3 config: https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json
- SmolLM3 architecture and training details: https://huggingface.co/blog/smollm3#architecture-and-training-details
- Inkling announcement: https://thinkingmachines.ai/news/introducing-inkling/#architecture
- T5: https://arxiv.org/abs/1910.10683
- LLaMA (original implementation): https://github.com/meta-llama/llama/blob/llama_v1/llama/model.py
- Qwen3 from-scratch implementation (Raschka): https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/11_qwen3/standalone-qwen3.ipynb
- LLM Architecture Gallery: https://sebastianraschka.com/llm-architecture-gallery/
- Self-attention walkthrough: https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention
- Tokenizer materials (BPE from scratch): https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02/05_bpe-from-scratch
