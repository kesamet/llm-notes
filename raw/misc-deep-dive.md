# How looped transformers are reshaping local AI
In recent months, looped transformers have started to become a key component of local AI models. Standard transformer-based language models get smarter as you add more layers to them. But extra layers come at higher GPU memory costs.

Looped transformers pass each token through their middle layers multiple times to add more computational depth without adding more parameters. Models like Thinking Machines' Inkling 2 Mini and Nvidia's Dory 1.0 4B show the power of looped transformers on coding and agentic tasks.

But we’re also seeing the emergence of custom-made looped transformers. For example, FermiSense recently retrofitted Google's Gemma 4 31B into a looped transformer to customize it for special tasks without relying on large cloud-based models.

For local AI applications, looped transformers are becoming a practical foundation that engineers can build on.

How looped transformers trade compute for memory

In a standard language model, each token passes exactly once through every transformer block before the next token is predicted. Each block has its own set of weights hosted in GPU memory.

In contrast, a looped transformer has a stack of middle layers through which the token runs multiple passes. This structure reduces the memory required for the model’s weights. But the math operations remain the same and each pass repeats the matrix multiplications of the looped layers.

Consumer devices and single-GPU servers are usually memory bound, so trading extra compute for a smaller memory footprint is an advantageous tradeoff.

Thinking Machines' Inkling 2 Mini is a mixture-of-experts (MoE) model that uses the looped transformer architecture. It comes with a 1-million-token context window and image input, and it shows what a looped transformer achieves at laptop scale:

Architecture: Inkling Mini 2 has 24 decoder layers split into four blocks of six. The first and last six-layer blocks run once, while the middle 12 layers are looped three times. This gives each token 48 layer executions.
Parameters: Inkling Mini 2 has 26.4B total parameters. Each token activates 3.4B unique parameters (5.4B if you consider the loop-counted parameters). The model fits in roughly 20 GB, small enough for 32 GB Apple Silicon Macs and NVIDIA DGX Spark servers.
Efficiency: Inkling 2 Mini scores 20 on the Artificial Analysis Intelligence Index, matching the dense Qwen3.8 27B while being roughly 6x cheaper and 4x faster than the latter.
Another example is Nvidia’s Dory 1.0 4B, a looped transformer that supports inference-time flexibility. Dory requires just 3.2 GB of VRAM, small enough to fit on edge devices.

Dory has an 8-layer input block, a 20-layer shared recurrent block, and an 8-layer output block. Interestingly, instead of settings a fixed loop count, Dory allows developers to set 1, 2, or 4 loops at inference time, allowing for 36 to 96 layers of execution:

Coding and agent gains: On SWE-bench Verified, Dory scores 50.3% at one loop. At four loops, it scores 61.8%, surpassing Gemma 4 26B-A4B (57.4%) and matching Qwen3.5-9B (61%).
Shorter outputs: By increasing loop counts, Dory solves tasks with fewer tokens by letting the extra work take place inside internal layer states (no everyone is a fan of this though).
Retrofitting dense models for private workflows

Most engineering teams don’t have the resources to pretrain a looped transformer from scratch. AI lab FermiSense recently demonstrated an alternative. They converted a dense open-weight model into a looped transformer for a specific task.

FermiSense wanted a model that could run inside each customer's own IT environment to meet security rules and keep sensitive information private. Frontier cloud APIs were off the table, and an off-the-shelf local model fell short on the task's reasoning demands.

FermiSense modified the open-source Gemma 4 31B by borrowing the post-training technique used by Inkling 2 Mini. They trained the middle layers for looping using On-Policy Self-Distillation (OPSD).

In standard distillation, a larger model acts as a teacher and a smaller one as the student. In OPSD, a frozen version of the student model also acts as its own teacher, using extra information such as the ground-truth answers. The student generates its own responses and tunes the parameters of the looped layers to align with the correct teacher responses.

FermiSense tested two looped variants on a medical-device tender compliance task: a narrow loop repeating 12 middle layers and a wide loop repeating 24 layers. Both trained via OPSD on a small dataset of 61 products in just a few hours on a single GPU.

On their unseen tasks, both models peaked at three loops: the narrow loop reached 84.7% accuracy and the wide loop hit 85.9%, beating the base Gemma 4 (83.1%) by 2.8 percentage points while also reducing errors to a sixth of the baseline.

Trade-offs of looped transformers

Looped transformers solve specific bottlenecks, so they require deliberate architecture choices rather than blind drop-in adoption. The benchmarks results of Inkling 2 Mini and Dory 1.0 4B show four engineering constraints to plan around:

Reasoning vs knowledge: Adding loops to a model improves coding, tool calling, and instruction following. However, factual recall doesn’t change. Thinking harder in internal layers cannot retrieve facts missing from the weights.
Less visible reasoning: Because looped models perform more work inside hidden activations instead of producing chain-of-thought (CoT) tokens, developers have less visibility into the model’s reasoning process.
KV cache management: LLMs use key-value (KV) cache to store previous token states so they do not recompute the full conversation on every step. Standard caching saves separate entries for every loop pass, making memory grow linearly with loop count. Dory has an optional “last_loop” mode that only keeps the last loop values, keeping KV memory flat with a minimal accuracy penalty.
New runtime paths: Looped execution requires explicit inference-engine support. Native implementations already exist across vLLM, SGLang, Ollama, and llama.cpp.
Despite these caveats, looping provides AI applications a new lever to control costs and accuracy. Getting stronger reasoning out of local hardware setups no longer depends solely on waiting for the next generation of GPUs.

---

# Three new efficiency playbooks for AI agents running on local LLMs
If you want to run a coding agent locally, the underlying model will need enough memory to inspect and modify a repository and iterate until it passes the tests. Until recently, compressing models broke multi-step reasoning and tool use, making them limited beyond single-turn tasks.

We now have recent Qwen-based models that tackle that bottleneck from different angles: NariQ, Ternary Bonsai 2.5 27B, and Edge0-145B. NariQ and Bonsai 2.5 compress a dense 27B model, while Edge0 is a restructured variant of the larger mixture-of-experts model.

These models offer new strategies for pushing the efficiency-accuracy frontier. For engineering teams, these methods cut memory bandwidth, hardware cost, and latency per solved task on both laptops and servers.

Why agents broke the old quantization playbook

Quantization uses smaller-precision primitives to store a model's weights to reduce the memory footprint. At around 4 bits, coding agents hold up. For example, the NVFP4 version of Qwen3.8-27B stays within 1.6 points of full 16-bit precision (BF16) on Terminal-Bench and matches it on DeepSWE.

Below 4 bits, the models start to fail on long-horizon tasks. For example, a 3-bit quantization of Qwen3.8-27B stays within one point of BF16 on AIME math (96.9% vs. 97.7%) but the precision drops significantly on the DeepSWE benchmark.

This drop is caused by compounding error. A DeepSWE task averages 150 tool calls over 50 minutes with a median context of 92,000 tokens. Small token-level mistakes accumulate across turns into bad tool calls, repetitive loops, and derailed fixes.

NariQ: pushing pure post-training quantization to its limit

Nari Labs' NariQ pushes the limits of pure post-training quantization (PTQ) on Qwen3.8-27B. Standard PTQ calibrates on short web text and grades itself on perplexity score, which misses agent behavior.

NariQ makes two changes to the PTQ pipeline:

Agent-aware calibration: Rather than calibrating on web text, NariQ runs on BF16 coding-agent traces. It keeps the error objective strictly to model-written tokens to prevent tool outputs from drowning out the calibration signal. NariQ also mixes coding traces with general prompts to preserve other qualities of the model.
Sensitivity-based bit allocation: NariQ encodes rotated weights using “trellis codes”: structured schemes that pack values tighter than standard rounding. It also assigns bit widths per layer by estimated error, with a 2-bit floor.
On Qwen3.8-27B, NariQ matches BF16 within noise at 3.0 bits per weight (10.1 GB) and 2.5 bits (8.4 GB), staying level on DeepSWE (47 and 46 solved tasks vs. 44) and Terminal-Bench 2.1 (102% and 96% of BF16).

NariQ has its own nari-llama.cpp fork, tuned for Blackwell (SM120) GPUs, which reaches 89 to 112 tokens per second at 4K context on an RTX PRO 6000.

Ternary Bonsai 2.5 27B

PrismML's Ternary Bonsai 2.5 27B compresses Qwen3.8-27B into ternary weights (-1, 0, and +1) at 1.76 bits per weight, shrinking the 53.8 GB FP16 checkpoint to 5.93 GB.

The previous Bonsai 2 model collapsed on long workflows due to looping and unnecessary reasoning. Bonsai 2.5 applies a weight-optimization pipeline to recover multi-step tool execution.

On PrismML's benchmarks, DeepSWE jumps from 0.0% on Bonsai 2 to 27.0% (~90% of FP16's 30.1%), and SWE-bench Verified rises from 60.8% to 75.6%. Tool calling across five suites matches full precision (77.2 vs. 77.7), though Terminal-Bench 2.1 trails FP16 by 10.7 points.

Bonsai 2.5 adds a built-in Multi-Token Prediction (MTP) draft head for speculative decoding, lifting decode speed from 111 to 204 tokens per second on RTX 4090 GPUs.

Edge0-145B: changing the board with architecture and memory co-design

Edge0-145B is a rebuilt version of the Qwen3.8-Flash-Next sparse mixture-of-experts (MoE) model that has been post-trained at 4 bits. It runs at 91.7 tokens per second during agent decode (69.9 for chat) on a single RTX 4090.

The decode phase has a memory-bandwidth bottleneck. Local token generation speed depends on how many active bytes of weights stream out of GPU memory per token, rather than total parameter count.

Edge0 exploits that constraint with two levers:

Latent MoE: Edge0 replaces routed experts across all layers with 512 smaller experts per layer. Each token activates 10 experts (around 10.12 billion active parameters).
Tiered memory: Instead of cramming 145B parameters into VRAM, the Edge0 reads a 51.2 GB n-gram embedding table from an NVMe SSD, splits hot and warm experts across GPU VRAM and system RAM, and adds a 1.26B MTP draft head.
At 3 to 4 bits (Q3_K or NVFP4), 10.12B active parameters stream roughly 4 to 5 GB per token, on par with Bonsai 2.5's ~5.9 GB dense inference while holding five times the total parameter capacity.

On Edge0's evaluations, it beats Qwen3.8-Flash-Next on DeepSWE and Terminal-Bench 2.1. It trails slightly on general knowledge benchmarks like GPQA-Diamond. Streaming offloaded experts over host RAM and PCIe explains why its 4090 speed lands at half of Bonsai 2.5's VRAM-resident pace.

You’ll still need 106.3 GB of space on a local NVMe drive, 23.1 GiB of VRAM, and 31.3 GiB of system RAM. Edge0 also doesn’t have official Ollama or llama.cpp support yet. And its Community Model License 1.0 permits personal and internal business use while requiring a separate commercial license for hosted model services or bundled assistants.

Implications for AI engineers and practitioners

Three decisions stand out for teams shipping local or private agents today:

Match compression to your hardware ceiling: Use sub-2-bit ternary models like Bonsai 2.5 for 8 to 12 GB memory limits. Choose NariQ on 12 to 16 GB cards. Choose sparse, tiered models like Edge0-145B on beefy workstations that require coding accuracy.
Evaluate inside your own agent harness: Vendor scores shift sharply across scaffolds. Because launch figures remain vendor-reported, benchmark models directly on your own repositories and tool loops before making a final choice.
Looking ahead, base architectures, quantization formats, speculative draft heads, and inference kernels are converging into vertically co-designed stacks.

Shrinking weights also solves only half the memory equation for long-horizon agents. Once a session passes 100,000 tokens, the VRAM that the KV cache consumes starts to become prohibitively large. Quantization techniques for KV cache and activations can be the next efficiency unlock for on-device AI.

---

# How DeepSeek made a bigger model cheaper to run
DeepSeek released V4.1-Flash on September 10 with an unusual combination of numbers. It is almost twice the size of V4-Flash but is 4x more efficient than its predecessor when it comes to KV cache storage.

The model is also competitive with leading proprietary models. At maximum reasoning effort, V4.1-Flash scores 40 on the Artificial Analysis Intelligence Index, just behind Gemini 3.8 Flash High at 41, while having a quarter of the cost per task.

Sebastian Raschka called the release a “big overhaul” and argued that DeepSeek could have called it V5.

For engineers, the interesting part is how DeepSeek separated model capacity from the resources needed to serve it. Parameter count alone says less about production cost when architectures can change how much of the model runs on each token, how much context must stay in memory, and how much work is required to retrieve it. V4.1-Flash provides a useful case study in all three.

A much bigger model

DeepSeek-V4.1-Flash is a 552B Mixture-of-Experts (MoE) model (one shared, 384 routed with six shared experts per token) with a 40-layer Transformer backbone, divided into a 20-layer causal encoder and a 20-layer decoder (more on this in a bit). The model accepts text and images, generates text, and supports a context window of up to one million tokens.

(You might see other figures, such as 763B params. This is because V4.1-Flash has some other auxiliary components that are separate from the main backbone.)

Prefill, decode and the KV cache

When you send a prompt to an LLM, inference starts with “prefill.” The model processes all the input tokens and constructs the internal attention state it will need to produce an answer. Then comes “decode,” where the model generates new tokens sequentially while repeatedly referring back to the tokens it has already processed.

The KV cache connects these phases. Transformer attention creates key and value representations for previous tokens. Keeping those representations in memory saves the model from recomputing the entire history for every new output token.

KV cache efficiency matters for agents because their contexts accumulate. A coding agent might carry source files, conversation history, retrieved documentation and dozens of tool results. DeepSeek has steadily reduced the global KV footprint for these workloads, from around 48 KB per token in V3.2 to 3,514 bytes in V4-Flash and 890 bytes in V4.1-Flash.

Causal Encoder-Decoder: make reading cheaper

In a conventional decoder-only Transformer, every input token moves through the entire model during prefill. Each layer creates a new representation of the prompt and derives the keys and values that it will later need during generation. If the prompt contains hundreds of thousands of tokens, all of that work happens before the model produces its first output.

DeepSeek changes that with its Causal Encoder-Decoder (CED) architecture. The first 20 layers act as the encoder and process the prompt to create a contextual representation for each position. The second 20 layers are only used during the decode phase

As a result, DeepSeek-V4.1-Flash only uses 8B active parameters for each input token and 16B for each generated token. (V4-Flash activated around 13B for both.)

SWA Bounded Replay: store less local context

V4.1 also uses Sliding-Window Attention (SWA). Full attention lets each token look across the entire preceding context. SWA gives each layer a much smaller local view instead to reduce the costs of computing and storing KV cache.

SWA creates a problem when a cached agent session is restored and the local cache is missing. Reconstructing it exactly is expensive. Each layer depends on representations produced by the layer below, so the historical dependency expands as you move through the stack.

DeepSeek’s “Bounded Replay” limits that work. When reconstructing the KV cache, the serving system recomputes only the most recent tokens to rebuild the local window state instead of reproducing the full dependency chain.

Because SWA state can be reconstructed cheaply, DeepSeek does not need to persist that local KV state to SSD. Combined with the compression of the global cache, persistent KV-cache storage falls to roughly one-eighth of V4-Flash.

CSA2: share the long-term memory

SWA works for nearby tokens, but the model still needs access to older information. Full attention over a million-token is expensive because every new token needs to attend to all previous tokens.

“Sparse attention” reduces that work by finding a much smaller set of relevant historical tokens and running the expensive attention operation over that subset.

DeepSeek already used compressed sparse attention in V4. V4.1 introduces Compressed Sparse Attention 2 (CSA2), which addresses redundancy across layers. CSA2 allows layers to share both cache state and, in some cases, retrieval results.

It divides attention layers into three modes. A “Full” layer creates a fresh KV state and indexes relevant tokens. A “Reindex” layer shares the existing KV but performs its own search, allowing it to choose a different subset of the history. A “Reuse” layer shares both the KV and an earlier set of selected positions.

Instead of every layer keeping a separate copy of the model’s history, multiple layers can treat compressed historical state as a shared memory resource. That removes one of the factors that makes KV cache grow so quickly in conventional architectures.

Hierarchical indexing: make sparse attention cheap to search

Before the sparse attention mechanism can attend to a few hundred useful positions, it has to find them. If every Reindex layer searched all one million tokens independently, the indexing stage itself could become the bottleneck.

DeepSeek solves this with a “Hierarchical Sparse Indexer.” The first Full decoder layer searches the wider history and creates a candidate pool of up to 2,048 blocks. Later Reindex layers search only inside this pool, and individual attention layers ultimately select up to 512 compressed positions.

The important point is that the deeper search no longer grows directly with the full context. Once context windows reach hundreds of thousands of tokens, finding the relevant memory can become a substantial cost of its own. V4.1 bounds that cost as well as the size of the memory being searched.

Finally, DeepSeek-V4.1-Flash compresses the remaining main KV cache further by storing it in FP4 format (four-bit floating-point values), compared to FP8 for V4-Flash.

What this means for inference costs

At the full one-million-token context window, 890 bytes per token works out to roughly 890 MB of growing global KV state for one sequence. At V4-Flash’s 3,514 bytes per token, the equivalent is about 3.5 GB. The difference compounds quickly when a server is handling many long-running agent sessions.

DeepSeek summarizes the storage effect as about “one-quarter of V4-Flash’s HBM requirement and one-eighth of its SSD cache storage.” These differences matter most when applications maintain long prompts rather than starting every request from a short context.

The optimizations also show themselves in the cost structure. DeepSeek costs $0.30 per million input tokens and $1.20 per million output tokens. (Cache hits cost $0.006 per million tokens.)

V4.1-Flash shows why total parameter count is becoming a weaker way to estimate the economics of an LLM. For developers evaluating models for long-context and agentic applications, a more useful set of questions is emerging:

How many parameters are active for input versus output?
How many bytes of KV cache does each token add?
What state must be persisted when a session pauses?
Does attention and retrieval cost keep growing with context?
DeepSeek has attacked those problems at several levels in one model. The result suggests that there is still substantial performance to be found in the architecture between better GPUs and better application code.

If these techniques spread, the next generation of efficient models might not be defined by having fewer parameters. They might instead get better at deciding which parameters need to run, which memories need to survive, and which parts of a million-token history are worth looking at again.

---

# How Next-Concept Modeling rethinks AI text generation
Researchers at Stanford University have introduced Next-Concept Modeling (NCM), a new architecture that changes how AI models generate text. Instead of predicting text one token at a time, NCM learns to represent entire sequences as hierarchies of discrete codes, then generates those representations from coarse concepts to fine details.

In experiments with models of comparable scale, NCM produced text 10–31 times faster than strong diffusion language model baselines while achieving comparable or better quality. It also processed 4–5 times fewer training tokens in selected language modeling benchmarks.

While NCM is in its early stages, the architecture raises an important question for future AI systems: Can models generate better answers more efficiently by deciding on the overall representation before producing the final text?

The autoregressive challenge

Most language models today are autoregressive. They generate text by predicting the next token based on the input and everything they have generated so far. Each new token depends on the previous ones, creating a sequential process that becomes more expensive as outputs grow longer.

This also makes it difficult for the model to revise earlier decisions. Once the model generates a token, it cannot directly change that token within the same decoding pass. Techniques such as chain-of-thought reasoning help models plan before producing final answers, but they still depend on sequential token generation.

Diffusion language models (DLMs) offer one alternative. Instead of predicting tokens from left to right, they work on entire blocks simultaneously and refine the output through successive steps. However, this comes with several limitations:

They often require many sampling steps to achieve good quality.
They process the full output sequence at each step, making computation expensive.
Strong diffusion models can require large training budgets, often involving repeated passes over the same data.
NCM takes a different approach. Instead of repeatedly refining predictions for individual text tokens, it builds an answer by generating representations at progressively finer levels of detail.

How Next-Concept Modeling works

Think about writing an article. You usually start by establishing the main idea and structure, then develop individual paragraphs and sentences. As you write, you might go back and edit earlier sentences and paragraphs.

This helps maintain consistency across the article instead of deciding what to write next without considering the overall direction and having no recourse. NCM follows a similar coarse-to-fine process. It learns latent representations that capture information about its answer at different levels of detail.

NCM first represents the answer as a hierarchy of discrete codes, which represent concepts at different levels of granularity. The early levels are short, containing a few codes that capture coarse information about the entire sequence. Later levels contain more codes and progressively add finer details.

The researchers illustrate this with a German-to-English translation example. At the earliest levels, the decoded text is incomplete and does not fully capture the original sentence. As NCM generates additional levels, the translation becomes more accurate and detailed. The intermediate outputs can contain mistakes, which later levels may correct.

To learn this representation and generation process, NCM uses two training stages.

Stage 1: Learning to represent text. A multiscale autoencoder learns to compress text into hierarchical codes and reconstruct the original sequence from them. This helps the model learn representations that carry meaningful information at different levels of detail.

Stage 2: Learning to generate the hierarchy. A transformer learns to predict the codes at each level, using reconstructions from earlier levels as context. During training, all levels can be predicted in a single forward pass because the correct earlier representations are available. (During inference, the model must generate levels sequentially, but it predicts all codes within each level in parallel.)

The prediction mechanism is key to NCM's efficiency. An autoregressive model needs a sequential generation step for each output token. NCM needs one step for each hierarchical level, typically far fewer than the total number of output tokens. The earlier levels also contain shorter sequences, reducing their computational cost.

NCM in action

The researchers evaluated NCM on language modeling, translation, summarization, and Sudoku. They compared it with autoregressive and diffusion-based methods, generally using generators with around 100 million parameters.

The experiments highlight several findings:

Faster generation at competitive quality: On the LM1B language modeling benchmark, NCM generated text 21× faster than the strongest diffusion baseline while generating higher quality text. The gains come from fewer generation steps and lower computation per step. The researchers measured latency on an NVIDIA H100 GPU.

Promising results for reasoning tasks: On hard Sudoku puzzles, NCM outperformed the strongest competing method while requiring fewer model evaluations. Sudoku requires satisfying constraints across the entire board, making it a useful test of coarse-to-fine refinement.

Lower training-token budgets: In the experiments, NCM required 4–5× fewer training tokens than strong diffusion baselines.

The researchers also explored how faster generation can improve quality by allocating more compute at inference time. They tested minimum Bayes risk (MBR) decoding, where the model generates multiple candidate answers and selects the one with the highest average similarity to the others.

Because NCM produces samples quickly, it can explore more candidates within the same time budget. In summarization tasks, it outperformed the strongest baseline by an approximately 7% higher ROUGE-L, a measure of overlap with reference summaries.

This could be useful for applications where developers prefer to spend extra inference compute on improving response quality rather than minimizing latency. Similar selection methods can work with other architectures, but faster generation changes how many candidates an application can afford to examine.

Availability and future outlook

The researchers have released NCM's code under an MIT license, along with pretrained checkpoints for different tasks. You can download the models from Hugging Face and use the code from GitHub to reproduce evaluations and inspect generated outputs.

NCM remains an early-stage research architecture. Most experiments involve relatively small generators, although the researchers have tested scaling to 725 million parameters with encouraging results.

Future improvements could include jointly training the tokenizer and generator, scaling to larger models, and dynamically adjusting the number of hierarchical levels based on task difficulty. The current architecture uses a fixed hierarchy.

NCM is still far from replacing mainstream autoregressive LLMs. But its early results show that predicting individual tokens is not the only viable way to generate language. If its advantages hold at larger scales, hierarchical generation could provide another path toward AI systems that produce more consistent outputs while making better use of compute budgets.

---

# Why the future AI stack needs more than one foundation model
Mistral has released Timestral, a family of foundation models designed to forecast numerical data such as sales, energy consumption, and equipment readings. The models are very small, with the largest version having just 209 million parameters. Yet Mistral reports that it leads three public forecasting benchmarks among pretrained, zero-shot models.

Timestral is the latest of a growing category of models built for specific tasks rather than general-purpose text generation. Recent releases include models that learn from tables, predict outcomes across relational databases, and make structured decisions.

For developers, this opens new ways to build AI applications. Instead of using LLMs to handle every step, you can combine them with specialized prediction models. This makes applications more efficient while bringing predictive machine learning to problems that previously didn't justify building custom ML pipelines.

How Timestral works

Enterprises forecast different measures based on historical time-series data. Classical approaches such as ARIMA usually require fitting a model to each series. Deep learning alternatives require dataset-specific training. Scaling either approach across thousands of products or assets takes work.

LLMs are not necessarily better forecasters. They learn to predict text tokens, while forecasting requires numerical estimates of future values.

Timestral takes the foundation-model approach to forecasting. Basically, Timestral can do “zero-shot forecasting,” which means performing forecasting without retraining or fine-tuning the model.

Consider a retailer planning its inventory for next month. A developer supplies historical daily sales as numerical arrays and requests a forecast for the next 30 days. The pretrained model predicts future sales without a new training run for that retailer.

The developer can also provide related information, such as past promotions or holidays scheduled during the forecast period. Timestral supports multiple related series and additional variables, aka “covariates.”

Instead of generating an explanation in prose, it returns numerical predictions, including the median and quantiles that describe a range of possible outcomes. An inventory system can use a higher quantile to plan for stronger-than-expected demand.

Under the hood, Timestral uses a transformer (like LLMs), but its inputs are patches of 32 numerical observations rather than text tokens. It uses a “Decoupled Horizon Forecasting” method that separates historical observations from tokens representing future predictions.

This helps the model learn to forecast over different time horizons while preserving historical information. Mistral first pretrained it on synthetic sequences containing trends, seasonal changes, noise, and relationships between variables, then continued training with real and synthetic data.

The family comes in four sizes: 5M, 28M, 123M, and 209M parameters. Mistral reports leading results on multiple industry benchmarks. In one CPU test, the smallest model forecast 96 steps from 2,048 observations in 17 milliseconds using eight threads.

Beyond language: The rise of specialized foundation models

The general approach of foundation-model pretraining is spreading to data and outputs that don't fit naturally into the conversational interface that LLMs are designed for. A few notable examples from recent months:

TabPFN is a tabular foundation model. Given rows with known outcomes, it predicts labels or numerical values for new rows through in-context learning. It was trained across millions of synthetic datasets, and in experiments, it outperformed conventional ML baselines.

Kumo Relational is a foundation model designed for relational databases. it predicts outcomes using linked tables of customers, orders, and products, preserving relationships and timestamps. NVIDIA reports beating supervised baselines across 41 tasks on 15 databases. Its Predictive Query Language lets AI agents request predictions.

And another popular example is Jev and the broader category of decision models. Jev takes application state and produces typed decisions and probability estimates. It can classify records, route requests, score options, or choose predefined actions.

These models bring pretrained capabilities to new tasks through zero-shot predictions or in-context examples.

Until now, adding predictive capabilities to applications often required collecting labeled data, preparing features, training models, and maintaining them in production. Specialized foundation models can reduce the work needed to bring forecasting or classification into applications.

These models still need clean data, application-specific evaluation, and monitoring. They are not always faster or cheaper than traditional models such as XGBoost or CatBoost. Their advantage is mostly in reducing development costs.

What the multi-model AI stack could look like

Specialized foundation models can change how developers can design AI agents. A frontier reasoning model can interpret a request, plan operations, write code, and explain results. Specialized models can handle numerical forecasts, risk scores, and predefined decisions.

Consider an inventory agent asked to find products likely to run out of stock. Instead of having one LLM analyze every record and estimate every outcome, the system could divide the work:

Timestral forecasts demand over the coming weeks.
TabPFN estimates stockout risk from labeled historical records.
Kumo Relational predicts supplier delays using connected order, shipment, and supplier data.
Jev classifies findings into predefined categories, such as routine monitoring or human review.
The reasoning model can combine these results, explain its recommendations, and identify decisions requiring approval. Application code can check inventory limits and purchasing rules before taking action.

For developers, the practical starting point is to break workflows into tasks. Determine where flexible reasoning is required, where a specialized model can make a measurable prediction, and where deterministic code is sufficient.

The next generation of AI applications may still depend on powerful language models, but their value will increasingly come from the systems built around them. Specialized foundation models could make predictive capabilities available to more applications while giving agents more reliable and efficient tools for individual steps.

---

# How latent sparse attention tackles the search bottleneck in long-context AI
AI agents (particularly coding agents) accumulate millions of tokens of context as they work with large code repositories and document libraries. At that scale, handling the attention values of the underlying model becomes tedious and expensive.

To address this bottleneck, researchers at Prefrontal AI and ETH Zurich have developed Latent Sparse Attention (LSA), a new technique that cuts the compute costs of processing long contexts in LLMs.

LSA is among a growing range of techniques for optimizing the attention mechanism in LLMs. However, it addresses a bottleneck in other sparse attention methods, which limits how many previous tokens a model examines.

LSA organizes attention values into clusters and groups to make it easier to search through them when mapping new queries. For example, in experiments on 10-million-token tasks, it reduced time to first token by more than 9 times a full-attention model and 2.2 times against a model using a popular sparse attention mechanism.

For developers building long-running agents and LLM applications that process large contexts, LSA offers a way to reduce inference latency.

Why sparse attention still becomes expensive

In a transformer, attention determines which parts of the context matter when processing a token. Each token has a query (what is it looking for), a key (what information is relevant), and a value (the information to obtain the answer). In full attention, every new query examines all preceding keys.

The full attention mechanism becomes very expensive as the model’s context grows. Doubling the context roughly quadruples full-attention computation.

This is particularly evident in the “prefill” stage, where the model must process the attention values of the entire input, which can become quite long for tasks involving large documents and codebases.

When generating new tokens, the “decode” stage, the model must also consult the entire context for each new token, which also becomes slow and expensive as the context grows.

Sparse attention solves the compute bottleneck by selecting a limited set of keys for each query. Methods such as DeepSeek Sparse Attention (DSA) use a smaller, cheaper indexer to score candidates. Other approaches group neighboring keys into blocks and score the blocks instead.

But if the indexer still examines every previous key or block, its prefill work continues to grow quadratically. For example, in a 10-million-token experiment with GLM-5.3-Flash, which uses a variant of DSA, selecting relevant tokens consumed 98% of an attention layer's prefill time.

How latent sparse attention works

LSA organizes attention values like a library. Rather than checking a description of every book, a query first examines groups of books, then retrieves books from the most promising groups. LSA creates these groups in a learned “latent space,” where compact numerical representations help identify similar keys.

The process has four main stages:

Represent: Create compact representations of keys for selection.
Organize: Organize keys into clusters based on their similarities, and store a representative vector, called a “centroid,” for each cluster.
Search: Compare each query with cluster centroids and select the groups most likely to contain relevant information.
Attend: Retrieve the original keys from those groups and perform conventional attention over them, alongside a recent-token window and a few initial tokens that remain accessible.
The researchers propose two ways to search the clusters. “Flat search” compares a query with every cluster centroid. This is simple but the search tax grows with the number of clusters. “Tree search” optimizes search by organizing clusters into hierarchies and following promising branches.

There are also two ways to integrate LSA into models. Distilled LSA (D-LSA) adds a trained indexer to an existing model. The indexer learns to reproduce the model's attention preferences while the original model remains frozen.

Native LSA (N-LSA) incorporates clustering during training, learning through the usual next-token prediction task without a separate teacher or index projections.

What the experiments show

The researchers evaluated D-LSA on Qwen-3.8-27B, which uses full attention, and GLM-5.3-Flash, which already uses sparse attention.

At 10 million tokens on an NVIDIA H200, D-LSA accelerated one GLM attention layer's prefill by 22.7 times and decoding by 4.6 times against the baseline sparse attention. For Qwen, prefill was 72.4 times faster than full attention.

In end-to-end serving across eight H200 GPUs, GLM's time to first token improved by 2.2 times, and its time per output token by 2.1 times. Qwen's time to first token improved by 9.2 times.

On RULER, a benchmark for long-context retrieval and reasoning, Qwen improved by scoring 63.9 at 10 million tokens against 59.9 for full attention. GLM, however, lost up to eight points at contexts of two to five million tokens relative to its sparse-attention baseline.

They tested N-LSA by training a 500-million-parameter hybrid model at up to 128,000 tokens. It matched full attention's validation loss and trained 1.6 times faster per attention layer and 1.24 times faster end to end. It also retained more long-context accuracy than other baseline attention methods such as sliding-window attention (SWA).

What developers can do with LSA

Prefrontal AI has published the code under the Apache 2.0 license, along with distilled indexer weights for Qwen and GLM, native-training checkpoints, evaluation tools, and an SGLang integration.

The first candidates are applications that repeatedly process very large contexts: coding agents with extensive histories, research assistants searching document collections, and systems that must connect facts across many files.

Compare LSA against existing attention methods using representative input lengths, first-token latency, output-token latency, and retrieval accuracy. Note that the reported gains become much smaller in shorter context tasks.

AI models and agents are becoming increasingly better at long horizon tasks. Accordingly, the underlying attention mechanisms must catch up to make sure the AI systems don’t grind to a halt. LSA is one of the techniques that can enable this future where agents work for hours and days at a time.

---

# Why AI agents don't always need long contexts
In agentic tasks, the context of the underlying LLM might grow into hundreds of thousands of tokens. The agent spends many steps searching repositories, modifying files, and running tests.

Each of these interactions becomes part of the next request to the model. The agent’s context continues to grow, even when much of that history is no longer useful.

In a new study, researchers at Nvidia tested whether AI models really need those long contexts. Across different long-context tasks, they found that LLMs can often work with much shorter contexts while maintaining their accuracy.

For developers, the findings suggest that instead of stuffing everything into the model’s context, only keep the minimal information the agent needs for the next step.

Why long contexts are expensive

When an LLM generates a token, it must attend to all the tokens that precede it. Even when storing attention values in the KV cache, the attention tax increases as the context grows because attending to previous tokens takes more computation and memory.

The researchers measured the impact on three open-weight models running on NVIDIA H100 GPUs. Reducing the configured context window from 256,000 to 16,000 tokens increased output-token throughput by 3.6 times for GLM 5.2, 5.6 times for Kimi K2.6 and seven times for Qwen 3 Coder Next.

The study identifies two ways different types of long-context tasks:

Long-horizon tasks: An agent adds commands, tool outputs, and decisions as it works through a multi-step job.
Long-input tasks: A model receives a large collection of documents or other source material to carry out one task.
How much context do tasks actually need?

The researchers tested 13 benchmarks, including SWE-bench Verified, Terminal-Bench, LongBench v2 and LOONG. Their main accuracy experiments used Claude Opus 4.5 and GPT-5.6 Sol. They compared a baseline that retains the full conversation with an approach that compacts the agent's history when it reaches a predefined threshold.

Their baseline was a plain technique that retains the full conversation history. Their compaction technique triggers when the agent’s history reaches a predefined threshold (e.g., 16K tokens).

At that point, the agent compacts its history and starts a fresh conversation with the original instructions and that state. The researchers also tested a more aggressive method that resets the conversation after every environment action.

Long-running agents can forget much of their history

On long-horizon benchmarks, threshold-based compaction generally kept accuracy close to the full-history baseline. On SWE-bench Verified, Claude Opus 4.5 solved 70% of tasks without compaction and 74.8% at its best compaction setting. GPT 5.6 Sol improved from 84.4% to 88.8% at its best setting.

Long documents can be read selectively

For long-input tasks, the researchers used a different strategy. Instead of placing entire documents in the prompt, they stored them as files. Agents could search those files with commands such as grep and import relevant passages into the model's context.

This approach matched or improved accuracy across almost all seven long-input benchmarks. In many tasks, agents finished without performing a single compaction. Most of the benefit came from deciding what to read, rather than summarizing what had already been read.

One action at a time

The researchers also tested single-action compaction. After each tool action, the agent produced an updated description of its task state. That state became the starting point for its next action, while the previous conversation was discarded.

On SWE-bench Verified, both Claude Opus 4.5 and GPT-5.6 Sol almost matched the full-history baseline. Across the two evaluated benchmarks, the median peak context was just 7,000–9,000 tokens.

These results led the researchers to propose Semantic State Space Models, which would be trained to carry an explicit, human-readable task state between steps, rather than a conventional state-space model's internal numerical state.

What makes a good compaction?

The researchers found that conventional summaries can preserve the wrong information: they recount prominent events in an agent's history, even when those events no longer matter.

A good compaction is a briefing for the agent that only preserves what the next step requires, which they describe as “the gist of the agentic trace.”

Their compaction instructions focus on the original objective, established facts, relevant files and results, completed changes, failed approaches, remaining work and the immediate next action.

What developers should do differently

The first caveat is that models respond differently to compaction. In the paper's open-weight experiments, Qwen 3 Coder Next fell from 53% accuracy on SWE-bench Verified to 3.6% under a 16K-token context limit. The findings show that the collapse is due to the model's verbose outputs, which left little room for progress between compactions.

Other models such as Qwen3.6-27B and MiniMax M2.7 held up much better and showed very little accuracy drops. Developers should therefore run their own evaluations across different tasks and compaction thresholds instead of assuming that one setting will suit every model.

Also worth considering are API costs when using cloud-hosted models. When successive requests share an unchanged prefix, prompt caching can reuse earlier computation at a discounted input-token rate.

Compaction changes part of that prefix and invalidates the cache. As a result, the next request might become more expensive even though it contains fewer tokens.

For example, on SWE-bench Verified, GPT 5.6 Sol's cost under standard per-token API pricing rose from $167.68 without compaction to $203.12 at the 16K limit.

The practical choice depends on the workload:

Long-running agents: Compact into a structured task handoff. Keep full logs, tool results and artifacts available for retrieval. Measure cache hits, output tokens, latency and cost per completed task before tightening context limits.
Document-processing applications: Store the source material externally and let the agent retrieve the passages it needs. Compact only if the resulting investigation accumulates a long interaction history.
Tasks requiring exact information: Avoid relying on lossy summaries for detailed records, instructions or audit trails. Keep the original information available, and use full context when the input is manageable and the additional machinery offers little benefit.
As context windows expand, developers have more room to work with. But as the study shows, for many applications, the better optimization is deciding what belongs in working memory, and what can be retrieved later.

---

# RAG gets a 70-year upgrade with Meta’s e-means algorithm
Modern Retrieval-Augmented Generation (RAG) systems can expand to millions of document chunks encoded as high-dimensional embeddings that can store up to 3,072 values per chunk.

Yet, Lloyd’s k-means, the clustering algorithm that powers the vector search techniques used to match documents to prompts, has remained largely unchanged for nearly seven decades. The limits of this algorithm is showing itself when RAG systems are deployed at scale.

To solve this challenge, researchers at Meta FAIR and École nationale des ponts et chaussées have released “e-means,” a drop-in replacement for k-means that works at the scale of modern RAG pipelines.

Across 24 benchmarks covering text, code, image, and multimodal embeddings, e-means beats Lloyd baseline in roughly one-tenth the passes while running 10-45X faster on GPUs than Flash-KMeans and 8-15X faster on CPUs than Faiss.

e-means is compatible with the embedding model and document chunking strategy, and it doesn’t affect your search queries. It lowers the cost and time of clustering your embedding collections, which will allow you to rebuild RAG indexes more frequently and prevent search quality from degrading over time.

How clustering became a bottleneck for RAG pipelines

When you have millions of records in your vector database, comparing every one of them against your prompt becomes prohibitively expensive. To speed up search, vector indexes break the embeddings into tens of thousands of clusters, each represented by a centroid.

Vector search happens in a multi-step search, where the query embedding is compared against the centroids first before choosing the subset of documents (the clusters) from which the final candidates should be chosen from.

To update the centroids of the document corpus, Lloyd’s k-means scans every vector in the dataset. To refine the centroids, Lloyds repeats the full-pass cycle (aka epoch) 20-25 times.

The compute cost of Lloyd’s k-means becomes prohibitive as documents grow to millions. Consequently RAG teams are forced to postpone index rebuilds in stores with shifting corpora, such as support tickets, product docs, or news feeds.

Meanwhile, appending new documents without recalculating the clusters causes the centroids to lose their accuracy. As a result, the clusters can become lopsided (some containing too many documents and some too few), resulting in higher latency and lower recall accuracy.

In LLM data pipelines, slow clustering also drags down semantic deduplication, where oversized clusters inflate the pairwise similarity checks performed inside each bucket.

The obvious fix to scanning every document is to update centroids incrementally on small slices of data. That is how mini-batch k-means works. Built on James MacQueen’s 1967 update rule, mini-batch k-means replaces full-dataset passes with faster partial updates.

Mini-batch k-means has three key challenges:

It requires manual tuning of the clustering parameters for every new dataset
It generates a lot of empty "dead" clusters that waste index capacity
It can generate unbalanced clusters that hurt both vector search recall and deduplication runtime
Engineers were stuck choosing between Lloyd’s reliable-but-slow algorithm and mini-batch’s fast-but-unstable shortcuts and frustrating tuning. e-means challenged this decades-long tradeoff.

How e-means works

At a high level, e-means combines the best of both worlds: the speed of mini-batch updates with the zero-tuning reliability of Lloyd’s algorithm. It has three practical outcomes:

Lower compute and memory costs: e-means needs fewer passes over the data and uses custom GPU code that reduces memory requirements.
Higher clustering accuracy: It has better accuracy than 25-epoch Lloyd across datasets.
No classic mini-batch pitfalls: It requires no per-dataset tuning, produces almost no dead clusters, and keeps cluster sizes balanced.
Three core design choices drive these results:

Moving averages that forget early mistakes: Instead of storing every historical assignment, e-means updates each centroid with an exponential moving average (EMA). Centroids track recent data while gradually fading out outdated early guesses. The mild noise from small batches also helps centroids escape bad groupings that happen in Lloyd’s method.
Zero-tuning scaling rules: In classic mini-batch methods, engineers have to find batch and step sizes by trial and error. Meta’s team derived scaling laws that automatically set both parameters from three inputs you already have: dataset size, cluster count, and epoch budget.
Reviving dead clusters by splitting crowded ones: When a cluster goes empty, e-means picks a large active cluster and splits it in two. This reduces dead clusters considerably in comparison to baseline methods.
Two additional engineering touches convert fewer passes into wall-clock speed. First, e-means gradually shrinks its update step size as training progresses (cosine annealing) and ends with a near-zero-cost finalization step that snaps centroids to their exact last-epoch averages.

Second, it uses fused GPU kernels to combine distance calculation and cluster assignment into a single pass without filling GPU memory. On an H100 GPU with 10 million vectors and 65,536 clusters, 25 epochs of plain PyTorch Lloyd take 142 to 155 seconds and Flash-KMeans takes 14 to 22 seconds. Meanwhile, e-means cuts Flash-KMeans’ end-to-end GPU runtime by 10 to 45 times.

In practice, these gains change how teams schedule routine index and data-pipeline work:

Dynamic RAG indexing: With a 50-million-document index of live support tickets or internal docs, a 25-pass Lloyd reindexing would tie up GPUs or stall CPU batch jobs, pushing teams to delay re-clustering for months. With e-means, rebuilding the cluster map becomes fast enough to run as a scheduled weekly or nightly job, preserving search quality without touching embeddings or query-time retrieval.
LLM data curation: Before e-means, teams running semantic deduplication or diversity sampling for supervised fine-tuning (SFT) over large text corpora faced steep full-batch compute bills or lopsided mini-batch buckets that slowed intra-cluster similarity checks. After e-means, they can partition large datasets quickly and evenly, iterating on curation sweeps far more often.
Where you can use e-means today and where you cannot

Meta shipped the code for e-means in Faiss 1.16.0, offering both PyTorch GPU and NumPy CPU versions under Faiss’s commercial-friendly MIT license. Standalone clustering with e-means can be done in three lines of Python.

Passing those centroids into a Faiss Inverted File (IVF) search index (the structure that uses clusters to narrow down which vectors to scan at search time) requires only light glue code.

e-means has a few operational boundaries:

Teams running self-hosted Faiss IVF pipelines, or custom PyTorch and NumPy clustering scripts for LLM deduplication and dataset curation, can test it immediately.
Teams on managed or third-party vector databases (e.g., Pinecone, Milvus, Qdrant) cannot plug e-means in themselves today because clustering is hidden inside the storage engine.
e-means only affects offline indexing and curation, not live search. It also applies to static dataset snapshots rather than continuous streaming updates.
Frontier model launches draw most of the spotlight in AI. Yet modernizing a 70-year-old primitive like k-means quietly removes real operational friction across the infrastructure that feeds, cleans, and grounds those models.
