# 🔬 SRI-LANKA-GPT V3 — Research Report: Pushing Offline Parametric Accuracy Much Higher

> [!IMPORTANT]
> **Goal:** Push a **100% offline, weights-only (zero RAG / zero tool calling)** Sri Lanka expert LLM that runs inside **4 GB VRAM** (RTX 3050 Laptop GPU) from V2's baseline (**`66.0%` Eval v1 / `42.0%` Eval v2 strict / `63.3%` concept**) toward **`85–95%` Eval v1** and **`70–85%` Eval v2** (including **`70%+` on `false_premise` traps**).

---

## Why V2 Plateaued (Quick Diagnosis from Actual Failure Logs)

Inspecting V2's training curves (`best eval_loss = 2.0854`, `dpo pair_acc = 90.9%`) and failure logs (`failures_v2_local_verify.jsonl`) reveals three fundamental bottlenecks in small-model parametric QA—each directly explained by recent LLM knowledge-storage literature:

1. **Memorization vs. Extraction Paradox:** Single-pass Wikipedia CPT drops language-modeling loss, yet fails closed-book QA on rare attributes (`Pandukabhaya`, `Dhatusena`, `goraka`, `Cinnamomum verum`, `Gallus lafayettii`, `kaduru`) because the facts appear only once or twice in rigid prose.
2. **High-Frequency Monarch Gravity:** When queried on secondary rulers or monuments, a `1.5B` model collapses toward higher-frequency attractors (`Parakramabahu I`, `Devanampiya Tissa`, `Bhuvanaikabahu I`).
3. **Off-Policy Preference Gap & Tail Drift:** V2's DPO used static, rule-based string swaps rather than the model's *own* likely hallucinations—leaving `false_premise` sycophancy at `26.7%` and causing multi-sentence answers to drift in sentences 3–4.

---

## The 7 Highest-Impact, Research-Backed Upgrades

Ranked by **expected accuracy gain per hour of Colab L4 compute**:

### 1. Multi-Augmentation CPT — *Physics of Language Models: Part 3.1* (Allen-Zhu & Li)
- **Paper Finding:** An LLM can memorize pretraining text to near-zero loss yet score **`0%` on closed-book QA** unless facts appear in **multiple structurally permuted forms**. Multi-augmentation forces the transformer to encode attributes linearly inside the **entity's hidden representation** rather than memorizing a brittle token chain.
- **How to Apply to SRI-LANKA-GPT V3:**
  - Rewrite every core Sri Lankan entity/fact card into **4–6 distinct structural views** during CPT:
    1. **Entity → Attributes** (*"King Dhatusena (459–477 CE) constructed Kala Wewa and the 87 km Yoda Ela canal."*)
    2. **Attribute → Entity (Reverse Lookup)** (*"The 87 km Yoda Ela canal and Kala Wewa reservoir were engineered under King Dhatusena (459–477 CE)."*)
    3. **Pronoun-Free Explicit Noun Form** (replace *"he / his / it / they"* with full entity names so attention heads bind the attribute directly to the entity token!).
    4. **Permuted Sentence Order & Chronological Table Card** (shuffle bullet/sentence order so position bias vanishes).
- **Expected Gain:** **`+15 to +25 pts`** on rare historical, scientific-name, and single-term factual lookups (`core_factual`).

### 2. Contrastive Entity-Relation Graph Synthesis — *EntiGraph / Synthetic Continued Pretraining* (Yang et al., Stanford & UC Berkeley)
- **Paper Finding:** Standard CPT is drastically data-inefficient on small corpora (~1–2M tokens). Extracting an explicit **Entity-Relation Graph** and generating dense multi-entity passages connecting pairs/triples of entities boosts closed-book QA **log-linearly** with synthetic token volume.
- **How to Apply to SRI-LANKA-GPT V3:**
  - Build a deterministic **Sri Lanka Contrastive Knowledge Graph** connecting easily confused entity pairs across all 10 pillars and synthesize crisp contrastive comparison passages for Stage 1 CPT + Stage 2 SFT:
    - *Hydraulic Kings:* `Dhatusena → Kala Wewa & Yoda Ela` vs. `Mahasena → Minneriya & Jetavanaramaya` vs. `Parakramabahu I → Parakrama Samudra`
    - *Post-Chola Rulers:* `Vijayabahu I (1070) → expelled Cholas` vs. `Parakramabahu I (1153–1186) → Polonnaruwa peak` vs. `Parakramabahu VI (1412–1467) → Kotte unification`
    - *Anti-Portuguese:* `Rajasinha I (Sitawaka, 1562 Mulleriyawa)` vs. `Vimaladharmasuriya I (Kandy, 1594 Danture)`
    - *Cuisine / Flora / Culture Pairs:* `goraka → Ambul Thiyal`, `kaduru → Ambalangoda masks`, `Cinnamomum verum → Ceylon cinnamon`, `Gallus lafayettii → national bird`, `Culavamsa → post-Mahavamsa chronicle`
- **Expected Gain:** **`+10 to +15 pts`** by directly breaking **High-Frequency Monarch Gravity**.

### 3. Reading-Comprehension CPT — *AdaptLLM* (Cheng et al., Microsoft Research)
- **Paper Finding:** Separating CPT (raw prose) from SFT (Q&A) degrades prompting and QA extraction. Transforming raw domain passages into **Reading Comprehension (RC)** blocks—pairing passage context with structured extraction, cloze, and summary Q&As *inside Stage 1*—lets a compact model absorb facts while simultaneously practicing how to extract them.
- **How to Apply to SRI-LANKA-GPT V3:**
  - Append 2–3 grounded mini-tasks directly beneath each Wikipedia & reference CPT chunk (e.g., *Fact Extraction*, *Timeline Check*, *True/False Premise Check*, *One-Sentence Summary*) rather than relying solely on passive paragraph continuation.
- **Expected Gain:** **`+5 to +10 pts`** on `core_factual` and cleaner transition into Stage 2.

### 4. On-Policy Self-Play Factuality DPO — *FactTune* (Tian et al., Stanford) & *FLAME* (Lin et al.)
- **Paper Finding:** Standard static DPO pairs often push down irrelevant tokens instead of the model's *actual* hallucination modes. **FactTune** and **FLAME** sample `K=4` responses directly from the **Stage 2 SFT checkpoint** (`temp=0.7`), fact-check each sample automatically against verified ground-truth entity/year sets, and run DPO between the **truthful generation** (chosen) and the **model's own highest-probability error** (rejected).
- **How to Apply to SRI-LANKA-GPT V3 (Zero External API):**
  - After Stage 2 finishes on Colab L4, run a fast `vLLM`/batched sampling loop generating `K=4` answers across `~1,200` training prompts + **`~300` adversarial false-premise traps** (strictly `0%` Eval v1/v2 overlap).
  - Programmatically verify each sampled output against our curated ground-truth entity/date/negation checker.
  - Train Stage 3 RPO/DPO (`beta=0.10`, `0.15 × NLL` anchor) directly on **(verified truth vs. the model's own actual mistake / sycophantic agreement)**!
- **Expected Gain:** **2–3× reduction in entity/date hallucinations** and **`false_premise`: `26.7%` → `70%+`**.

### 5. Concise Front-Loaded Answer Calibration & Abstention
- **Evidence from V2 Logs:** On questions like Dutugamunu (`1619` vs `161 BCE`) and Vijayabahu I, sentence 1 frequently contains the right anchor while sentences 3–4 hallucinate speculative secondary dates ("tail drift").
- **Fix:** Reformat factual SFT answers to **lead with the exact answer in sentence 1** (2 crisp sentences max unless the user explicitly asks for detail/comparison), and include ~60 *"uncertainty / exact boundary"* examples so the model stops guessing decorative dates it doesn't know.
- **Expected Gain:** **`+5 to +8 pts`** strict accuracy + noticeably cleaner chat UX.

### 6. DoRA (`use_dora=True`) + NEFTune (`neftune_noise_alpha=5.0`)
- **Research Basis:**
  - **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ICML 2024) decomposes LoRA weights into magnitude and direction, consistently outperforming standard LoRA on knowledge-intensive tasks at identical parameter count and inference speed.
  - **NEFTune** (*Noisy Embeddings Improve Instruction Finetuning*, ICLR 2024) injects small uniform noise into input embeddings during SFT, improving generalization to unseen question phrasings (`Eval v2` robustness & multi-hop prompts).
- **Cost:** Zero extra inference VRAM, zero adapter format change (~148 MB `bfloat16`).

### 7. Base Model Upgrade Within 4 GB VRAM (Apache 2.0, Verified Live on Hugging Face)

| Candidate Base Model | License | 4-Bit Inference VRAM | Pretraining Scale / Key Advantage | Fits 4 GB RTX 3050? |
| :--- | :---: | :---: | :--- | :---: |
| **`unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit`** *(Current V2)* | Apache 2.0 | **`1.60 GB`** | ~18T tokens · solid baseline | Yes (huge headroom) |
| **`unsloth/Qwen3-1.7B-unsloth-bnb-4bit`** *(Fast Drop-In Upgrade)* | **Apache 2.0** | **`~1.70 GB`** | **~36T tokens (2× `Qwen2.5`)**, stronger factual priors + native `/think` toggle for multi-hop history | Yes (huge headroom) |
| **`unsloth/Qwen3-4B-unsloth-bnb-4bit`** *(Max Accuracy Champion)* | **Apache 2.0** | **`~2.90 GB`** | **2.5× larger MLP associative memory** than 1.5B + ~36T tokens — largest single parametric accuracy leap possible on a 4 GB GPU | **Yes** (`~1.1 GB` free for KV cache) |
| `unsloth/Qwen2.5-3B-Instruct-unsloth-bnb-4bit` | Apache 2.0 (Unsloth repo) | `~2.35 GB` | ~2× capacity over 1.5B (older pretraining than Qwen3) | Yes |

> [!TIP]
> **Recommended V3 Architecture:**
> Combining **Option A (`Qwen3-1.7B`, `~1.7 GB` VRAM)** or **Option B (`Qwen3-4B`, `~2.9 GB` VRAM)** with **Multi-Augmentation CPT + EntiGraph Contrastive Passages + AdaptLLM RC CPT + On-Policy FactTune RPO/DPO + 2-Sentence Calibration** gives the highest possible pure-weights accuracy that still runs offline on a 4 GB laptop GPU.

---

## Summary Roadmap & Projected Impact

| Iteration | Changes Applied | Projected Eval v1 (50) | Projected Eval v2 (150) | Projected `false_premise` |
| :--- | :--- | :---: | :---: | :---: |
| **V2 (Current Baseline)** | `Qwen2.5-1.5B-Instruct` + `r=64` + static DPO | **`66.0%`** | **`42.0%`** *(63.3% concept)* | **`26.7%`** |
| **V3-1.7B (Same Footprint)** | `Qwen3-1.7B` + Multi-Aug CPT + EntiGraph + AdaptLLM + On-Policy FactTune DPO + DoRA/NEFTune | **`82–88%`** | **`62–72%`** | **`65–75%`** |
| **V3-4B (Max 4 GB Accuracy)** | `Qwen3-4B` (4-bit, `~2.9 GB` VRAM) + full V3 recipe above | **`90–96%`** | **`74–84%`** | **`75–85%`** |

---

## Key References
- Allen-Zhu, Z. & Li, Y. (2023/2024). *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction.* [arXiv:2309.14316](https://arxiv.org/abs/2309.14316)
- Yang, Z. et al. (2024). *Synthetic Continued Pretraining (EntiGraph).* Stanford / UC Berkeley. [arXiv:2409.07431](https://arxiv.org/abs/2409.07431)
- Cheng, D., Huang, S. & Wei, F. (2023/2024). *Adapting Large Language Models via Reading Comprehension (AdaptLLM).* Microsoft Research. [OpenReview](https://openreview.net/forum?id=y886UXPEZ0)
- Tian, K. et al. (2023/2024). *Fine-Tuning Language Models for Factuality (FactTune).* Stanford. [arXiv:2311.08401](https://arxiv.org/abs/2311.08401)
- Lin, S. et al. (2024). *FLAME: Factuality-Aware Alignment for Large Language Models.* [OpenReview](https://openreview.net/forum?id=q2k821K9dD)
