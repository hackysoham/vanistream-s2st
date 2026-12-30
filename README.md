# VaniStream — Real-Time Hindi → English Speech-to-Speech Translation

**Inter-IIT Tech Meet 15.0 · Sarvam AI High-Prep Problem Statement · Team VaniStream**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.9.1](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white)
![Base Model: Hibiki-Zero 3B](https://img.shields.io/badge/Base-Hibiki--Zero%203B-1f6feb)
![Dataset: 199.41 h | 40,732 clips](https://img.shields.io/badge/Part%20A%20Data-199.41h%20%7C%2040%2C732%20clips-2ea44f)
![Container Check: PASS 3/3](https://img.shields.io/badge/Container%20Check-PASS%203%2F3-2ea44f)
![No External Cascade](https://img.shields.io/badge/Serving-Offline%20%7C%20Non--Cascaded-8957e5)

An end-to-end streaming **Hindi → English speech-to-speech translation (S2ST)** system built without any external ASR, MT, LLM, or TTS at inference time. We engineered a **199.41 h** verified Hindi speech data engine (**Part A**), constructed **34,682** causally aligned training pairs using **MFA 3.4.5** and **Bulbul v3**, audited Sarvam's **3.13B-parameter Hibiki-Zero** checkpoint mechanistically, adapted it with **rank-64 LoRA + post-hoc WiSE-FT scaling (`×0.65`, depth `×0.40`, audio `T=0.6`)**, and finished with **checkpoint-gated GRPO-style latency RL (`RL u300`)** served inside an offline WebSocket container.

> **Documents:** [Final Report (PDF)](docs/final_report.pdf) · [Mid-Term Report (PDF)](docs/midterm_report.pdf) · [Problem Statement (PDF)](docs/problem_statement.pdf) · [Training Recipe](TRAINING.md) · [Model Card](model_card.md) · [Data Card](data_card.md)

---

## Key Highlights

| Milestone | Key Result |
|---|---|
| **Part A Data Engine** | **199.41 h / 40,732 clips** (`112.91 h` real across 8 public corpora + 99 volunteers; `86.50 h` OmniVoice voice-cloned dialogues across 220 voices & 19 L1 accents, incl. 1,834 explicit self-repairs) |
| **Causal Training Pairs** | **34,682 planned / 34,511 cached** pairs across group-disjoint **92 / 3 / 5** splits (`37,515` train / `1,219` val / `1,998` test; `0` early tokens after Tight+ planning) |
| **Forced Alignment** | **40,732 / 40,732** English Bulbul v3 targets aligned with **MFA 3.4.5** (`0` zero-width spans, `99.993%` exact transcript match) + rebuilt **`HindiAlignNew`** (`0.936` voiced-frame F1 proxy vs `0.776` original) |
| **Supervised Best (`V2 ×0.65 (+dep040) + T=0.6`)** | Beats unchanged Base on **12 / 12 quality metrics** on the 1,998-clip held-out test split (MetricX `7.66 → 7.48`, chrF++ `62.07 → 65.10`, intent `+0.075` paired, amounts recall **`+0.256`**, digit strings **`+0.190`**, UTMOS `3.81 → 3.96`) at `+0.65 s` LAAL |
| **Submitted RL Model (`RL u300`)** | Cuts LAAL by **`−0.78 s`** vs `V2 ×0.65 (+dep040) + T=0.6` (`4.54 → 3.76 s`, **`−0.13 s` faster than Base `3.89 s`**) at unchanged MetricX (`7.52`), trading back part of the intent (`0.407`) and negation (`0.297`) gains |
| **Offline Serving (Gate G1)** | Self-contained 11.1 GB Enroot container (`0.0.0.0:8000/ws`, `/health` ready in `8.0 s`, `RTF = 0.31`, `HF_HUB_OFFLINE=1`) — **PASS 3/3 official container checks** |

---

## Code Architecture

Every module in [`src/`](src/) maps 1-to-1 to a stage in the **Mid-Term** and **Final Report** architecture diagrams — nothing extraneous is included.

```mermaid
flowchart LR
    subgraph A["Part A · Data Engine (src/01_data_engine/)"]
        A1["filtration_and_scraping/\nPublic corpora (109.93 h)"]
        A2["tts_corpus_builder/\nYouTube & entity text"]
        A3["voice_cloning/\nOmniVoice + 220 voices + QC"]
        A4["core_pipeline/\nASR, CTC, Cadence, MT, §5.2"]
        A5["hindi_aligner/\nRebuilt HindiAlignNew"]
        A1 --> A4
        A2 --> A3 --> A4
        A4 --> A5
    end

    subgraph B["Part B · Causal Pairs (src/02_causal_pairs/)"]
        B1["english_audio_generation.py\nBulbul v3 (shubh, en-IN)"]
        B2["mfa_alignment/\nMFA 3.4.5 EN word times"]
        B3["causal_offset.py + silence_v2.py\nSimAlign + Tight+ 80 ms grid"]
        B4["augment.py + augment_cache.py\nHindi-only Mimi cache"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph C["Part B · Training & Audit"]
        C1["03_lora_sft/\nV2 r=64 LoRA (step 1,500)"]
        C2["04_weight_scaling/\nWiSE-FT ×0.65, dep ×0.40, T=0.6"]
        C3["05_rl_grpo/\nRL u300 (r=16 temporal, T=0.65)"]
        C4["06_evaluation/\n1,998-clip test harness"]
        C5["07_mechanistic_audit/\nLogit lens & ablations"]
        C1 --> C2 --> C3 --> C4
        C5 -.-> C1
    end

    A5 --> B1
    B4 --> C1
```

| Stage | Directory | Report Architecture Role | Key Entrypoints |
|---|---|---|---|
| **01a** | [`src/01_data_engine/filtration_and_scraping/`](src/01_data_engine/filtration_and_scraping/) | Gated public corpus acquisition & richness scoring (Mid-Term Fig. 1) | `data-scraping-pipeline.ipynb`, `data-filtration-pipeline.ipynb` |
| **01b** | [`src/01_data_engine/tts_corpus_builder/`](src/01_data_engine/tts_corpus_builder/) | YouTube transcript & entity-rich text corpus (Mid-Term Fig. 3) | `run_pipeline.py`, `scripts/step1_download.py`–`step5_export.py` |
| **01c** | [`src/01_data_engine/voice_cloning/`](src/01_data_engine/voice_cloning/) | **OmniVoice** voice-cloning TTS, 220-voice speaker bank, spec+LLM text generator & closed-loop ASR/WavLM QC (Mid-Term Fig. 3) | `src/cli.py`, `src/tts/omnivoice.py`, `src/voices/build.py`, `src/quality/qa.py` |
| **01d** | [`src/01_data_engine/core_pipeline/`](src/01_data_engine/core_pipeline/) | Preprocessing, Indic-Transcribe-Core ASR, Vakyansh CTC, Cadence, IndicTrans2 + SimAlign + LLM monotone MT & §5.2 validator (Mid-Term Fig. 1) | `src/pipeline.py`, `src/cli.py`, `scripts/validate_part_a.py` |
| **01e** | [`src/01_data_engine/hindi_aligner/`](src/01_data_engine/hindi_aligner/) | Rebuilt `HindiAlignNew` CTC aligner (Final Report §II-D) | `src/aligner/`, `scripts/run_ablation_and_validation.py` |
| **02** | [`src/02_causal_pairs/`](src/02_causal_pairs/) | Bulbul v3 EN synthesis, MFA 3.4.5 alignment, mBERT SimAlign links, **Tight+** causal silence planner, 5 ms splicer, Hindi-only augmentation & 92/3/5 split specs (Final Report Fig. 1) | `english_audio_generation.py`, `mfa_alignment/`, `causal_offset.py`, `causal_pairs.py`, `silence_v2.py`, `augment.py` |
| **03** | [`src/03_lora_sft/`](src/03_lora_sft/) | Stage 1: Rank-64 LoRA SFT on all 354 Hibiki-Zero 3B linears with 2× entity/number weighting (Final Report Fig. 1) | `configs/v2_full.yaml`, `src/sarvam_lora_sft/` |
| **04** | [`src/04_weight_scaling/`](src/04_weight_scaling/) | Stages 2–3: WiSE-FT uniform (`×0.65`), depth (`×0.40`), & audio temperature (`T_a=0.6`) scaling (Final Report Fig. 1) | `1_lora_scaling/`, `2_per_module_scaling/`, `3_audio_temperature/` |
| **05** | [`src/05_rl_grpo/`](src/05_rl_grpo/) | Stage 4: Checkpoint-gated GRPO-style temporal RL (`RL u300`, `r=16`, `T_text=0.65`) (Final Report Fig. 1) | `rl/train.py`, `rl/rewards.py`, `rl/loss.py`, `configs/rl.env` |
| **06** | [`src/06_evaluation/`](src/06_evaluation/) | Unified 1,998-clip evaluation harness (MetricX-24, chrF++, MQM, intent, entities, LAAL, UTMOS/DNSMOS) (Final Report §V) | `run_eval.py`, `setup.sh` |
| **07** | [`src/07_mechanistic_audit/`](src/07_mechanistic_audit/) | Raw logit-lens emergence, head/layer ablation & residual geometry analysis (Final Report Fig. 2 & §III) | `plot_baseline_mi.py`, `plot_64clips_mi.py`, `mi_experiments/` |

---

## The Core Problem: Why Real-Time Hindi → English Is Hard

Hindi is **verb-final (SOV)**: tense, negation, and the predicate often arrive at the end of a clause, whereas English requires them early. Because the serving contract forbids retracting emitted audio (**no take-backs**), a streaming model cannot just translate greedily — it must decide **when it has heard enough to speak** while preserving numbers (`lakh`, `crore`, OTPs, PNRs, account digits), names, negations, and self-corrections.

![End-to-End Streaming Hindi→English S2ST Architecture](assets/architecture/end_to_end_architecture.png)

*End-to-end overview across **Stage A** (Part A corpus & Part B causal training-pair synthesis), **Stage B** (LoRA SFT, WiSE-FT scaling & checkpoint-gated GRPO RL), and **Stage C** (offline Hibiki-Zero 3B WebSocket serving at 12.5 Hz / 80 ms ticks).*

> *Note on adapter scaling notation:* In `V2`, LoRA uses `r = 64` with direct multiplier `α = 2` on `B·A` (per `moshi-finetune`), which is numerically equivalent to `α_eff = 128` under the standard `α/r` convention shown in the diagram.

---

## Part A: Verified Hindi Speech Data Engine (Mid-Term)

Public Hindi speech corpora rarely contain dense numeric entities (PNRs, OTPs, account numbers), self-repairs, or long multi-clause utterances matching the 10–60 s test sessions. We combined **three complementary sources** through a single standardized pipeline producing §5.2-compliant 24 kHz mono PCM-16 WAVs and JSONL manifests:

![Part A End-to-End Data Engine Architecture](assets/architecture/part_a_data_engine.png)

*Mid-Term Report Fig. 1 — Three audio sources (gated public corpora, volunteer recordings, and voice-cloned synthetic dialogues) pass through a unified preprocessing, Indic-Transcribe-Core ASR, Vakyansh CTC forced alignment, Cadence punctuation, and IndicTrans2 + SimAlign + DeepSeek v4.1 Flash monotone translation pipeline.*

### Corpus Composition (199.41 h / 40,732 clips)

| Source | Type | Clips | Hours | Role |
|---|---|---:|---:|---|
| IndicVoices-R | Real | 9,971 | 39.53 | Diverse spontaneous speech & conditions |
| MUCS Hinglish | Real | 5,867 | 21.90 | Code-mixing source (90% Hinglish) |
| Rasa | Real | 4,906 | 17.85 | Expressive speech & negations |
| IndicVoices | Real | 2,874 | 11.15 | Level-1 verbatim Indic speech |
| Shrutilipi | Real | 3,090 | 10.65 | Entity-dense news & negations |
| FLEURS | Real | 892 | 3.41 | Clean read benchmark speech |
| Kathbath | Real | 991 | 3.11 | Read Hindi with speaker diversity |
| Lahaja | Real | 599 | 2.33 | Multi-accent Indian Hindi |
| Volunteer Collection | Real | 312 | 2.98 | 99 consented speakers, 14 categories, mean `34.4 s` |
| Voice-Cloned (Natural LLM) | Synthetic | 6,435 | 47.38 | Spec+LLM phone-call dialogues, 3–5 entities, 1,834 self-repairs |
| Voice-Cloned (Template) | Synthetic | 2,385 | 20.61 | PNRs, OTPs, PINs, account digits, 7-tier `lakh`/`crore` amounts |
| Voice-Cloned (YouTube Transcripts) | Synthetic | 2,410 | 18.51 | Long-context conversational utterances |
| **Total** | **56.6% Real / 43.4% Synth** | **40,732** | **199.41** | **0.59 h under the 200 h Part A cap** |

### Closed-Loop Voice Cloning & Translation Selection

We benchmarked **IndicF5** vs **OmniVoice** on 120 paired clips (40 hard sentences × 3 accented Lahaja voices); **OmniVoice** won every metric (`0.957` vs `0.882` tolerant entity accuracy, `0.951` vs `0.922` WavLM similarity, `3.46` vs `2.84` UTMOS, `0.44` vs `2.61` RTF on T4; all `p ≤ 0.015`). Every generated clip runs through clause chunking (≤ 10 s), stereo-phase & silence gates, loopback ASR, WavLM similarity (`≥ 0.72`), and tempo checks (`[0.5, 1.8]`) with up to 4 retries. Full implementation lives in [`src/01_data_engine/voice_cloning/`](src/01_data_engine/voice_cloning/).

![Synthetic Audio Generation Pipeline](assets/architecture/synthetic_tts_pipeline.png)

For monotone English targets (`en_alt`), we evaluated 8 LLMs on 70 hard conversational cases (polysemy, conjunct verbs, idioms, pro-drop, passives, long-distance reordering) using normalized Kendall's τ and average lag with a **90% coverage guard**, selecting **DeepSeek v4.1 Flash** on the quality–lag Pareto front.

<p align="center">
  <img src="assets/results/midterm_llm_pareto.png" alt="LLM Selection Pareto Front" width="85%">
</p>
<p align="center">
  <img src="assets/results/midterm_voice_l1_diversity.png" alt="L1 Accent Diversity of 220 Reference Voices" width="75%">
</p>

*Full data engine documentation: [`data_card.md`](data_card.md) · [`src/01_data_engine/`](src/01_data_engine/)*

---

## Part B: Causal Training Pairs, Mechanistic Audit, Fine-Tuning & RL

![Part B Causal Architecture](assets/architecture/part_b_causal_architecture.png)

*Final Report Fig. 1 — Bulbul v3 synthesis (`shubh`, `en-IN`, 24 kHz, pace `1.0`, temp `0.7`), MFA 3.4.5 English alignment, SimAlign mBERT layer-8 word links, and the **Tight+** causal silence planner (80 ms Mimi grid) feed LoRA SFT → WiSE-FT scaling (`×0.65`, depth `×0.40`, audio `T=0.6`) → GRPO-style temporal policy refinement (`RL u300`).*

### 1. Alignment & Causal Scheduling (`src/02_causal_pairs/`)
- **Group-Disjoint 92/3/5 Splits:** 9,361 disjoint speaker / source-recording / base-voice groups (`37,515` train / `1,219` val / `1,998` test; `0` duplicated clips or WAVs).
- **MFA 3.4.5 vs LLM Forced Aligner:** `Qwen3-ForcedAligner-0.6B`'s 80 ms grid produced **48,169 zero-width English words** (`3.01%`, affecting `58.91%` of clips). Switching to **MFA 3.4.5** (`english_us_arpa` + G2P-expanded 33,262-word lexicon) aligned all **40,732 / 40,732** clips with **0 zero-width, overlapping, or out-of-bounds spans** (`99.993%` exact transcript match).
- **Rebuilt Hindi Aligner (`HindiAlignNew`):** Fixed 6 defects in the original character-CTC aligner across all 40,732 clips (`0` failures), lifting voiced-frame F1 proxy on 510 held-out clips from **`0.776` → `0.936`** (vs `0.825` for MFA IndicMFA).
- **Tight+ Causal Deadlines (`K=1`, `m=0.25 s`):** Explicit mBERT layer-8 SimAlign word links prevent any English word from preceding its linked Hindi content word (`0` early tokens across 34,682 planned pairs). Deficits are filled backwards through real gaps with a `4 s` start budget, `3 s` sentence/comma holds, `1 s` Hindi tail cap, and `5 ms` linear fades.
- **Hindi-Only Augmentation:** 1 clean + 2 augmented cached token copies per pair (`5–20 dB` SNR noise, gain, reverberation, telephone band-pass, dropouts, polarity flip). Time-stretching/shifting are disabled so causal deadlines stay exact.

### 2. Mechanistic Interpretability of Hibiki-Zero 3B (`src/07_mechanistic_audit/`)

![Logit-Lens Pipeline](assets/architecture/logit_lens_pipeline.png)

Teacher-forcing Base on **300 clips (10,040 content steps)** with a raw logit lens across all 28 temporal transformer layers revealed:
- **Late commitment:** Token agreement with the final layer jumps from `7.03%` at `L20` to `25.0% / 37.9% / 52.0%` at `L24 / L25 / L26` (median commitment layer **`L26`**).
- **Speak-or-wait readout forms at L27:** PAD-vs-content AUROC jumps `0.575 (L20) → 0.729 (L24) → 0.933 (L26) → 0.994 (L27)`.
- **L27 is causally critical:** Zeroing L27 attention raises NLL `2.66 → 4.59` (`49.4%` flips); ablating head **`L27 H06`** costs `+0.1015` nats vs `−0.0193` for control head `H14`.
- **Negative finding:** Numbers/entities do *not* commit measurably later, so entity errors are not a depth-of-computation problem. Comparing Sarvam's weights to upstream Kyutai Hibiki-Zero showed a high-rank temporal FFN update (`1,305 / 2,048` directions for 90% variance), explaining why LoRA needs careful coverage & scaling.

<p align="center">
  <img src="assets/results/attention_lag_entropy.jpeg" alt="Per-head median attention lag and entropy" width="62%">
</p>

### 3. Training Stages: LoRA SFT → WiSE-FT Scaling → GRPO-Style RL

1. **Stage 1 — LoRA SFT (`src/03_lora_sft/`):** Rank-64 LoRA (`α=2` direct multiply) on all **354 linear modules** (`148.63M` fp32 params, `4.75%` of backbone; embeddings, norms, and Mimi frozen), entity/number token weight `w = min(2, 1+n+e)`, AdamW OneCycle peak `3e-5`, `2,100` steps over `33,421` cached pairs. Checkpoint **`step 1,500`** was selected by decoding (not loss!).
2. **Stage 2 — Post-Hoc WiSE-FT Scaling (`src/04_weight_scaling/`):** Unscaled V2 overshot (`+0.73` MetricX, `+1.55 s` LAAL), with `0.65` of the gap already in the text stream. Scaling all adapters to **`s=0.65`**, the depth transformer to **`s=0.40`**, and lowering audio sampling temperature to **`T_a=0.6`** (keeping `T_text=0.8, top_k=250`) recovered quality and boosted UTMOS to **`3.96`** with zero extra serving cost.
3. **Stage 3 — Checkpoint-Gated GRPO Latency RL (`src/05_rl_grpo/`):** To eliminate the remaining `+0.65 s` LAAL built into the 4 s target start budget, we trained a **rank-16 temporal-only LoRA** (`112` linears, depth transformer frozen) on **7,998 train prompts** (`34.4 h`, `25%` prefixed noise, `G=4` rollouts/clip) with pause-unit checkpoint rewards (`R1` prefix chrF vs deadlines, `R2` negation match, `R3` entity recall, `R4` full chrF++, `R5` gated end offset + length/repetition/filler/pause guards) and audio-only `k3` KL (`β=0.02`, lr `3e-6`, seed `20261204`). Submitted checkpoint: **update 300 at `T_text=0.65`, `T_a=0.6`, `top_k=250`**.

![Streaming Checkpoint-Gated GRPO Pipeline](assets/architecture/rl_grpo_pipeline.png)

---

## Results on the 1,998-Clip Held-Out Test Split

All models were evaluated on the identical **1,998-clip held-out Part A test split** (`1,408` real, `590` synthetic; **Table II** of the [Final Report](docs/final_report.pdf)). Positive `Δ` means better; 95% CIs are paired clip bootstraps (1,000 resamples).

| Metric | Better | Base | V1 | V2 unscaled | V2 ×0.65 | **V2 ×0.65 (+dep040) + T=0.6** | **RL u300 (submitted)** | Δ (Scaled Best vs Base) [95% CI] |
|---|:-:|---:|---:|---:|---:|---:|---:|---|
| **T1** MetricX-24 | ↓ | 7.66 | 9.09 | 8.39 | 7.77 | **7.48** | 7.52 | `+0.18 [0.04, 0.31]` |
| **T2** chrF++ | ↑ | 62.07 | 61.22 | 61.95 | 64.47 | 65.10 | **65.28** | `+3.04 [2.80, 3.77]‡` |
| **T3** MQM errors / 100w | ↓ | 61.9 | 69.3 | 59.0 | 56.6 | 55.0 | **54.7** | `+6.9 [4.9, 8.8]` |
| **T3** Critical-error rate | ↓ | 0.693 | 0.741 | 0.666 | **0.647** | **0.647** | **0.647** | `+0.046 [0.022, 0.068]` |
| **I1** Intent pass rate | ↑ | 0.317* | 0.262* | 0.399 | 0.428 | **0.434** | 0.407 | `+0.116* (+0.075 [0.049, 0.101])` |
| **I2** NLI contradiction | ↓ | 0.360 | 0.349 | **0.317** | 0.327 | 0.319 | 0.320 | `+0.041 [0.018, 0.065]` |
| **I3** Negation flip rate | ↓ | 0.293 | 0.285 | 0.287 | 0.271 | **0.240** | 0.297 | `+0.053 [0.007, 0.100]` |
| **E1** Entity recall | ↑ | 0.560 | 0.551 | 0.537 | 0.583 | 0.601 | **0.604** | `+0.041 [0.028, 0.053]` |
| **E2** Entity precision | ↑ | 0.613 | 0.619 | 0.628 | 0.657 | 0.664 | **0.674** | `+0.051 [0.019, 0.088]` |
| **L1** LAAL (s) | ↓ | 3.89 | **3.51** | 5.44 | 4.72 | 4.54 | **3.76** | `−0.65 [−0.73, −0.57]` |
| **L2** End offset (s) | ↓ | 2.10 | 2.02 | 3.58 | 2.93 | 2.76 | **1.93** | `−0.66 [−0.78, −0.54]` |
| **L3** Context lag (s) | ↓ | 2.30 | **2.03** | 3.82 | 3.04 | 2.85 | 2.08 | `−0.55 [−0.62, −0.48]` |
| **A1** UTMOS | ↑ | 3.81 | 2.95† | 3.71 | 3.83 | **3.96** | **3.96** | `+0.15 [0.14, 0.16]` |
| **A2** DNSMOS | ↑ | 3.37 | 3.31† | 3.32 | 3.40 | **3.42** | **3.42** | `+0.046 [0.042, 0.051]` |
| **A3** Long pauses / min | ↓ | 3.75 | 4.91 | 4.76 | 2.36 | 2.29 | **1.55** | `+1.46 [1.30, 1.61]` |

*\*Judge hit rate limits on 227 Base and 368 V1 clips (scored as fails); over the 1,760 clips judged in both Base and Scaled Best, the paired gain is `+0.075 [0.049, 0.101]`. `†`V1 eval contained a click artefact (re-measured UTMOS ≈ `3.67`). `‡`Interval is for sentence-level chrF++ (`+3.3`).*

### Latency–Accuracy Frontier

![Latency vs MetricX and Intent on Test and Validation Scale Sweep](assets/results/final_latency_metricx_intent.png)

![Per-Clip LAAL Distribution and Quartile Gains](assets/results/final_per_clip_latency.png)

![RL u300 Latency-Accuracy Frontier vs V2 Scaled Best](assets/results/final_rl_frontier.png)

### Entity & Number Error Breakdown (Table III)

| Category (test) | N | Base | V2 ×0.65 (+dep040) + T=0.6 | Δ vs Base [95% CI] | RL u300 |
|---|---:|---:|---:|---|---:|
| **Amounts** (incl. `lakh`/`crore`) | 227 | 0.419 | **0.674** | **`+0.256 [0.178, 0.335]`** | 0.661 |
| **Digit strings** | 273 | 0.245 | **0.436** | **`+0.190 [0.122, 0.254]`** | 0.388 |
| **Products** | 67 | 0.343 | **0.493** | `+0.149 [0.017, 0.275]` | 0.343 |
| **Names** | 1,067 | 0.642 | 0.679 | `+0.037 [0.012, 0.063]` | **0.683** |
| **Places** | 813 | 0.807 | 0.838 | `+0.031 [0.001, 0.058]` | **0.845** |
| **Organisations** | 1,095 | 0.558 | 0.574 | `+0.016 [−0.015, 0.048]` | **0.579** |
| **Dates and times** | 926 | 0.636 | 0.635 | `−0.001 [−0.028, 0.026]` | **0.671** |
| **Numbers** | 1,158 | 0.364 | **0.390** | `+0.026 [−0.005, 0.056]` | 0.387 |

![Entity and Number Error Analysis](assets/results/entity_error_analysis.png)

*Semantic roles ("who did what to whom") remain the dominant intent failure (`49.1%` vs `56.6%` Base; 30-clip audit: `47%` rare/misheard words, `27%` role swaps, `13%` genderless pronouns, `13%` strict judge phrasing).*

---

## Repository Structure

```text
inter-iit-sarvam-s2st/
├── README.md                          # Project showcase, code architecture & verified results
├── TRAINING.md                        # Full reproducible training recipe & pinned revisions
├── model_card.md                      # HF-style model card (Hibiki-Zero 3B + LoRA + RL u300)
├── data_card.md                       # Part A dataset card (199.41 h, §5.2 schema, splits)
├── LICENSE                            # Competition IP & non-redistribution notice (PS §10)
├── .gitignore / .gitattributes        # Clean ML repo hygiene & LF normalization
├── docs/
│   ├── PLAN.md                        # Repository organization plan
│   ├── problem_statement.pdf          # Official Sarvam Inter-IIT PS
│   ├── midterm_report.pdf             # Mid-Term Report
│   ├── final_report.pdf               # End-Term Report
│   ├── container_info.txt             # Gate G1 offline container spec & PASS 3/3 report
│   ├── hf_links.txt                   # Pinned Hugging Face artifact revisions
│   ├── dataset_splits/                # Group-disjoint split spec & pipeline guide
│   └── guides/                        # Mid-term → end-term diff & MFA alignment report
├── assets/
│   ├── architecture/                  # Extracted report & system architecture diagrams
│   └── results/                       # Final Report Figs. 3–5, Fig. 8 & Mid-Term plots
└── src/
    ├── 01_data_engine/                # Mid-Term Figs. 1 & 3 + Final §II-D
    │   ├── filtration_and_scraping/   # Public corpus scraping & gated filtration notebooks
    │   ├── tts_corpus_builder/        # YouTube transcript & entity-rich text corpus builder
    │   ├── voice_cloning/             # OmniVoice synthesis, 220-voice bank, spec+LLM & QC loop
    │   ├── core_pipeline/             # ASR, Vakyansh CTC, Cadence, IndicTrans2 + §5.2 validator
    │   └── hindi_aligner/             # Rebuilt HindiAlignNew CTC aligner
    ├── 02_causal_pairs/               # Final Fig. 1: Bulbul v3, MFA 3.4.5, Tight+, augmentation
    ├── 03_lora_sft/                   # Final Fig. 1 Stage 1: Version 2 rank-64 LoRA SFT
    ├── 04_weight_scaling/             # Final Fig. 1 Stages 2–3: WiSE-FT ×0.65, dep ×0.40, T_a=0.6
    ├── 05_rl_grpo/                    # Final Fig. 1 Stage 4: GRPO-style temporal RL u300
    ├── 06_evaluation/                 # Held-out 1,998-clip evaluation harness
    └── 07_mechanistic_audit/          # Final Fig. 2 & §III: Logit-lens & ablation analysis
```

> **Note:** Audio files (`.wav`), model weights (`.safetensors`, `.pt`, `.sqsh`), massive JSONL manifests, API keys, and volunteer PII consent CSVs are intentionally excluded from this GitHub repository (see [`.gitignore`](.gitignore) and [`docs/hf_links.txt`](docs/hf_links.txt)).

---

## Quickstart & Reproducibility

Every stage is documented end-to-end in [`TRAINING.md`](TRAINING.md). Summary commands:

```bash
# 1. Part A Data Engine & Voice Cloning
cd src/01_data_engine/core_pipeline && uv sync && uv run pytest
cd ../voice_cloning && uv sync && uv run pytest

# 2. Part B English Forced Alignment (MFA 3.4.5)
cd ../../02_causal_pairs/mfa_alignment && bash setup.sh

# 3. Stage 1: LoRA SFT Version 2 (rank 64, Tight+ causal pairs)
cd ../../03_lora_sft && bash setup.sh && uv run pytest

# 4. Stage 2: Post-hoc WiSE-FT Scaling (×0.65, depth ×0.40, audio T=0.6)
cd ../04_weight_scaling
# See README.md for 1_lora_scaling/, 2_per_module_scaling/, 3_audio_temperature/

# 5. Stage 3: Latency RL (RL u300, rank 16 temporal-only, T_text=0.65)
cd ../05_rl_grpo
# See configs/rl.env and TRAINING_RL.md / scripts/

# 6. Evaluation Harness (held-out 1,998-clip test split)
cd ../06_evaluation && bash setup.sh
# See README.md for run_eval.py invocation
```

### Offline Container Verification (Gate G1)

From [`docs/container_info.txt`](docs/container_info.txt):
- **Endpoint:** `0.0.0.0:8000`, WebSocket `/ws`, `GET /health` (`HTTP 200` in **`8.0 s`**)
- **Format:** 24 kHz mono `pcm_s16le`, `80 ms` (`3,840 B`) frames, `HF_HUB_OFFLINE=1`, zero external network or cascades
- **Official Check (`2026-12-05`):** **PASS (3/3 sessions: `check-01`, `check-02`, `check-03`)**
- **Serving Model:** Merged `V2 ×0.65 (+dep040) + RL u300` (`models/u300_t065`, text `T=0.65`, audio `T=0.6`, `top_k=250`)

---

## Limitations & Key Learnings

1. **Single training run per configuration**; pilots are 300-step runs on 200 clips.
2. **Flat 4 s start budget** binds for the median target and builds a `1.27×` length expansion into Version 2 targets (future work: conditional start budget scaling with opening-clause reordering distance).
3. **Base was not decoded at matched latency** on the test set; part of the accuracy gain from waiting could be reachable by decoding temperature alone.
4. **Aligner & planner checks** are audio-grounded proxies without human gold word timestamps.
5. **RL reward proxy gap:** `chrF` (used in rewards & early stopping) missed MetricX regressions until MetricX was added to checkpoint selection; `RL u300` is also one run and raised negation flips on test (`0.240 → 0.297`) despite its negation reward.
6. **In-domain test split:** Held-out Part A splits share the voice-cloning pipeline on their synthetic portion; real-world hidden evaluation remains the definitive test.
7. **Validation loss ≠ streaming quality:** `Version 1`'s validation loss dropped smoothly to `1.88` while its decoded outputs regressed sharply (`MetricX 9.09` vs Base `7.66`). Always select checkpoints by decoding.

Full hypothesis ledger (**H1–H22**) is available in Appendix Table XXIII of [`docs/final_report.pdf`](docs/final_report.pdf).

---

## License & Compliance

This repository contains **source code, configs, tests, documentation, and architecture/result figures** only. Per Sarvam Inter-IIT Problem Statement §10.3–§10.5, **Sarvam API outputs, the base checkpoint, and derived weights are not redistributed here**, and submitted competition code IP is held by Sarvam AI. Upstream public datasets and open-weight models retain their respective licenses (see [`LICENSE`](LICENSE) and [`data_card.md`](data_card.md)).

## Citation

```bibtex
@misc{vanistream_sarvam_s2st_2026,
  title  = {VaniStream: Real-Time Hindi--English Speech-to-Speech Translation with Causal Training Pairs, MFA 3.4.5 Alignment, LoRA Weight Scaling, and Checkpoint-Gated GRPO on Hibiki-Zero 3B},
  author = {Team VaniStream},
  year   = {2026},
  note   = {Inter-IIT Tech Meet 15.0 -- Sarvam AI High-Prep Problem Statement}
}
```
