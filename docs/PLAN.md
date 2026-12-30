# GitHub Repository Organization Plan — Sarvam Inter-IIT Tech Meet 15.0 (Team VaniStream)

> **For agentic workers:** Organized using the `superpowers:writing-plans` structure with parallel subagent tasking and a CodeRabbit-style hygiene review gate. Original files in `e:\sarvam` are NEVER deleted or modified; only curated, GitHub-safe copies are placed in `e:\sarvam\inter-iit-sarvam-s2st\`.

**Goal:** Assemble a clean, self-contained, publication-grade GitHub repository folder (`e:\sarvam\inter-iit-sarvam-s2st\`) showcasing Team VaniStream's Real-Time Hindi→English Speech-to-Speech Translation system (Part A Data Engine + Part B Hibiki-Zero 3B LoRA SFT, WiSE-FT Scaling, Mechanistic Audit, and GRPO-style Latency RL).

**Architecture:** Organize source code chronologically and functionally under `src/` (`part_a_data_engine`, `part_b_training_pairs`, `part_b_training`, `evaluation`, `experiments`), place extracted PDF diagrams and rendered report figures under `assets/`, store authoritative PDFs and metadata under `docs/`, keep compact training evidence/provenance under `the Final Report tables`, and ground `README.md`, `TRAINING.md`, `model_card.md`, and `data_card.md` strictly in `docs/final_report.pdf` and `sarvam Mid Term (6).pdf`.

**Tech Stack:** Python 3.12, PyTorch 2.9.1, Moshi / Hibiki-Zero 3B, Mimi codec, LoRA, Dr. GRPO / policy gradient, MFA 3.4.5, Vakyansh CTC (`HindiAlignNew`), Cadence, IndicTrans2, SimAlign, OmniVoice, Bulbul v3, uv, pytest, Git/GitHub.

**Specs:**
- Problem Statement: `07f9db00-d520-4487-b404-c1120f1945a9_Sarvam_Inter-IIT_Problem_Statement.pdf`
- Mid-Term Report: `sarvam Mid Term (6).pdf`
- Final Report: `docs/final_report.pdf`

## Global Constraints
- Zero deletions or edits to any pre-existing file/folder in `e:\sarvam`.
- No audio files (`.wav`), model weights (`.safetensors`, `.pt`, `.sqsh`), or massive manifests (`> 5 MB` JSONL/JSON blobs, `.wandb` binaries) committed to Git.
- No secrets, API keys, `.env` files, or PII (specifically exclude `volunteer_conset_for_manual_collection.csv`).
- No unresolved Git merge conflicts (`<<<<<<<`, `=======`, `>>>>>>>`).
- All reported metrics in `README.md`, `model_card.md`, `data_card.md`, and `TRAINING.md` must match `docs/final_report.pdf` and `sarvam Mid Term (6).pdf` (do NOT reuse stale draft figures like `"RL target (TODO final)"` or outdated 50-record eval numbers).
- Honor PS §10.3–§10.5 (no redistribution of Sarvam API outputs or base checkpoint weights; note competition IP notice).
- Note: Standalone `coderabbit` CLI is not installed in this environment, so `.coderabbit.yaml` is not hand-written (per `coderabbit-config` rules); instead, a full CodeRabbit-style review check (secrets, PII, broken links, conflict markers, dead caches, metric consistency) is executed as Task 5.

## Review Focus
1. **Stale/conflicting documentation:** `VaniStream/code/model_card.md` contains merge conflict markers and outdated 50-clip metrics — rewritten cleanly from `docs/final_report.pdf`.
2. **PII / secret leakage:** Scan all copied files for `volunteer_conset`, real `.env`, tokens (`hf_`, `sk-`, API keys), and confirm exclusion.
3. **Repository bloat:** Exclude `__pycache__`, `.pytest_cache`, `*.pyc`, `*.egg-info`, `*.wandb`, `.pt`, `.safetensors`, `.wav`, and duplicate multi-MB raw logs; verify total size stays lean for GitHub.
4. **Broken relative links/images:** Every markdown image and file link inside `README.md`, `TRAINING.md`, `model_card.md`, and `data_card.md` must resolve to an existing file inside `inter-iit-sarvam-s2st/`.
5. **Non-destructive guarantee:** Confirm original `e:\sarvam` files remain untouched.

---

## Tasks

### Task 1: Extract & curate architecture diagrams and result figures (`assets/`)
- Copy crisp existing diagrams from `assets/figures/` (`Architecture_EndTerm.png`, `fig_rl_checkpoint_grpo.png`, `fig_entity_error_analysis.png`).
- Extract embedded native-resolution diagrams from `sarvam Mid Term (6).pdf` (Fig. 1 Data Engine, Fig. 3 Synthetic TTS Pipeline, Fig. 4 ASR Selection, Fig. 5 LLM Pareto, Fig. 6 Speech Styles, Fig. 7 Voice L1 Diversity) and `docs/final_report.pdf` (Fig. 1 Part B Architecture, Fig. 2 Logit-Lens Pipeline, Fig. 8 Attention Lag & Entropy).
- Render cropped 250 DPI PNGs of Final Report Fig. 3 (test latency vs MetricX/intent + scale curve), Fig. 4 (per-clip LAAL & quartile gains), and Fig. 5 (RL frontier vs V2 scaled) from `docs/final_report.pdf`.
- Exclude stale `fig_latency_accuracy_tradeoff.png` (contains `"TODO final"`).

### Task 2: Copy & organize codebase + docs + compact logs (`src/`, `docs/`, `the Final Report tables`)
- Use a Python organizer script (deterministic, reproducible, skips caches/secrets/PII/bulky binaries) to populate:
  - `src/01_data_engine/{data_pipeline,notebooks,voice_generation,tts_corpus_builder,hindi_aligner}`
  - `src/02_causal_pairs/{*.py,mfa_alignment,dataset_splits}`
  - `src/03_lora_sft/{lora_sft_v2,lora_sft_v1,weight_scaling,rl_grpo}`
  - `src/06_evaluation/`
  - `src/07_mechanistic_audit/{mechanistic_interpretability,speculative_decoding}`
  - `docs/{problem_statement.pdf,midterm_report.pdf,final_report.pdf,container_info.txt,hf_links.txt,dataset_splits/,guides/}`
  - `the Final Report tables` (compact summaries, CSV/MD result tables, provenance JSONs, `MANIFEST_sha256.tsv`, `README.md`)

### Task 3: Author flagship `README.md` and GitHub metadata (`.gitignore`, `.gitattributes`, `LICENSE`)
- Showcase problem motivation (SOV verb-final Hindi, no take-backs, entities/lakh/crore), full Part A & Part B architecture diagrams, key verified tables (Part A corpus composition, Final Report Table II held-out 1,998-clip test results with 95% CIs, Table III entity/intent breakdown, mechanistic audit summary), clean directory tree, quickstart/reproducibility commands, container check PASS summary, and limitations.
- Add clean `.gitignore`, `.gitattributes`, and `LICENSE` (with PS §10.5 IP attribution note).

### Task 4: Reconcile `TRAINING.md`, `model_card.md`, and `data_card.md`
- Remove all merge conflict markers, outdated 50-record eval claims, and incorrect architecture descriptions.
- Align every hyperparameter, dataset revision, model revision, seed, loss weight, scaling factor (`×0.65`, depth `×0.40`, audio `T=0.6`, RL `u300` text `T=0.65`), and metric strictly with `docs/final_report.pdf` and `sarvam Mid Term (6).pdf`.

### Task 5: CodeRabbit-style hygiene, secret/PII, size, and link verification
- Delegate an independent read-only review subagent to audit `e:\sarvam\inter-iit-sarvam-s2st\` for:
  - Secrets / tokens / `.env` / PII leakage
  - Merge conflict markers or broken UTF-8
  - Stale/inconsistent numbers vs Final Report Table II
  - Large files (`> 2 MB`), cache junk, `.wav`/`.pt`/`.safetensors`
  - Every relative markdown link and image path in root docs resolving on disk
- Fix any issues discovered before reporting completion.
