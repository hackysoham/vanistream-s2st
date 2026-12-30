# Mid-Term vs. End-Term Submission Diff Guide (Team VaniStream)

This guide compares what was submitted at **Mid-Term** (Part A only) against what must be **changed/updated from Mid-Term** and what must be **added brand-new for End-Term** per [end_term_submission_guidelines.md](file:///E:/sarvam/end_term_submission_guidelines.md) and the Problem Statement (§3, §5, §8–§9).

---

## Side-by-Side Overview

| Deliverable Area | Mid-Term Submission (20 pts) | End-Term Submission (80 pts: 70 KPI + 10 Report/Slides) | Action Needed |
|---|---|---|---|
| **Part A Dataset (HF + Manifest)** | Private HF repo (`<= 200 h`, `40,732` clips) + §5.2 `.jsonl` manifest | **Updated/finalized** HF Part A repo + **exact commit hash** used for training + `dataset/manifest.jsonl` + `dataset/hf_links.txt` | **MODIFY / VERIFY** |
| **Data-Pipeline Code** | Initial Part A scripts (Hindi aligner v1, translation v1, ingestion) + Mid-Term Git hash | **Updated** data-pipeline code (`hindi_aligner` CTC fixes, `translation_pipeline_v2`, `92/3/5` splits) inside frozen End-Term Git repo | **MODIFY** |
| **Report** | `midterm_report.pdf` (`<= 4` pages + `1`p refs; Part A only) | `report/final_report.pdf` (`<= 8`p body + `2`p refs + `4`p appendix; Part A recap + full Part B training/eval/latency–accuracy/errors) | **REWRITE / EXPAND** |
| **Part B Training-Pair & Training Code** | *Not in Mid-Term* | `code/data_pipeline/{mfa_alignment, translation_pipeline/full_t2t_h100}`, `code/training/{sarvam_lora_sft, lora_scaling, rl, evaluation}`, `code/analysis/`, `code/report_source/` | **STAGED** *(final RL `1,998`-clip artifacts pending)* |
| **Cards & Frozen Git Metadata** | *Not required standalone* | `code/TRAINING.md`, `code/model_card.md`, `code/data_card.md`, `code/git_commit.txt` | **ADD NEW** |
| **Training Logs, Pair Manifests & Scores** | *Not in Mid-Term* | `code/training_artifacts/` (logs, pair manifests with Part A IDs + target text + `bulbul:v3` settings, before/after scores) | **ADD NEW** |
| **Fine-Tuned Model Weights (HF)** | *Not in Mid-Term* | Private HF repo (shared with Sarvam) + exact RL commit SHA in `dataset/hf_links.txt` | **ADD NEW** |
| **Streaming Docker Container** | *Not in Mid-Term* | Offline container (`port 8000 /ws`, `/health < 300s`, no cascades) + `container/container_info.txt` | **ADD NEW** |
| **Slides & Live/Fallback Demo** | *Not in Mid-Term* | `presentation/slides.pdf` (`<= 12` slides) + live demo (+ optional `presentation/demo.mp4` `<= 3 min`) | **ADD NEW** |

---

## 1. What Needs to Be Changed From Mid-Term Submission

### 1.1 Final Part A Dataset & Hindi Word Alignments (`dataset/` + HF)
Mid-Term submitted `<private-hf-org>/sarvam-midterm-dataset` (`199.41 h`, `40,732` clips, `d2d8f9ed6157fc824a93c227bed1e1160d3a2896`). Post-Mid-Term rules explicitly allow updating Part A records before End-Term training, provided **all §3 Part A rules (`<= 200 h`, mono 16-bit `24 kHz` WAV, `<= 60 s`, verbatim IndicVoices Level 1 transcripts, no empty `source` fields)** remain satisfied:
- **Reconcile Post-Mid-Term Hindi Realignment (`hindi_aligner` -> `cshravan678/HindiAlignNew`):** After Mid-Term, `sarvam_hp-feature-hindi-aligner` fixed `blank_id=0` CTC calibration, target-index mapping, IEEE-754 boundary tolerance, OOV leakage guards, and `char` boundary mode (`manifest_realigned.jsonl`). Confirm whether `<private-hf-org>/sarvam-midterm-dataset` was pushed to a newer commit hash containing the realigned `hi_words`; **pin the exact HF revision actually used for your final SFT/RL training** in `dataset/hf_links.txt` and export `dataset/manifest.jsonl` (`§5.2` schema) from that exact commit (**Gate G3**).
- **Retain `en_alt` & Units Consistency:** Ensure every record retains speaker units (`lakh`, `crore`), numbers/disfluencies, and matches the `Lorav9T/sarvam-hi-en-s2st` (`f7c0f198`) variant mapping (`29,283` `en_text` + `11,449` `en_alt`) if `en_alt` was added after Mid-Term.

### 1.2 Updated Data-Pipeline Code (`code/data_pipeline/`)
Replace the Mid-Term snapshot of data scripts with the finalized reproducible codebase:
- **Updated:** `hindi_aligner` (with CTC calibration & OOV fixes) and `translation_pipeline_v2` (resumable IndicTrans2 + QA checks).
- **Merged into Single Frozen Git Commit (`code/git_commit.txt`):** Unlike Mid-Term's Part-A-only repo hash, End-Term freezes **one Git repo + commit hash** containing both Part A data-pipeline code and Part B training-pair / training code. *(Double-check whether any Mid-Term ingestion/OmniVoice/Bulbul-generation scripts live outside `e:\sarvam` and copy them into `code/data_pipeline/` before freezing.)*

### 1.3 Report Transformation (`midterm_report.pdf` → `report/final_report.pdf`)
- **Length & Template Change:** Expands from `<= 4` pages (`+1` ref) to **`<= 8` pages main body (`+2`p refs + `4`p appendix)**. Change the template `report-kind` from `"Mid-Term Report"` to `"End-Term Report"` under **Team VaniStream**.
- **Content Shift:** Compress Part A corpus construction into a **brief Section I recap** (`199.41 h`, `8` corpora + volunteer + OmniVoice) + explicitly note any post-Mid-Term Part A updates (`hi_words` realignment, `en_alt` pairing). Dedicate the main body to **Part B** (required by §1.4 & §4):
  1. Training-pair construction (`bulbul:v3` `shubh` `en-IN` `pace=1.0`, `temperature=0.7`, `MFA 3.4.5` alignment, `silence_v9` scheduling & policy justification).
  2. Fine-tuning methodology (`v7 -> v9 -> ×0.65 / dep040 @ 0.6 -> Dr. GRPO RL`) & **mandatory before-vs-after scores vs. unchanged base checkpoint** (Base, `v9_best`, & RL `u250` dev gains staged in `code/report_source/draft10.typ`; final `1,998`-clip RL test column `TODO`).
  3. **Latency–accuracy trade-off analysis** (`LAAL`, `Start Offset`, `L3` vs. `MetricX`, `chrF++`, `MQM`, `I1`).
  4. **Entity, number & intent error breakdown** (names, places, orgs, `lakh`/`crore`, OTP/account digits, dates, negations, self-corrections).

---

## 2. What Needs to Be Added as Brand-New End-Term Deliverables

None of the items below existed at Mid-Term; **every one is mandatory** (except the optional fallback video):

1. **Streaming WebSocket Docker Container + `container/container_info.txt` (Gate G1 — mandatory for all 70 KPI pts):**
   - Built offline (no network access, weights bundled inside), serving `0.0.0.0:8000` `/ws` and `GET /health` (`< 300 s`), reading `80 ms` (`3,840 B`) 24 kHz mono PCM16, handling `input_end`/`valid_samples`, and emitting `session_complete` within `30 s` — with **zero external ASR/MT/LLM/TTS cascades**.
   - Must pass Sarvam's official **Container Check**; submit Docker registry digest or `.tar` reference in `container/container_info.txt`.
2. **Fine-Tuned Model Weights on Private Hugging Face (`dataset/hf_links.txt`) (Gate G2):**
   - Private HF weights repo shared with Sarvam containing the final post-RL weights (`model.safetensors` / adapters + `config.json` + `LM_GEN_OVERRIDE.json` if `temp=0.6`) and its exact 40-char commit SHA.
3. **Part B Training-Pair, Fine-Tuning & Evaluation Code (`code/`):**
   - `code/data_pipeline/mfa_alignment/`: `MFA 3.4.5` (`english_us_arpa` + G2P) alignment of all `bulbul:v3` English targets.
   - `code/data_pipeline/dataset_splits/`: Speaker-disjoint `92/3/5` (`37,515 / 1,219 / 1,998`) splitting scripts & metadata.
   - `code/training/sarvam_lora_sft/`: `text_mfa_map`, SimAlign `build_align_map`, `silence_v9` causal scheduler, seeded Hindi-only `DynamicAugmenter`, `2x` entity/number CE loss, and fused-QKV LoRA `v7`/`v9` trainer.
   - `code/training/lora_scaling/`: Uniform (`×0.65`) and per-module (`dep040` + `temp 0.6`) scaling & calibration scripts.
   - `code/training/rl/`: Checkpoint-gated Dr. GRPO + DAPO post-SFT RL codebase *(staged from `rl_source/`; cluster logs & final RL artifacts `TODO`)*.
   - `code/training/evaluation/`: 14-metric official `s2st_eval` suite.
4. **Training Logs, Pair Manifests & Before/After Scores (`code/training_artifacts/`) (Gate G2):**
   - Training logs (`v9_sft/the Final Report tables` already staged; add RL logs once complete).
   - Staged training-pair manifests listing **Part A record ID**, **target text used**, and **Bulbul settings** (`v9_sft/manifests/train.jsonl` & `val.jsonl` already staged; add RL pair/rollout manifests).
   - Official `1,998`-clip before-vs-after evaluation comparison (`Base` vs. `SFT`/`dep040 @ 0.6` staged; `Final RL` `TODO`).
5. **Mandatory Model, Data & Training Cards (`code/`) (§1.3):**
   - `code/TRAINING.md`, `code/model_card.md`, `code/data_card.md` (already generated in `deliverables/code/`; update post-RL metrics, HF/Git hashes, and any Part A corpus adjustments before zipping).
   - Explicitly declare all open-weight models, source corpora & licenses (`CC BY-NC-SA 4.0`), and closed/paid APIs (`bulbul:v3`, `DeepSeek v4.1 Flash`, judge APIs).
6. **Frozen Git Commit Metadata (`code/git_commit.txt`) (§1.3 & §3 Reproducibility):**
   - Exact repository URL + frozen `git rev-parse HEAD` commit SHA capable of reproducing your data and training runs if audited.
7. **Presentation Deck & Optional Fallback Demo (`presentation/`) (§1.5):**
   - `presentation/slides.pdf` (`<= 12` slides, 10-min talk + 5-min Q&A + live Hindi→English real-time demo).
   - `presentation/demo.mp4` (optional, ungraded, `<= 3` min fallback if live demo fails).
8. **Clean Final Submission Archive (`vanistream_endterm_submission.zip`) (§2 Strict Extra-Files Rule):**
   - Top-level must contain **only** `report/`, `presentation/`, `container/`, `code/`, and `dataset/` — strip helper staging guides (`README.md`, `REMAINING_DELIVERABLES_GUIDE.md`, `MIDTERM_VS_ENDTERM_CHANGES.md`) and cache files prior to zipping. Also confirm zero unexecuted `[TODO]` placeholders remain in any `.md`/`.txt`/report files before creating the final archive.
