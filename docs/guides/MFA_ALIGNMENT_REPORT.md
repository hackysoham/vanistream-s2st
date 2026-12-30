# English Forced Alignment Pipeline & Corpus Audit (`MFA 3.0 + G2P`)

> **Artifacts & Scripts:**
> - Alignment Notebooks & Package: [mfa_align_kaggle_sarvam.ipynb](file:///e:/sarvam/mfa_align_kaggle_sarvam.ipynb), [mfa_alignment/README.md](file:///e:/sarvam/mfa_alignment/README.md), [pipeline.py](file:///e:/sarvam/mfa_alignment/src/sarvam_mfa_alignment/pipeline.py), [normalize.py](file:///e:/sarvam/mfa_alignment/src/sarvam_mfa_alignment/normalize.py), [mfa.py](file:///e:/sarvam/mfa_alignment/src/sarvam_mfa_alignment/mfa.py)
> - Raw Alignment Output: [combined_alignments.jsonl](file:///e:/sarvam/combined_alignments.jsonl) (`40,732` records)
> - Analysis & Plotting Script: [plot_mfa_alignments.py](file:///e:/sarvam/plot_mfa_alignments.py)
> - Summary JSON: [mfa_metrics_summary.json](file:///e:/sarvam/mfa_alignment_figures/mfa_metrics_summary.json)

---

## 1. Aligner Identity & Pipeline Architecture

The alignment pipeline uses **Montreal Forced Aligner (`montreal-forced-aligner`, MFA 3.0 HMM-GMM + Kaldi)** with the **`english_us_arpa`** acoustic and Phonetisaurus WFST Grapheme-to-Phoneme (**G2P**) models — **not** an LLM/Whisper/CTC neural aligner.

### Why MFA 3.0 + G2P Instead of Neural CTC Aligners?
Per McAuliffe et al. (2026), CTC/ASR forced aligners suffer systematic frame collapse and uninterpolated silence gaps (`110.04 ms` mean word-boundary error on TIMIT for WhisperX, `78.24 ms` for NeMo, `43.06 ms` for MMS), whereas MFA 3.0 (`english_us_arpa` with LDA, SAT, and pronunciation/silence probability modeling) achieves **`19.93 ms` mean boundary error on TIMIT (`66.50% <= 25 ms`) and `21.75 ms` on Buckeye (`70.16% <= 25 ms`)**. Because our Part A corpus contains Indian proper nouns, Hinglish loanwords, and numeric entities (`lakh`/`crore`, OTPs, account numbers), dynamic WFST G2P prevents out-of-vocabulary word drops before silence scheduling (`part1_gpu_schedule`) and 80 ms CPU splicing (`part2_cpu_splice`).

### End-to-End Stage Flow (`mfa_align_kaggle_sarvam.ipynb` & `sarvam_mfa_alignment`)
1. **Strict 1-to-1 Manifest Join (`samplergugu/sarvam-checkpoint-ft-pairs` x `hackysoham/Audio_files_silence`):**
   - Loads English target WAVs (`audio_en`, head-trimmed by Bulbul `v3` synthesis) and canonical English transcripts (`en_text`), verifying an exact 1-to-1 join across all `40,732` IDs partitioned into 9 shards (`part_0..part_7`: 5,000 clips each; `part_8`: 732 clips).
2. **Audio Standardization (`ffmpeg`):**
   - Converts target WAVs to `16 kHz` mono PCM16, measures exact clip duration (`en_dur_s`), and writes paired `.lab` files per utterance.
3. **Rule-Based Spoken-Form Normalization (`normalize.py`):**
   - Applies ASCII folding (`unidecode`), expands currency (`$5`), percentages (`%`), `HH:MM` clock times, ordinals (`1st`, `2nd`), decimals, and integers via `num2words` into space-separated lowercase alphabetic tokens (`words_norm`) matching `english_us_arpa` orthography.
   - *Cluster Refactor Fix:* The initial Kaggle notebook replaced `"$"` with `" dollars "` (converting `$5` into `"dollars five"`), whereas the production cluster package (`sarvam_mfa_alignment/normalize.py`) fixed this to `r"\1 dollars"` (`"five dollars"`), replaced the Kaggle `su mfauser` root workaround with non-root execution, added `python-dotenv` auth loading, and capped worker concurrency (`--jobs 4`).
4. **Zero-OOV Dictionary Construction (`mfa g2p`):**
   - Extracts every unique word in `words_norm` across the corpus (`33,262` unique words) and generates `g2p_english_us_arpa.dict` using Phonetisaurus WFST G2P so **every normalized token receives ARPAbet pronunciations**.
5. **Two-Pass Forced Alignment & Verification (`mfa.py`):**
   - **Pass 1:** `mfa align --beam 10 --retry_beam 40 --clean --single_speaker`
   - **Pass 2 (for Pass-1 misses):** `mfa align --beam 100 --retry_beam 400`
   - **Post-Checks:** Parses Praat `.TextGrid` `words` and `phones` tiers, verifies strict non-negative bounds (`[0, en_dur_s + 0.05]`), and computes `words_match` comparing normalized reference tokens (`words_norm`) against aligned word labels.

---

## 2. Quantitative Results on `combined_alignments.jsonl` (`N = 40,732`)

All metrics below were computed directly from [combined_alignments.jsonl](file:///e:/sarvam/combined_alignments.jsonl) using [plot_mfa_alignments.py](file:///e:/sarvam/plot_mfa_alignments.py) and saved to [mfa_metrics_summary.json](file:///e:/sarvam/mfa_alignment_figures/mfa_metrics_summary.json).

| Metric | Measured Value | Interpretation / Report Role |
|---|---:|---|
| **Total Clips Processed** | **40,732** | Exact 100% shard coverage across `part_0..part_8` |
| **Aligned Clips (`status="aligned"`)** | **40,732 (100.00%)** | `0` failed, `0` decode errors |
| **Exact Word-Sequence Match (`words_match=true`)** | **40,729 (99.9926%)** | Only 3 clips differ; all 3 add 1 trailing duplicate word (`0` drops) |
| **G2P Dictionary Vocabulary Size** | **33,262 unique words** | Full WFST G2P coverage (`g2p_english_us_arpa.dict`) |
| **Strict Out-of-Bounds Timestamps (`<0` or `>dur`)** | **0 (0.00%)** | Zero boundary violations across all words and phones |
| **Total Aligned English Audio Duration** | **173.204 hours** | Head-trimmed `bulbul:v3` (`shubh`, `en-IN`) target audio |
| **Clip Duration (mean / median / p90 / range)** | `15.308 s` / `13.372 s` / `24.615 s` (`3.323--59.555 s`) | Tightly mirrors Part A Hindi clip distribution |
| **Total Word Tokens Aligned** | **1,618,683** | Ordered `(word, start, end)` supervision for `part1_gpu_schedule` |
| **Total ARPAbet Phonemes Aligned** | **5,869,309** | `~3.63` phonemes/word average |
| **Aligned English Speaking Rate (`words/s`)** | `2.539` mean / **`2.570` p50** (`p10=1.865`, `p90=3.157`) | Empirically validates **`pace = 1.0`** parity vs. Part A Hindi (`2.46 w/s`) |
| **Word Duration (mean / p50 / p90 / p99)** | `251.44 ms` / `220.0 ms` / `450.0 ms` / `680.0 ms` | Smooth frame-compatible lexical pacing (`~3.1` 80 ms frames/word) |
| **Phone Duration (mean / p50 / p90)** | `69.34 ms` / `60.0 ms` / `110.0 ms` | Consistent sub-80 ms phone granularity |
| **Inter-Word Gap (mean / p50 / p90 / p99)** | `74.32 ms` / `0.0 ms` / `360.0 ms` / `860.0 ms` | **`82.7%`** of word transitions are contiguous (`<= 1 ms`) |

> **Audit Note on Pass-1 vs. Pass-2 Counts:** `combined_alignments.jsonl` stores the final merged alignment output (`status: "aligned"` for all `40,732` records) and does not record whether an individual utterance succeeded on Pass 1 (`--beam 10 --retry_beam 40`) or was recovered on Pass 2 (`--beam 100 --retry_beam 400`). Rather than fabricating a Pass-1/Pass-2 split, the report documents the exact merged `100.00%` final yield.

---

## 3. Shard Audit (`part_0..part_8`) & The 3 `words_match = false` Edge Cases

### Per-Part Shard Distribution
Every shard achieved **100.00% `aligned`** yield:
- `part_0` through `part_7`: `5,000 / 5,000` aligned each (`40,000` clips).
- `part_8`: `732 / 732` aligned.

### Diagnosis of the 3 `words_match = false` Utterances (`0.0074%`)
Inspecting all 3 mismatching records in [combined_alignments.jsonl](file:///e:/sarvam/combined_alignments.jsonl) reveals **zero word omissions** — each case contains exactly one duplicated final word appended at the end of `words_aligned`:

1. **`public_scraped_indicvoices_r_hindi_4e9922c75601a793`** (`part` shard): `norm_n = 30`, `aligned_n = 31` (`"...in the rural areas areas"`).
2. **`public_scraped_rasa_hindi_a02289c28edd4381`**: `norm_n = 39`, `aligned_n = 40` (`"...to be surprised surprised"`).
3. **`rec-man-affdcbc76e`**: `norm_n = 132`, `aligned_n = 133` (`"...two three four four"`).

Because `len(words_aligned) == len(words_norm) + 1` in all 3 cases and all timestamps remain strictly inside `[0, en_dur_s]`, deduplicating or right-aligning the trailing repeat trivially preserves downstream monotonicity in `part1_gpu_schedule`.

---

## 4. Visual Figures

### Figure 13 — Corpus Yield, Clip Duration & `pace=1.0` Speaking Rate Verification
![MFA Corpus Stats](file:///e:/sarvam/mfa_alignment_figures/fig13_mfa_corpus_stats.png)
- **Panel A:** 100.00% alignment yield across all `40,732` clips and `99.993%` (`40,729 / 40,732`) `words_match`, with `0` OOB timestamps and `33,262` G2P words across `173.204 h`.
- **Panel B:** Head-trimmed English clip duration histogram (`mean = 15.31 s`, `p50 = 13.37 s`, `p90 = 24.62 s`).
- **Panel C:** Empirical speaking-rate distribution (`mean = 2.54 w/s`, `p50 = 2.57 w/s`) overlaid against Part A Hindi real public (`2.46 w/s`) and voice-cloned (`2.21 w/s`) medians — providing direct quantitative proof that Bulbul `v3` `pace = 1.0` achieves Hindi–English tempo parity.

### Figure 14 — Sub-Frame Boundary Granularity (`1.62M` Words, `5.87M` Phones)
![MFA Boundary Distributions](file:///e:/sarvam/mfa_alignment_figures/fig14_mfa_boundary_distributions.png)
- **Panel A:** Probability density comparing ARPAbet phones (`mean = 69.34 ms`, `p50 = 60.0 ms`, `p90 = 110.0 ms`) against English words (`mean = 251.44 ms`, `p50 = 220.0 ms`, `p90 = 450.0 ms`), verifying sub-`80 ms` phoneme resolution relative to Mimi's frame cadence.
- **Panel B:** Non-zero inter-word silence gap distribution (`17.3%` of transitions; `mean = 74.32 ms` overall, `p90 = 360.0 ms`, `p99 = 860.0 ms`), showing why natural inter-word pauses (`> 0 ms`) concentrate in the `10--400 ms` band where `part2_cpu_splice` anchors room-tone splices.

### Figure 15 — Published MFA 3.0 Accuracy vs. Neural Aligner Baselines
![MFA vs Neural Benchmark](file:///e:/sarvam/mfa_alignment_figures/fig15_mfa_vs_neural_bench.png)
- Visualizes the McAuliffe et al. (2026) TIMIT and Buckeye word-boundary error benchmark motivating MFA `3.0` (`19.93 ms` / `21.75 ms` mean error; `66.50%` / `70.16% <= 25 ms`) over WhisperX (`110.04 ms`), NeMo (`78.24 ms`), and MMS (`43.06 ms`).

---

## 5. Reproduction Command
```powershell
python e:\sarvam\plot_mfa_alignments.py
```
Outputs `e:\sarvam\mfa_alignment_figures\mfa_metrics_summary.json` and `fig13`–`fig15` at 300 DPI.
