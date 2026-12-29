# VERISCRIBE — Updated Research Paper Sections (Honest Preliminary Results)

> **Status:** Preliminary progress report using **ONLY real measured outputs** (Colab T4 `tiny` run: Section 2 preprocessing, Section 5 training logs, Section 6 partial latency) and **exact published constants** from ConDistill [5] (EMNLP 2026, pp. 21617–21630).  
> **Zero** test metrics are fabricated or estimated. Pending test-set evaluations are marked `Pending`.

Generated Word document: `VERISCRIBE_Paper_Preliminary_Results.docx`

## Summary of Real Measured Data Added
- **Dataset (IU X-Ray, frontal only, patient-level 70/15/15):** `3,794` records (`3,666` unique patients) | `train=2,655`, `val=574`, `test=565`
- **Original vs prior-free comparison-term rate:** `27.04%` (`0.27043`) → `0.08%` (`0.00079`) — **99.71% relative drop** (regex, flagged `approximate`)
- **Official RadGraph:** `official_radgraph:radgraph` (`radgraph_is_fallback=false`), top-200 training-split entity vocab
- **Training (`tiny`, Colab T4, `seed=42`, `2` epochs, `Phi-3-mini-4k-instruct` 4-bit LoRA r=16):**
  - `C0`: best val loss `1.32130` | ep2 train CE `1.22696` | VRAM `3.662 GB` | `455.65s`
  - `C1`: best val loss `1.29886` | ep2 train CE `1.16722` | VRAM `5.418 GB` | `430.49s`
  - `C2`: best val loss `1.29946` | ep2 train CE `1.16839` | `L_cmp: 0.00070→0.00050` | VRAM `7.285 GB` | `431.09s`
  - `C3`: best val loss `1.35038` | ep2 train CE `1.14369` | `L_cmp: 0.00066→0.00046` | `L_KG: 0.6940†→0.6749†` (derived from clipped log) | VRAM `9.135 GB` | `445.61s`
  - `C4`: best val loss **`1.29008`** | ep2 train CE `1.14971` | `L_cmp: 0.00063→0.00048` | VRAM `4.474 GB` | `443.50s` | retrieval store `1.86 MB`
  - `C5`: best val loss `1.34675` | ep2 train CE `1.14752` | `L_cmp: 0.00061→0.00043` | `L_KG: 0.69379→0.67412` | VRAM `6.317 GB` | `467.69s`
  - `P0` / `P5`: transparently reused `C0` / `C5`
- **Partial beam-search latency (`num_beams=3`, 120 test cases):** `C0 = 4,170.3 ms/report`, `C1 = 4,079.7 ms/report`
- **Unit tests:** `15/15` passed locally (`gating`, `ucr`, `stats`); `retrieval` pending Colab/Linux run
- **Extended ConDistill [5] Table 8 (published, NOT measured by us):** all 6 prior-reference rates (`prior`, `previous`, `interval`, `unchanged`, `improved`, `worsened`), `FineRadScore`, `GREEN`, `RaTEScore`, `CXR-PRO B@4/F1`, and Footnote 6 (IU X-Ray domain note).
- **Appendix A updated:** exact 13-term list (`data/comparison_words.txt`) adding `"compared to"` and `"since"`.
- **Pending (NOT estimated):** CheXbert F1 (micro/macro), BLEU-4, ROUGE-L, METEOR, UCR (`g=0`), `prior`/`unchanged` % on generated reports, IDG controls, and H1–H4 hypothesis outcomes.
