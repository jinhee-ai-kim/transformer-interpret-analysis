# Model Interpretation with Transformers Interpret

Applying **Integrated Gradients** attribution to Transformer-based NLP models via [`transformers-interpret`](https://github.com/cdpierse/transformers-interpret) to understand *why* models succeed or fail — not just whether they do.

---

## Overview

Two explanation methods are applied across two NLP tasks. For each task, three representative data points (True Positive, False Positive / Correct, Incorrect) are selected to compare attribution patterns across correct and erroneous predictions.

| Method | Task | Dataset | Model |
|---|---|---|---|
| `SequenceClassificationExplainer` | Sentiment Analysis | IMDb (25K test) | DistilBERT-SST-2 (66M) |
| `QuestionAnsweringExplainer` | Extractive QA | SQuAD v1.1 (10.5K val) | BERT-Large-SQuAD (340M) |

---

## Method 1 — Sentiment Analysis (IMDb)

Three data points selected from 500-sample batch scan:

| Label | Type | Description |
|---|---|---|
| `DP_TP` | True Positive | High-confidence correct prediction on a genuine positive review |
| `DP_FP` | False Positive | Model predicts POSITIVE on a negative review (sarcasm failure) |
| `DP_FN` | False Negative | Model predicts NEGATIVE on a positive review (irony + data noise) |

**Key findings:**
- Positive sentiment words (`awesome`, `hilarious`) dominate attribution as expected, but stopwords co-occurring with them (e.g., `is awesome`) also receive high scores — suggesting the model captures **contextual bigram patterns** rather than isolated words.
- The **FP case** exposes a sarcasm limitation: `hilarious` used mockingly is treated as a surface-level positive word.
- The **FN case** reveals two compounding issues: irony in the review itself, and IMDB guideline text appended as noise that introduced words like `discarded`, `junk`, `too short`. Even after stripping the noise, the model still misclassified, confirming the irony limitation is real.

---

## Method 2 — Extractive QA (SQuAD v1.1)

Three data points selected from 300-sample scan:

| Label | Type | Description |
|---|---|---|
| `QA-DP1` | Correct | Direct factual WHAT question — high lexical overlap |
| `QA-DP2` | Correct | Inferential WHY question — succeeded via lexical matching |
| `QA-DP3` | Wrong | WHO question — model extracted wrong span (first actual error in scan) |

**Key findings:**
- BERT excels at **noun phrase span extraction** with explicit lexical overlap (DP1: attribution scores 6.84 / 3.48).
- WHY questions appear to require causal reasoning, but DP2 shows the model likely succeeded through **lexical matching** (`short termed` + `created` in both question and context) — lower attribution scores (2.72 / 3.40) reflect lower model confidence.
- The wrong prediction in DP3 (WHO question: `queen bees` vs. gold `women`) is a collision between a **surface-salient answer** and the **semantically correct one**. Reaching the correct answer requires coreference resolution (`Tesla` → `he`), which lexical matching cannot handle.

---

## Requirements

```bash
pip install transformers transformers-interpret torch datasets
```

---

## Notebook

[`Transformer_Interpret.ipynb`](Transformer_Interpret.ipynb)
