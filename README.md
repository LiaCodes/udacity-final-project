# SentimentScope: Transformer-Based Sentiment Analysis on IMDB Reviews

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face Tokenizers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/)
[![Udacity AWS AI & ML Scholars](https://img.shields.io/badge/Udacity-AWS%20AI%20%26%20ML%20Scholars-02B3E4?style=flat)](https://www.udacity.com/)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.40%25-brightgreen?style=flat)](#independent-ablation-study)

**SentimentScope** is a binary sentiment classification model built and trained **from scratch** in PyTorch using a custom Transformer architecture (`DemoGPT`) to classify IMDB movie reviews as **positive** or **negative**.

> **Program Recognition:** Built as the final capstone project for the **Udacity AWS AI & ML Scholars** program, where I earned a **full-ride scholarship** by ranking in the **top 4.5%** of students who completed the program challenge.

Beyond the project baseline (target: `>75%` test accuracy), I designed and ran an **independent one-factor-at-a-time ablation study** to measure what actually moved the needle on generalization—discovering that **doubling the token context window per review (`128 → 256` tokens)** delivered the single largest accuracy gain (**81.16% validation / 80.40% test accuracy**), outperforming deeper layers, longer training, and higher dropout.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Independent Ablation Study](#independent-ablation-study)
- [Key Takeaways & Limitations](#key-takeaways--limitations)
- [Future Improvements (Path to 90%+)](#future-improvements-path-to-90)
- [Repository Files & Setup](#repository-files--setup)
- [References](#references)

---

## Project Overview

Framed around powering a movie recommendation platform (*CineScope*), SentimentScope predicts review polarity (`1` = Positive, `0` = Negative) directly from raw review text without relying on pre-trained Transformer weights.

### Pipeline Highlights
1. **Exploratory Data Analysis & Cleaning:** Inspected class balance and word-length distributions across 50,000 labeled reviews and stripped raw HTML `<br />` break tags prior to tokenization.
2. **Subword Tokenization:** Used Hugging Face's `bert-base-uncased` tokenizer (`AutoTokenizer`) with fixed-length padding and truncation.
3. **Custom Transformer Classifier:** Adapted a GPT-style decoder backbone (`DemoGPT`) for sequence classification using **mean pooling** across sequence tokens and a linear classification head.
4. **Controlled Ablation Study:** Isolated the impact of context length, dropout regularization, network depth, and training epochs against a reproducible baseline.

---

## Dataset & Preprocessing

The model uses the [Stanford Large Movie Review Dataset (IMDB)](https://ai.stanford.edu/~amaas/data/sentiment/) (`aclImdb_v1.tar.gz`), which is evenly balanced between positive and negative sentiment:

| Split | Samples | Positive (`1`) | Negative (`0`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 22,500 | ~50% | ~50% | 90% of `aclImdb/train/` (shuffled, `random_state=42`) |
| **Validation** | 2,500 | ~50% | ~50% | 10% holdout from `aclImdb/train/` for model selection |
| **Test** | 25,000 | 12,500 | 12,500 | Full `aclImdb/test/` set used for final evaluation |

> Note: The 50,000 unlabeled reviews in `aclImdb/train/unsup/` were excluded from this supervised task.

### Text Processing (`IMDBDataset`)
- **HTML Cleanup:** Raw reviews contain `<br />` tags, which are replaced with spaces (`review.replace("<br />", " ")`) inside `__getitem__` before tokenization.
- **Tokenizer:** `AutoTokenizer.from_pretrained("bert-base-uncased")` (`vocab_size ≈ 30,522`), configured with `truncation=True`, `padding="max_length"`, and `max_length=256`.
- **Batching:** PyTorch `DataLoader` with `BATCH_SIZE = 32` (`shuffle=True` for training, `shuffle=False` for validation and test).

---

## Model Architecture

`DemoGPT` adapts a multi-layer Transformer architecture trained from random initialization for binary sequence classification:

```text
Input Token IDs (B, T)
   │
   ├──► Token Embedding (vocab_size → 128)
   └──► Positional Embedding (context_size → 128)
           │
           ▼  (Element-wise sum)
   ┌───────────────────────────────┐
   │  4× Pre-LayerNorm Block       │
   │  ├─ LayerNorm → Multi-Head    │
   │  │  Attention (4 heads × 32)  │
   │  │  + Residual                │
   │  └─ LayerNorm → FeedForward   │
   │     (128 → 512 GELU → 128)    │
   │     + Residual                │
   └───────────────────────────────┘
           │
           ▼
   Final LayerNorm (128)
           │
           ▼
   Mean Pooling over Time (dim=1)  ──► (B, 128)
           │
           ▼
   Linear Classification Head (128 → 2, bias=False)
           │
           ▼
   Class Logits (B, 2)
```

### Final Model Hyperparameters

| Parameter | Value | Description |
| :--- | :---: | :--- |
| `vocabulary_size` | `tokenizer.vocab_size` | `bert-base-uncased` subword vocabulary (~30,522) |
| `context_size` (`MAX_LENGTH`) | `256` | Maximum subword tokens per review |
| `d_embed` | `128` | Token & positional embedding dimensionality |
| `layers_num` | `4` | Number of stacked Transformer `Block` layers |
| `heads_num` | `4` | Parallel self-attention heads per layer |
| `head_size` | `32` | Dimension per attention head (`4 × 32 = 128`) |
| `dropout_rate` | `0.1` | Dropout probability in attention & FFN layers |
| `num_classes` | `2` | Binary sentiment logits (`Negative`, `Positive`) |

---

## Training Configuration

- **Loss Function:** `nn.CrossEntropyLoss()`
- **Optimizer:** `torch.optim.AdamW(model.parameters(), lr=3e-4)`
- **Epochs:** `3`
- **Batch Size:** `32`
- **Evaluation Metric:** Classification Accuracy (`(correct / total) * 100`)

---

## Independent Ablation Study

While the Udacity rubric only required hitting `>75%` test accuracy, I conducted an independent **one-factor-at-a-time ablation study** to understand how individual architectural and training choices affect a small Transformer trained from scratch.

Starting from a fixed **Baseline** (`3` epochs, `MAX_LENGTH = 128`, `4` layers, `dropout = 0.1`), I varied one hyperparameter per run:
1. **Increasing the token budget per review (`MAX_LENGTH`: `128 → 256`)** — letting the model read twice as much of each movie review.
2. **Turning off more neurons during training (`dropout_rate`: `0.1 → 0.2`)** — testing whether stronger regularization prevented overfitting.
3. **Training longer (`EPOCHS`: `3 → 6`)** — testing whether 3 epochs underfit the training data.
4. **Adding model depth (`layers_num`: `4 → 6`)** — testing whether deeper Transformer representations helped.

### Results Comparison

| Run | Change (vs. Baseline) | Validation (%) | Δ Validation | Test (%) | Δ Test |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | Baseline (`3` epochs, `128` tokens, `4` layers, dropout `0.1`) | 78.68% | — | 77.64% | — |
| **1** | `6` epochs | 78.76% | +0.08 | 76.65% | -0.99 |
| **2** | **`MAX_LENGTH = 256` tokens** *(Selected)* | **81.16%** | **+2.48** | **80.40%** | **+2.76** |
| **3** | `6` layers | 76.52% | -2.16 | 76.00% | -1.64 |
| **4** | Dropout `0.2` *(more neurons dropped)* | 78.64% | -0.04 | 76.63% | -1.01 |

> **Why context length mattered most:** Many IMDB reviews are well over 128 subword tokens long. At `MAX_LENGTH = 128`, crucial sentiment cues—especially concluding verdicts—were truncated before the model ever saw them. Doubling `MAX_LENGTH` to `256` produced an immediate **+2.48 pp validation** and **+2.76 pp test** boost with zero extra parameters.

---

## Key Takeaways & Limitations

### Key Takeaways
- **Context beats capacity here:** Giving the model more of each review (`256` tokens) mattered far more than stacking extra layers or training for more epochs.
- **Deeper ≠ better from scratch:** Scaling from 4 to 6 layers dropped validation accuracy by **2.16 pp**, likely because deeper networks with random initialization are harder to optimize on 22,500 reviews in 3 epochs.
- **Regularization & extra epochs hit diminishing returns:** Increasing dropout (`0.1 → 0.2`) and doubling epochs (`3 → 6`) produced negligible validation changes (`< 0.1 pp`) while slightly lowering test accuracy.
- **Isolating variables clarifies trade-offs:** Changing multiple hyperparameters at once initially hid what was working; testing one change at a time pinpointed `MAX_LENGTH` as the true driver of improvement.

### Limitations
- Each ablation run was executed once without a fixed random seed, so differences under `~1 pp` fall within run-to-run variance.
- Hyperparameters were tested individually rather than via a full grid/random search for interaction effects.
- Mean pooling averages across all `T` positions—including `[PAD]` tokens—which slightly dilutes representations on shorter reviews.

---

## Future Improvements (Path to 90%+)

Based on the ablation findings and architectural bottlenecks, the highest-leverage next steps to push past `90%` accuracy are:

1. **Fine-tune a pre-trained encoder (e.g., `DistilBERT`):** Transfer learning from pre-trained language representations typically lifts IMDB accuracy into the `90%+` range.
2. **Switch to bidirectional attention:** `AttentionHead` currently inherits a lower-triangular causal mask (`torch.tril`) from text-generation architectures. Removing the causal mask lets every token attend to the entire review.
3. **Attention-masked mean pooling:** Average only over non-padding tokens using the tokenizer's `attention_mask`.
4. **Longer sequences or head-and-tail truncation:** Test `384–512` tokens or keep both the opening and closing sentences of long reviews.
5. **Optimization upgrades:** Add a learning-rate warmup/decay schedule, gradient clipping, early stopping on validation accuracy, and multi-seed evaluation.
6. **Self-supervised pre-training on `unsup/`:** Leverage the 50,000 unlabeled IMDB reviews via masked language modeling before supervised fine-tuning.

---

## Repository Files & Setup

- [`SentimentScope_final.ipynb`](SentimentScope_final.ipynb) — Complete Jupyter notebook with EDA, `IMDBDataset`, `DemoGPT` implementation, training/evaluation loops, and the ablation study.
- [`SentimentScope_final.py`](SentimentScope_final.py) — Python script export of the final notebook.

### Running Locally

1. **Install dependencies:**
   ```bash
   pip install torch transformers pandas numpy matplotlib
   ```
2. **Download and extract the IMDB dataset:**
   Download `aclImdb_v1.tar.gz` from the [Stanford AI Lab IMDB page](https://ai.stanford.edu/~amaas/data/sentiment/) into the project root and unpack it:
   ```bash
   tar -xzf aclImdb_v1.tar.gz
   ```
3. **Run the notebook:**
   Open `SentimentScope_final.ipynb` in JupyterLab or VS Code and execute the cells sequentially (GPU recommended for training).

---

## References

1. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL. ([Dataset](https://ai.stanford.edu/~amaas/data/sentiment/))
2. Vaswani, A., et al. (2017). *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
3. Meyes, R., Lu, M., de Puiseau, C. W., & Meisen, T. (2019). *Ablation Studies in Artificial Neural Networks*. [arXiv:1901.08644](https://arxiv.org/abs/1901.08644)
