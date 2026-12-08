# English-to-Hinglish NMT: Transformer from Scratch

A PyTorch implementation of the encoder-decoder Transformer architecture (*Attention Is All You Need*) built from scratch and trained on code-mixed English-to-Hinglish translation using the [`rvv-karma/English-Hinglish-TOP`](https://huggingface.co/datasets/rvv-karma/English-Hinglish-TOP) dataset.

## Demo

Try the translator: [English-to-Hinglish on Hugging Face Spaces](https://huggingface.co/spaces/Siddhuuuu/English2Hinglish)

![50-Epoch Training and Evaluation Dashboard](assets/ultimate_50_epoch_dashboard.png)

## Benchmark Results (6,513 Test Examples)

Evaluated across the full 6,513-sentence test split of `rvv-karma/English-Hinglish-TOP` using **batched greedy decoding**:

| Metric | Score (50 Epochs) |
| :--- | :---: |
| **BLEU-4** ↑ | 0.4552 |
| **chrF++** ↑ | 0.7162 |
| **TER** ↓ | 0.4103 |
| **Word F1** ↑ | 0.7092 |
| **Exact Match** ↑ | 0.1678 |
| **Test Perplexity** ↓ | 1.57 |

## Repository Structure

```text
├── model.py          # Multi-head attention, positional encoding, FFN, layer norm, and encoder-decoder stack
├── dataset.py        # Tokenizer loading, causal/padding mask generation, and PyTorch Dataset pipeline
├── train.py          # Training loop, Adam optimizer, checkpoint saving/resumption, and validation loop
├── config.py         # Hyperparameters, sequence length, and weights/tokenizer file paths
├── inference.py      # Load the trained weights and translate English sentences to Hinglish
├── notebooks/        # Kaggle evaluation and 50-epoch metric visualization notebook
├── assets/           # Training plots and inference screenshots
└── README.md
```
