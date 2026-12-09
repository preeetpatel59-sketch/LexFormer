# LexFormer · 271M

**From-scratch legal language modeling and six downstream NLP experiments**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-custom%20Transformer-orange) ![Research](https://img.shields.io/badge/status-research%20prototype-lightgrey)

LexFormer is a custom decoder-only Transformer pretrained on legal text for the CS-781 capstone. Its downstream experiments explore low-rank multiplicative adaptation (LoRMA), task-specific heads and hybrid methods.

![Architecture](assets/architecture.svg)

## Architecture

| Setting | Recorded configuration |
|---|---:|
| Parameters | 271,180,672 |
| Layers / heads | 27 / 14 |
| Hidden / head dimension | 896 / 64 |
| Vocabulary | 12,000 |
| Training sequence | 640 (512 prompt + 128 continuation) |
| Dropout | 0.2 |
| Embeddings | Tied |

Custom byte-level BPE, RoPE, causal self-attention, residual blocks and KV caching. The downstream helper versions are preserved separately because their behavior differs.

## Experiments and recorded results

| Phase | Metric | Score | Split | Interpretation |
|---|---|---:|---|---|
| P1 | Validation perplexity | 6.63 | validation | Selected step 5900; greedy reranking |
| P1 | BERTScore F1 | 0.8307 | validation | Selected checkpoint |
| P2 | Strict macro-F1 | 0.5691 | hold-out | r32_ctx0 best weights; not leaderboard |
| P3 | Macro-F1 (all) | 0.5286 | dev | ep8_tau0.2_vit1; all-13-label score 0.4473 |
| P4 | Macro-F1 | 0.7127 | dev | TTA and tuned threshold 0.270 |
| P5 | Macro-F1 | 0.3756 | dev CV | Blend; in-sample 0.3867 |
| P6 | BERTScore F1 | 0.8552 | dev | Copy-only baseline tied best; no demonstrated generation gain |
| P7 | Micro-F1@7 | 0.448 | dev | Best blend has zero model weight |
| P7 | Micro-F1@7 | 0.4458 | dev | Model weight 0.08 |

These scores come from saved notebook outputs, not new evaluations. They are not comparable across tasks. P6 and P7 include strong non-generative or lexical components; the best P7 score does not demonstrate a gain from the fine-tuned model.

![Pretraining validation](assets/pretraining.svg)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
python scripts/smoke.py
```

The smoke example uses random weights, not a trained model. For full experiments install `pip install -r requirements.txt` and follow the notebooks in numerical order on Kaggle with the required inputs. See [reproduction guide](docs/reproducibility.md) and [checkpoint guide](checkpoints/README.md).

## Repository layout

- `src/lexformer/`: extracted Phase 1 model/tokenizer and Phase 2 adaptation/backbone helpers.
- `notebooks/`: seven historical experiments, with original source cells preserved.
- `experiments/`: exact per-phase embedded Python modules; do not mix versions on one import path.
- `configs/`: Phase 1 settings and downstream configuration source excerpts.
- `results/`: recorded metrics, text logs and source manifest.
- `tests/`, `scripts/`, `docs/`: CPU checks, examples and research notes.

## Dataset and attribution

[Exploration-Lab/CS-781-Capstone](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone). The recorded pretraining corpus contains 93,820 documents, split into 84,438 training and 9,382 validation documents. Dataset and course publication permissions must be confirmed before release.

## Limitations

No trained weights or tokenizer artifact were supplied. Full training, checkpoint compatibility and benchmark reproduction are unverified. The historical notebooks retain Kaggle-specific paths and require manual setup. See [audit](REPOSITORY_AUDIT.md).

## Author

Preet Patel (confirm collaborator attribution before public release).

Research only; not legal advice. No license is applied pending permission review.
