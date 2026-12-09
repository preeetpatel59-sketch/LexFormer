# Recorded results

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

These are historical notebook outputs, not independently reproduced scores. See metrics.csv for source cell indices.
