# Reproduction

Run Phase 1 first or obtain its matching checkpoint and tokenizer. For each downstream notebook, attach the appropriate data and checkpoints, update the setup paths and use Kaggle Secrets for HF_TOKEN. Run each phase in a fresh kernel: embedded modules have overlapping names. Phase 5 requires its earlier trainable checkpoint. The original notebook code is retained rather than silently changing training behavior. Local CPU smoke tests are not full experiment tests.
