# LoRMA

The Phase 2 implementation computes y0 = Wx, then y = y0 + (alpha/r) B A y0 + bias. A has shape r × output dimension and B has shape output dimension × r. B starts at zero. The wrapper application freezes the backbone before inserting adapters. Other phases preserve their own implementations, including partial unfreezing and hybrid heads. Standard LoRA instead adds a low-rank update to W.
