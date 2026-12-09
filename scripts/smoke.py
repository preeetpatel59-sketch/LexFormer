import torch
from lexformer import LegalTransformerLM
model = LegalTransformerLM(32, dim=32, n_layers=2, n_heads=4, max_len=16, dropout=0).eval()
with torch.no_grad():
    logits, cache = model(torch.tensor([[1, 2, 3]]))
print("Random-weight smoke test:", logits.shape, "cache layers:", len(cache))
