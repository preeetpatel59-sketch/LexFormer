import torch
from lexformer import LegalTransformerLM, LegalByteBPETokenizer, LoRMALinear

def test_model_cache_and_causality():
    torch.manual_seed(7)
    m = LegalTransformerLM(32, dim=32, n_layers=2, n_heads=4, max_len=16, dropout=0).eval()
    x = torch.tensor([[1,2,3,4]])
    with torch.no_grad():
        full, _ = m(x)
        first, cache = m(x[:,:3])
        last, _ = m(x[:,3:], kv_cache=cache, pos_offset=3)
    assert full.shape == (1,4,32)
    torch.testing.assert_close(first, full[:,:3], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(last, full[:,3:], atol=1e-5, rtol=1e-5)
    assert m.lm_head.weight is m.tok_emb.weight

def test_tokenizer(tmp_path):
    t = LegalByteBPETokenizer()
    t.train(["legal text café", "legal court"], 270, verbose=False)
    text = "legal text café"
    assert t.decode(t.encode(text)) == text
    p = str(tmp_path / "tok.json")
    t.save(p)
    assert LegalByteBPETokenizer.load(p).encode(text) == t.encode(text)

def test_lorma():
    base = torch.nn.Linear(5, 7)
    base.requires_grad_(False)
    a = LoRMALinear(base, r=2, alpha=4)
    x = torch.randn(3,5)
    torch.testing.assert_close(a(x), base(x))
    with torch.no_grad(): a.B.normal_()
    y0 = x @ base.weight.T
    torch.testing.assert_close(a(x), y0 + 2*(y0 @ a.A.T @ a.B.T) + base.bias)
    assert not base.weight.requires_grad and a.A.requires_grad and a.B.requires_grad
