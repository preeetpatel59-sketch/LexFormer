import math, json, os, re as _re, time as _time
from collections import Counter, defaultdict as _defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_rope_cache(head_dim, max_len, device, base=10000.0): # attention helps to decide which tokens are more useful for current token
    #head dim -> how many no.s belongs to one attention head's representation -> how many attention heads are there -> attention head checks which information will be useful for processing current word
    # maxlen -> max no. of token positions for which position info is prepared
    # constant used for calculation of position dependent rotation frequency
    """Precomputes cos/sin lookup tables for RoPE, indexed by absolute
    position 0..max_len-1. RoPE encodes position by ROTATING each query/key
    vector by an angle proportional to its position (per frequency band) --
    unlike a learned nn.Embedding position table (used by every OTHER
    architecture in this project), this has zero trainable parameters and
    generalizes smoothly to positions never seen in training, since it is a
    fixed mathematical function of position rather than a learned lookup row.
    """
    #PREPARING NUMBERS FOR ROPE 
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)) #CREATE ARRAY WITH GAP OF 2 BECAUSE ROPE WORKS IN PAIRS OF NUMBERS
    t = torch.arange(max_len, device=device).float() # MAX LEN HERE IS NUMBER OF TOKEN CONSIDERED FOR CURRENT TOKEN
    freqs = torch.outer(t, inv_freq)  # TORCH.OUTER-> MULTIPLY EVERYNUMBER OF FIRST LIST BY EVERY NUMBER OF SECOND LIST
    emb = torch.cat([freqs, freqs], dim=-1) # CONCATENATION 
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1) # GIVEN X1 , X2 RETURN CONCATENATION (-X2 , X1)


def apply_rope(q, k, cos, sin, pos_offset):
    # Q -> WHAT IS TOKEN LOOKING FOR , IN OTHER TOKENS
    # K -> INFORMATION USED TO DETERMINE HOW RELEVENT  TOKEN IS TO QUERY
    T = q.size(2) # NO. OF TOKENS IN INPUT CHUNK
    cos_t = cos[pos_offset:pos_offset + T].unsqueeze(0).unsqueeze(0)  
    sin_t = sin[pos_offset:pos_offset + T].unsqueeze(0).unsqueeze(0)
    q_rot = q * cos_t + rotate_half(q) * sin_t
    k_rot = k * cos_t + rotate_half(k) * sin_t
    return q_rot, k_rot # Q_ROT AND K_ROT ARE POSITION ADJUSTED QUERY , KEY VECTORS


class CausalSelfAttention(nn.Module):
    # INITIALISATION 
    def __init__(self, dim, n_heads, dropout=0.1): # DIM -> SIZE OF VECTOR WHICH REPRESENT TOKEN , N_HEADS => NO. OF HEAD ATTENTIONS
        super().__init__()
        #
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        # CREATE QUERY, KEY , VALUE , OUTPUT LAYERS
        self.wq = nn.Linear(dim, dim) # TOKEN -> QUERY
        self.wk = nn.Linear(dim, dim)# TOKEN -> KEY
        self.wv = nn.Linear(dim, dim) # TOKEN -> VALUE
        self.wo = nn.Linear(dim, dim) # COMBINES THE RESULTS FROM ALL HEADS INTO MODELS ORIGINAL REPRESENTATION SIZE
        self.attn_drop_p = dropout # DROPOUT DEFINED
        self.resid_drop = nn.Dropout(dropout) # APPLIES DROP OUT TO OUTPUT LAYER

    def forward(self, x, cos, sin, pos_offset=0, cache=None):
        B, T, C = x.shape
        #B BATCH SIZE , T NO. OF TOKENS , C DIM. OF TOKEN
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2) # SELF.WQ(X) -> TRANSFORM EVERY VECTOR IN QUERY VECTOR THAN VIEW WILL SPLIT IT IN MULTIPLE HEADS THAN DO TRANSPOSE TO GET ORDER EXPECTED BY ATTENTION
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin, pos_offset) # APPLY ROPE ON QUERY AND KEY TO GET POSITIONAL INFORMATION 

        # USE KV CACHE IF AVAILABLE TO USE PRECALCULATED RESULTS TO DECRESE THAT CALCULATION TIME 
        if cache is not None:
            past_k, past_v = cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)
        #
        Tq, Tk = q.size(2), k.size(2)
        q_idx = torch.arange(Tk - Tq, Tk, device=x.device)
        k_idx = torch.arange(Tk, device=x.device)
        #
        causal_mask = k_idx.unsqueeze(0) > q_idx.unsqueeze(1)  

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.attn_drop_p, training=self.training)
        out = att @ v
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.resid_drop(self.wo(out)), new_cache


class TransformerMLP(nn.Module):
    """GELU MLP, 4x expansion -- standard Transformer feed-forward sublayer."""
    def __init__(self, dim, mult=4, dropout=0.1): # intialise neural network
        super().__init__()
        #
        self.fc1 = nn.Linear(dim, dim * mult) # expend dimension , ex D -> 4D
        self.fc2 = nn.Linear(dim * mult, dim) # convert dimension tooriginal form , ex. 4D -> D
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        #
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN: LayerNorm -> sublayer -> residual add, for BOTH attention and
    the MLP (same training-stability reasoning GraphProp v5 adopted for its
    own stack)."""
    def __init__(self, dim, n_heads, dropout=0.1):
        # window -> how many local neighbor contributes in prediction
        # dimension of vector which represent token
        # edge dim -> dimension of vector which represent relation between tokens
        super().__init__()
        self.ln1 = nn.LayerNorm(dim) # norm -> normalises token before processing
        #
        self.attn = CausalSelfAttention(dim, n_heads, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = TransformerMLP(dim, dropout=dropout)

    #
    def forward(self, x, cos, sin, pos_offset=0, cache=None):
        #
        a, new_cache = self.attn(self.ln1(x), cos, sin, pos_offset, cache)
        #
        x = x + a
        #
        x = x + self.mlp(self.ln2(x))
        #
        return x, new_cache


class LegalTransformerLM(nn.Module):
    def __init__(self, vocab_size, dim=896, n_layers=24, n_heads=14, max_len=1024,
                 dropout=0.1, tie=True):
        super().__init__()
        #
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.drop = nn.Dropout(dropout)
        #
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, dropout) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(dim) # normalises each vector
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)  # convert each vector representation into score for that token
        if tie:
            
            
            
            
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(self.head_dim, max_len, device=torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # initialise weights
        self.apply(self._init_weights)
        
        
        
        
        
        
        
        residual_scale = (2 * n_layers) ** -0.5
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=0.02 * residual_scale)
            nn.init.normal_(blk.mlp.fc2.weight, mean=0.0, std=0.02 * residual_scale)

    # nn.linear and nn.embedding weights are drawn randomly from normal distribution
    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, kv_cache=None, pos_offset=0):
        """Returns (logits, new_kv_cache). new_kv_cache is a list (one entry
        per layer) of (k, v) tensors -- pass it back in as kv_cache on the
        NEXT call (with pos_offset advanced by however many new tokens were
        just fed) to continue decoding incrementally without recomputing
        anything already cached."""
        #
        B, T = input_ids.shape
        x = self.drop(self.tok_emb(input_ids))
        new_cache = []
        #
        for i, blk in enumerate(self.blocks):
            #
            layer_cache = kv_cache[i] if kv_cache is not None else None
            x, lc = blk(x, self.rope_cos, self.rope_sin, pos_offset, layer_cache)
            #
            new_cache.append(lc)
        #
        logits = self.lm_head(self.norm_f(x))
        #
        return logits, new_cache

