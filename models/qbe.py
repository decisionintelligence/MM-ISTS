# qbe.py - Query-Based Feature Extractor Module

import torch
import torch.nn as nn


class QBELayer(nn.Module):
    """
    Single Q-Former layer with Query Self-Attention + Cross-Attention + FFN
    Uses Pre-LN architecture
    """
    
    def __init__(self, hidden_size, num_heads, dropout=0.1, ffn_ratio=4):
        super(QBELayer, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * ffn_ratio, hidden_size),
            nn.Dropout(dropout)
        )
        
        self.self_attn_norm = nn.LayerNorm(hidden_size)
        self.cross_attn_norm = nn.LayerNorm(hidden_size)
        self.ffn_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, queries, kv_features, key_padding_mask=None):
        """
        Args:
            queries: [B, num_queries, hidden_size]
            kv_features: [B, seq_len, hidden_size]
            key_padding_mask: [B, seq_len], True = masked positions
        """
        # Query Self-Attention
        residual = queries
        queries = self.self_attn_norm(queries)
        queries, _ = self.self_attention(queries, queries, queries)
        queries = residual + queries
        
        # Cross-Attention
        residual = queries
        queries = self.cross_attn_norm(queries)
        queries, _ = self.cross_attention(
            query=queries,
            key=kv_features,
            value=kv_features,
            key_padding_mask=key_padding_mask
        )
        queries = residual + queries
        
        # FFN
        residual = queries
        queries = self.ffn_norm(queries)
        queries = self.ffn(queries)
        queries = residual + queries
        
        return queries


class QBE(nn.Module):
    """
    Q-Former module that maps variable-length VLM sequences to fixed query vectors
    
    Input:
        sequence_features: [B, seq_len, hidden_size]
        attention_mask: [B, seq_len], 1=valid, 0=padding
    
    Output:
        query_features: [B, num_queries, hidden_size]
    """
    
    def __init__(self, config, num_queries=None, hidden_size=None):
        super(QBE, self).__init__()
        
        self.num_queries = num_queries if num_queries is not None else config.enc_in
        self.hidden_size = hidden_size if hidden_size is not None else config.d_model
        self.num_heads = getattr(config, 'qbe_num_heads', 8)
        self.num_layers = getattr(config, 'qbe_num_layers', 2)
        self.dropout = getattr(config, 'dropout', 0.1)
        
        self.query_vectors = nn.Parameter(
            torch.zeros(1, self.num_queries, self.hidden_size)
        )

        self.layers = nn.ModuleList([
            QBELayer(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                dropout=self.dropout
            ) for _ in range(self.num_layers)
        ])
        
        self.final_layer_norm = nn.LayerNorm(self.hidden_size)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.query_vectors, mean=0.0, std=0.02)
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, sequence_features, attention_mask=None):
        B = sequence_features.size(0)
        
        queries = self.query_vectors.expand(B, -1, -1)
        
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()
        
        for layer in self.layers:
            queries = layer(queries, sequence_features, key_padding_mask)
        
        return self.final_layer_norm(queries)
    
    def extra_repr(self):
        return (f"num_queries={self.num_queries}, "
                f"hidden_size={self.hidden_size}, "
                f"num_heads={self.num_heads}, "
                f"num_layers={self.num_layers}")
