import torch
import torch.nn as nn

from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer
from models.qbe import QBE
from models.vlm_manager import VLMManager


class TimeEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.periodic = nn.Linear(1, d_model - 1)
        self.linear = nn.Linear(1, 1)

    def forward(self, time):
        periodic_part = torch.sin(self.periodic(time))
        linear_part = self.linear(time)
        return torch.cat([linear_part, periodic_part], dim=-1)


class VariableEmbedding(nn.Module):
    def __init__(self, n_var, d_model):
        super().__init__()
        self.variable_emb = nn.Embedding(n_var, d_model)

    def forward(self, x):
        return self.variable_emb(x.long())


class ValueEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.projection = nn.Linear(c_in, d_model)

    def forward(self, x):
        return self.projection(x)


class DataEmbeddingITS(nn.Module):
    def __init__(self, d_model, n_var, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_var = n_var
        self.time_embedding = TimeEmbedding(d_model=d_model)
        self.value_embedding = ValueEmbedding(c_in=2, d_model=d_model)
        self.variable_embedding = VariableEmbedding(n_var=n_var, d_model=d_model)
        self.register_buffer('vars', torch.arange(n_var))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, observed_tp, observed_data, observed_mask):
        batch_size, seq_len, n_vars = observed_data.shape
        time_emb = self.time_embedding(observed_tp.unsqueeze(dim=-1))
        value_and_mask = torch.cat(
            [observed_data.unsqueeze(dim=-1), observed_mask.unsqueeze(dim=-1)],
            dim=-1,
        )
        value_emb = self.value_embedding(value_and_mask)
        x = observed_mask.unsqueeze(dim=-1) * time_emb + value_emb

        var_prompt = self.variable_embedding(
            self.vars.view(1, 1, -1).repeat(batch_size, 1, 1)
        )
        x = torch.cat([var_prompt, x], dim=1)
        x = x.permute(0, 2, 1, 3).reshape(batch_size * n_vars, seq_len + 1, self.d_model)
        return self.dropout(x), var_prompt.squeeze(1)


class GatingNetwork(nn.Module):
    def __init__(self, input_dim=4, num_experts=2, hidden_dim=32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        return self.gate(x)


class MM_ISTS(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vlm_manager = VLMManager(config)

        self.irregular_embedding = DataEmbeddingITS(
            d_model=config.d_model,
            n_var=config.enc_in,
            dropout=config.dropout,
        )

        self.temporal_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            mask_flag=False,
                            factor=1,
                            attention_dropout=config.dropout,
                            output_attention=False,
                        ),
                        config.d_model,
                        config.n_heads,
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation='relu',
                )
                for _ in range(config.n_te_layer)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )
        self.temporal_ln_proj = nn.LayerNorm(config.d_model)

        self.variable_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            mask_flag=False,
                            factor=1,
                            attention_dropout=config.dropout,
                            output_attention=False,
                        ),
                        config.d_model,
                        config.n_heads,
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation='relu',
                )
                for _ in range(config.n_st_layer)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )

        vlm_hidden_size = self.vlm_manager.hidden_size
        self.qbe = QBE(config=config, num_queries=config.enc_in, hidden_size=vlm_hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            kdim=vlm_hidden_size,
            vdim=vlm_hidden_size,
            num_heads=4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.gating_network = GatingNetwork(input_dim=4, num_experts=2, hidden_dim=32)
        self.cross_attn_output_norm = nn.LayerNorm(config.d_model)
        self.predict_decoder = nn.Sequential(
            nn.Linear(config.d_model + 1, config.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(config.d_model, 1),
        )

    def _encode_ists(self, observed_data, observed_tp, observed_mask):
        batch_size, seq_len, n_vars = observed_data.shape
        embedded_data, variable_prompt = self.irregular_embedding(
            observed_tp, observed_data, observed_mask
        )
        mask_per_variable = observed_mask.permute(0, 2, 1).reshape(batch_size * n_vars, -1, 1)
        mask_with_prompt = torch.cat([torch.ones_like(mask_per_variable[:, :1]), mask_per_variable], dim=1)

        temporal_encoded, _ = self.temporal_encoder(embedded_data)
        n_nonmask = mask_with_prompt.sum(dim=1).clamp(min=1.0)
        temporal_features = (temporal_encoded * mask_with_prompt).sum(dim=1) / n_nonmask
        temporal_features = self.temporal_ln_proj(temporal_features.view(batch_size, n_vars, -1))

        variable_input = temporal_features + variable_prompt
        variable_encoded, _ = self.variable_encoder(variable_input)
        return variable_encoded

    def _compute_gate_input(self, observed_data, observed_mask):
        seq_len = observed_data.shape[1]
        valid_counts = observed_mask.sum(dim=1).clamp(min=1.0)
        mean_val = (observed_data * observed_mask).sum(dim=1) / valid_counts
        sq_diff = ((observed_data - mean_val.unsqueeze(1)) ** 2) * observed_mask
        std_val = torch.sqrt(sq_diff.sum(dim=1) / valid_counts + 1e-8)
        missing_rate = 1.0 - observed_mask.sum(dim=1) / seq_len
        normalized_valid_counts = valid_counts / seq_len
        return torch.stack([mean_val, std_val, missing_rate, normalized_valid_counts], dim=-1)

    def forward(self, tp_to_predict, observed_data, observed_tp, observed_mask, record_ids=None, notes_text=None):
        batch_size = observed_data.shape[0]
        temporal_features = self._encode_ists(observed_data, observed_tp, observed_mask).to(torch.float32)

        if getattr(self.config, 'enable_embedding_preloaded', False):
            images = None
            prompts = None
        else:
            images = self.vlm_manager.vision_augmented_learner(
                observed_data,
                self.config.image_size,
                self.config.history,
                observed_tp,
                observed_mask,
            )
            prompts = self.vlm_manager.text_augmented_learner(
                observed_data,
                self.config.content,
                self.config.history,
                observed_mask,
            )
            prompts = self.vlm_manager.append_sample_notes(prompts, notes_text)

        vlm_embeddings, attention_mask = self.vlm_manager.process_inputs(
            batch_size, images, prompts, record_ids, getattr(self.config, 'dataset', None)
        )
        vlm_embeddings = vlm_embeddings.to(torch.float32)
        multimodal_features = self.qbe(vlm_embeddings, attention_mask)

        gate_input = self._compute_gate_input(observed_data, observed_mask)
        weights = self.gating_network(gate_input)
        temporal_weight = weights[:, :, 0].unsqueeze(-1)
        multimodal_weight = weights[:, :, 1].unsqueeze(-1)

        attended_features, _ = self.cross_attention(
            query=temporal_features,
            key=multimodal_features,
            value=multimodal_features,
        )
        attended_features = self.cross_attn_output_norm(attended_features)
        fused_features = temporal_features * temporal_weight + attended_features * multimodal_weight
        return self._predict_with_time(tp_to_predict, fused_features)

    def _predict_with_time(self, tp_to_predict, fused_features):
        batch_size = fused_features.size(0)
        n_vars = self.config.enc_in
        if tp_to_predict is None:
            pred_len = self.config.pred_len
            tp_to_predict = torch.arange(pred_len, device=fused_features.device).unsqueeze(0).repeat(batch_size, 1)

        pred_len = tp_to_predict.size(1)
        h = fused_features.unsqueeze(dim=1).repeat(1, pred_len, 1, 1)
        time_pred = tp_to_predict.unsqueeze(dim=-1).repeat(1, 1, n_vars).unsqueeze(dim=-1)
        h = torch.cat([h, time_pred], dim=-1)
        return self.predict_decoder(h).squeeze(dim=-1)
