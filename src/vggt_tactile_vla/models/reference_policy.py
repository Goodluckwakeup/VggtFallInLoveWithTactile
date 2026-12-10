import torch
from torch import nn


class ReferenceActionHead(nn.Module):
    """可训练的动作块参考头，不是预训练 VLA，也不替代实际 VLA 的动作专家。

    language_tokens 必须来自调用方的语言编码器；这里不伪造文本理解。
    真实 VLA 应通过其已有 adapter/cross-attention 接收 interaction tokens。
    """
    def __init__(self, token_dim, language_dim, action_dim, horizon,
                 hidden_dim=256, heads=8):
        super().__init__()
        self.context_projection = nn.Linear(token_dim, hidden_dim)
        self.language_projection = nn.Linear(language_dim, hidden_dim)
        self.action_queries = nn.Parameter(torch.randn(horizon, hidden_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(hidden_dim, heads, 4 * hidden_dim,
                                          dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, action_dim))

    def forward(self, vla_tokens, language_tokens, language_valid=None):
        b = vla_tokens.shape[0]
        if language_valid is None:
            language_valid = torch.ones(language_tokens.shape[:2], device=language_tokens.device, dtype=torch.bool)
        if language_valid.shape != language_tokens.shape[:2] or language_valid.dtype != torch.bool:
            raise ValueError("language_valid must be B,L bool")
        language_tokens = language_tokens.masked_fill(~language_valid[..., None], 0)
        context = self.context_projection(vla_tokens)
        memory = torch.cat((context, self.language_projection(language_tokens)), 1)
        padding = torch.cat((torch.zeros(context.shape[:2], device=context.device, dtype=torch.bool), ~language_valid), 1)
        actions = self.decoder(self.action_queries[None].expand(b, -1, -1), memory,
                               memory_key_padding_mask=padding)
        return self.output(actions)
