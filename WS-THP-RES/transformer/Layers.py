import torch.nn as nn

from transformer.SubLayers import MultiHeadAttention, PositionwiseFeedForward
from transformer.WSRB import WakeSleepResidualBlock


class EncoderLayer(nn.Module):
    """The attention residual is identical for ordinary and plastic layers."""

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1, normalize_before=True):
        super().__init__()
        self.slf_attn = MultiHeadAttention(
            n_head, d_model, d_k, d_v, dropout=dropout, normalize_before=normalize_before)
        self.pos_ffn = PositionwiseFeedForward(
            d_model, d_inner, dropout=dropout, normalize_before=normalize_before)

    def forward(self, enc_input, non_pad_mask=None, slf_attn_mask=None, *,
                working=None, return_memory=False, semantic_only=False):
        x, attn = self.slf_attn(enc_input, enc_input, enc_input, mask=slf_attn_mask)
        if non_pad_mask is not None:
            x = x * non_pad_mask
        if isinstance(self.pos_ffn, WakeSleepResidualBlock):
            output = self.pos_ffn(x, non_pad_mask, working=working, return_memory=return_memory, semantic_only=semantic_only)
            if return_memory:
                h, memory = output
                return h, attn, memory
            return output, attn
        if working is not None or return_memory or semantic_only:
            raise ValueError("Memory options require a Wake-Sleep Residual Block")
        h = self.pos_ffn(x)
        return (h if non_pad_mask is None else h * non_pad_mask), attn
