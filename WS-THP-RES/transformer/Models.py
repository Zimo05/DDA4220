import math
import torch
import torch.nn as nn
from transformer.WSRB import WakeSleepResidualBlock

import transformer.Constants as Constants
from transformer.Layers import EncoderLayer


def get_non_pad_mask(seq):
    """ Get the non-padding positions. """

    assert seq.dim() == 2
    return seq.ne(Constants.PAD).type(torch.float).unsqueeze(-1)


def get_attn_key_pad_mask(seq_k, seq_q):
    """ For masking out the padding part of key sequence. """

    # expand to fit the shape of key query attention matrix
    len_q = seq_q.size(1)
    padding_mask = seq_k.eq(Constants.PAD)
    padding_mask = padding_mask.unsqueeze(1).expand(-1, len_q, -1)  # b x lq x lk
    return padding_mask


def get_subsequent_mask(seq):
    """ For masking out the subsequent info, i.e., masked self-attention. """

    sz_b, len_s = seq.size()
    subsequent_mask = torch.triu(
        torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=1)
    subsequent_mask = subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)  # b x ls x ls
    return subsequent_mask


class Encoder(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(
            self,
            num_types, d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout):
        super().__init__()

        if n_layers < 1:
            raise ValueError("THP requires at least one encoder layer")
        self.d_model = d_model

        # position vector, used for temporal encoding
        self.register_buffer('position_vec', torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)]),
            persistent=False)

        # event type embedding
        self.event_emb = nn.Embedding(num_types + 1, d_model, padding_idx=Constants.PAD)

        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def _attention_inputs(self, event_type, event_time, non_pad_mask):
        mask = (get_subsequent_mask(event_type).bool()
                | get_attn_key_pad_mask(event_type, event_type))
        temporal = self.temporal_enc(event_time, non_pad_mask)
        x = self.event_emb(event_type)
        for layer in self.layer_stack[:-1]:
            x, _ = layer(x + temporal, non_pad_mask, mask)
        return x + temporal, mask

    @torch.no_grad()
    def frozen_context(self, event_type, event_time):
        """All causal prefixes up to (but excluding) the adaptive final FFN."""
        if self.training:
            raise RuntimeError("Frozen context requires eval mode")
        valid = get_non_pad_mask(event_type)
        x, mask = self._attention_inputs(event_type, event_time, valid)
        x, _ = self.layer_stack[-1].slf_attn(x, x, x, mask=mask)
        return x * valid

    def forward(self, event_type, event_time, non_pad_mask, *, working=None, return_memory=False, semantic_only=False):
        x, mask = self._attention_inputs(event_type, event_time, non_pad_mask)
        result = self.layer_stack[-1](x, non_pad_mask, mask,
                                     working=working, return_memory=return_memory, semantic_only=semantic_only)
        return (result[0], result[2]) if return_memory else result[0]


class Predictor(nn.Module):
    """ Prediction of next event type. """

    def __init__(self, dim, num_types):
        super().__init__()

        self.linear = nn.Linear(dim, num_types, bias=False)
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, data, non_pad_mask):
        out = self.linear(data)
        out = out * non_pad_mask
        return out


class RNN_layers(nn.Module):
    """
    Optional recurrent layers. This is inspired by the fact that adding
    recurrent layers on top of the Transformer helps language modeling.
    """

    def __init__(self, d_model, d_rnn):
        super().__init__()

        self.rnn = nn.LSTM(d_model, d_rnn, num_layers=1, batch_first=True)
        self.projection = nn.Linear(d_rnn, d_model)

    def forward(self, data, non_pad_mask):
        lengths = non_pad_mask.squeeze(2).long().sum(1).cpu()
        pack_enc_output = nn.utils.rnn.pack_padded_sequence(
            data, lengths.clamp_min(1), batch_first=True, enforce_sorted=False)
        temp = self.rnn(pack_enc_output)[0]
        out = nn.utils.rnn.pad_packed_sequence(
            temp, batch_first=True, total_length=data.size(1))[0]

        out = self.projection(out) * non_pad_mask
        return out


class Transformer(nn.Module):
    """ A sequence to sequence model with attention mechanism. """

    def __init__(
            self,
            num_types, d_model=256, d_rnn=0, d_inner=1024,
            n_layers=4, n_head=4, d_k=64, d_v=64, dropout=0.1, *,
            wsrb=True, rank=16, slots=8, rho=0.9, temperature=0.1, fallback_logit=0.0):
        super().__init__()

        self.encoder = Encoder(
            num_types=num_types,
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
        )

        self.num_types = num_types

        # convert hidden vectors into a scalar
        self.linear = nn.Linear(d_model, num_types)

        # parameter for the weight of time difference
        self.alpha = nn.Parameter(torch.tensor(-0.1))

        # parameter for the softplus function
        self.beta = nn.Parameter(torch.tensor(1.0))

        # OPTIONAL recurrent layer, this sometimes helps
        self.rnn = RNN_layers(d_model, d_rnn) if d_rnn else None

        # prediction of next time stamp
        self.time_predictor = Predictor(d_model, 1)

        # prediction of next event type
        self.type_predictor = Predictor(d_model, num_types)

        if wsrb:
            self.enable_wsrb(rank=rank, slots=slots, rho=rho, temperature=temperature,
                             fallback_logit=fallback_logit)

    def enable_wsrb(self, *, freeze_backbone=False, **options):
        """Upgrade a plain THP in place, before constructing the optimizer."""
        layer = self.encoder.layer_stack[-1]
        base = layer.pos_ffn
        if isinstance(base, WakeSleepResidualBlock):
            raise ValueError("WSRB already enabled")
        block = WakeSleepResidualBlock(base.w_1.in_features, base.w_1.out_features,
                                       base.dropout.p, **options).to(base.w_1.weight)
        if freeze_backbone:
            self.requires_grad_(False)
        block.w_1, block.w_2, block.layer_norm = base.w_1, base.w_2, base.layer_norm
        layer.pos_ffn = block.train(self.training)
        return block

    @torch.no_grad()
    def initialize_keys(self, train_loader, max_queries=8192, iterations=20):
        """Collect bounded, valid training contexts only, with dropout disabled."""
        block = self.encoder.layer_stack[-1].pos_ffn
        if not isinstance(block, WakeSleepResidualBlock):
            raise ValueError("Key initialization requires WSRB")
        if max_queries < block.keys.size(0):
            raise ValueError("max_queries must be at least the number of keys")
        device = block.keys.device
        training = self.training
        self.eval()
        queries = []
        try:
            for times, _, marks in train_loader:
                marks = marks.to(device)
                mask = get_non_pad_mask(marks)
                _, read = self.encoder(marks, times.to(device), mask, return_memory=True)
                q = read.query[mask.squeeze(-1).bool()][:max_queries]
                queries.append(q)
                max_queries -= len(q)
                if max_queries <= 0:
                    break
            if not queries:
                raise ValueError("Empty calibration loader")
            block.fit_keys(torch.cat(queries), iterations)
        finally:
            self.train(training)

    def forward(self, event_type, event_time, *, working=None, return_memory=False, semantic_only=False):
        """
        Return the hidden representations and predictions.
        For a sequence (l_1, l_2, ..., l_N), we predict (l_2, ..., l_N, l_{N+1}).
        Input: event_type: batch*seq_len;
               event_time: batch*seq_len.
        Output: enc_output: batch*seq_len*model_dim;
                type_prediction: batch*seq_len*num_classes (not normalized);
                time_prediction: batch*seq_len*1.
                return_memory=True appends the last FFN's MemoryRead.
        """

        non_pad_mask = get_non_pad_mask(event_type)

        enc_output = self.encoder(event_type, event_time, non_pad_mask,
                                  working=working, return_memory=return_memory, semantic_only=semantic_only)
        if return_memory:
            enc_output, memory = enc_output
        if self.rnn is not None:
            enc_output = self.rnn(enc_output, non_pad_mask)

        time_prediction = self.time_predictor(enc_output, non_pad_mask)

        type_prediction = self.type_predictor(enc_output, non_pad_mask)

        result = enc_output, (type_prediction, time_prediction)
        return (*result, memory) if return_memory else result
