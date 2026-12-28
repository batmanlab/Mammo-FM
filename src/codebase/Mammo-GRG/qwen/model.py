"""Mammo-GRG with frozen Mammo-FM grids and a Qwen language decoder."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from fetch import base_path
from projector import build_vision_projector

WIDTH = {"9b": 4096, "27b": 5120}


def load_decoder(variant, model_path, device):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    path = base_path(variant, model_path)
    cfg = Qwen3_5TextConfig.from_pretrained(path, local_files_only=True)
    if cfg.hidden_size != WIDTH[variant] or cfg.tie_word_embeddings:
        raise ValueError("Unexpected text decoder geometry")
    lm, info = Qwen3_5ForCausalLM.from_pretrained(
        path,
        config=cfg,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
    )
    for attr in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys"):
        if info.get(attr):
            raise RuntimeError(f"Qwen loading {attr}: {str(info[attr])[:250]}")
    return lm.to(device)


def enable_fast_kernels():
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    def conv(x, weight, bias, activation=None, **kw):
        return causal_conv1d_fn(x.contiguous(), weight, bias, activation=activation)

    q.causal_conv1d_fn = conv
    q.torch_chunk_gated_delta_rule = chunk_gated_delta_rule


class LoRA(nn.Module):
    """Frozen base with FP32 trainable low-rank factors and BF16 matmuls."""

    def __init__(self, base, rank=128, alpha=256, dropout=0.05):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)
        self.scale, self.drop = alpha / rank, nn.Dropout(dropout)

    def forward(self, x):
        update = self.b(self.a(self.drop(x).to(self.a.weight.dtype)))
        return self.base(x) + update.to(x.dtype) * self.scale


class MammoQwen(nn.Module):
    def __init__(self, lm, token_ids=None, queries=512):
        super().__init__()
        self.lm = lm.requires_grad_(False)
        self.queries = queries
        self.mm_projector = build_vision_projector(
            SimpleNamespace(
                mm_hidden_size=2048,
                mm_context_size=2048,
                mm_n_queries=queries,
                hidden_size=lm.config.hidden_size,
            )
        )
        if token_ids is not None:
            # The vocabulary is untied. Unseen rows have zero gradient and no weight decay.
            table = lm.get_input_embeddings().weight
            ids = torch.tensor(token_ids, dtype=torch.long, device=table.device)
            index = torch.full((table.size(0),), -1, device=table.device, dtype=torch.long)
            index[ids] = torch.arange(len(ids), device=table.device)
            self.register_buffer("token_index", index, persistent=False)
            self.token_rows = nn.Parameter(table[ids].float().clone())
            for name, layer in list(lm.model.layers.named_modules()):
                if isinstance(layer, nn.Linear):
                    lm.model.layers.set_submodule(name, LoRA(layer))

    def embed(self, ids):
        raw = self.lm.get_input_embeddings()(ids)
        if hasattr(self, "token_rows"):
            idx = self.token_index[ids]
            raw = torch.where(
                (idx >= 0)[..., None], self.token_rows[idx.clamp_min(0)].to(raw.dtype), raw
            )
        return raw

    def fuse(self, input_ids, attention_mask, images, labels=None):
        if images.shape[1:] != (4, 1, 2048, 48, 29):
            raise ValueError("Wrong feature shape")
        b, length = input_ids.shape
        maps = images.squeeze(2).flatten(3).transpose(2, 3).reshape(b * 4, 48 * 29, 2048)
        projected = self.mm_projector(maps).reshape(b, 4, self.queries, -1)
        projected = projected + self.mm_projector.view_positional_embeddings[None, :, None, :].to(
            projected.dtype
        )
        slots = input_ids.eq(-200)
        if not torch.all(slots.sum(dim=1) == 4):
            raise ValueError("Each prompt must provide exactly four view slots.")
        positions = torch.arange(length, device=input_ids.device)[None, :] + (
            slots.long().cumsum(1) - slots.long()
        ) * (self.queries - 1)
        starts = positions.masked_select(slots).reshape(b, 4)
        vis = (starts[:, :, None] + torch.arange(self.queries, device=starts.device)).reshape(b, -1)
        row = torch.arange(b, device=input_ids.device)[:, None]
        text = self.embed(input_ids.clamp_min(0))
        new_l = length + 4 * (self.queries - 1)
        fused = text.new_zeros(b, new_l, text.size(-1))
        fused[row, positions] = text
        fused[row, vis] = projected.flatten(1, 2).to(text.dtype)
        mask = attention_mask.new_ones(b, new_l)
        mask[row, positions] = attention_mask
        targets = None
        if labels is not None:
            targets = labels.new_full((b, new_l), -100)
            targets[row, positions] = labels.masked_fill(slots, -100)
        return fused, mask, targets

    def forward(self, **batch):
        inputs, mask, targets = self.fuse(**batch)
        output = self.lm.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False)
        y = targets[:, 1:]
        valid = y.ne(-100)
        # Only assistant targets contribute to loss. Skip vocabulary projection on the 2048 visual slots.
        logits = self.lm.lm_head(output.last_hidden_state[:, :-1][valid])
        return F.cross_entropy(logits.float(), y[valid], reduction="sum"), valid.sum()

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def restore(self, state):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        if names != state.keys():
            raise ValueError("Trainable parameter keys do not match")
        for name, param in self.named_parameters():
            if name in state:
                if state[name].shape != param.shape:
                    raise ValueError("Incompatible checkpoint tensor")
                param.copy_(state[name])
