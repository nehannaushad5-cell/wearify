"""CatVTON attention processors matching the official reference architecture.

Includes:
- ``SkipAttnProcessor``: Bypasses text cross-attention blocks (``attn2``).
- ``AttnProcessor2_0``: Official PyTorch SDPA self-attention processor.
- ``QueryChunkedSelfAttnProcessor``: Memory-bounded variant slicing queries and
  attention heads when sequence lengths exceed ``query_chunk_size`` so Apple M2
  MPS avoids multi-gigabyte ``(B, H, N, N)`` allocation spikes while matching
  ``AttnProcessor2_0`` numerically.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


class SkipAttnProcessor(torch.nn.Module):
    """Bypass cross-attention blocks since CatVTON conditions via spatial concat."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        return hidden_states


class AttnProcessor2_0(torch.nn.Module):
    """Reference SDPA attention processor used in official CatVTON."""

    def __init__(
        self,
        hidden_size: int | None = None,
        cross_attention_dim: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "AttnProcessor2_0 requires PyTorch >= 2.0 with scaled_dot_product_attention."
            )

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape
            if encoder_hidden_states is None
            else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        hidden_states = self._compute_attention(query, key, value, attention_mask)

        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim
        )
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states

    def _compute_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )


class QueryChunkedSelfAttnProcessor(AttnProcessor2_0):
    """Per-head, query-chunked SDPA preserving exact attention semantics on tight MPS RAM."""

    def __init__(
        self,
        hidden_size: int | None = None,
        cross_attention_dim: int | None = None,
        query_chunk_size: int = 1024,
        slice_heads: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            cross_attention_dim=cross_attention_dim,
            **kwargs,
        )
        if query_chunk_size < 1:
            raise ValueError("query_chunk_size must be >= 1.")
        self.query_chunk_size = int(query_chunk_size)
        self.slice_heads = bool(slice_heads)

    def _compute_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return chunked_scaled_dot_product_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
            query_chunk_size=self.query_chunk_size,
            slice_heads=self.slice_heads,
        )


def chunked_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    query_chunk_size: int = 1024,
    slice_heads: bool = True,
) -> torch.Tensor:
    """Compute SDPA chunked over heads and query sequence positions.

    Since softmax normalizes strictly along the key dimension and heads are
    mutually independent, slicing along (head, query_pos) preserves identical
    mathematical output to unchunked SDPA while bounding intermediate score
    allocations to O(query_chunk_size * key_len) per head.
    """
    _batch, num_heads, q_len, _head_dim = query.shape
    if q_len <= query_chunk_size and not slice_heads:
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )

    if not slice_heads:
        q_chunks = []
        for start in range(0, q_len, query_chunk_size):
            end = min(q_len, start + query_chunk_size)
            mask_slice = (
                attention_mask[:, :, start:end, :]
                if attention_mask is not None
                else None
            )
            q_chunks.append(
                F.scaled_dot_product_attention(
                    query[:, :, start:end, :],
                    key,
                    value,
                    attn_mask=mask_slice,
                    dropout_p=0.0,
                    is_causal=False,
                )
            )
        return torch.cat(q_chunks, dim=2)

    out = torch.empty_like(query)
    for h_idx in range(num_heads):
        k_h = key[:, h_idx : h_idx + 1, :, :]
        v_h = value[:, h_idx : h_idx + 1, :, :]
        for start in range(0, q_len, query_chunk_size):
            end = min(q_len, start + query_chunk_size)
            q_chunk = query[:, h_idx : h_idx + 1, start:end, :]
            mask_slice = None
            if attention_mask is not None:
                m_h = 0 if attention_mask.shape[1] == 1 else h_idx
                mask_slice = attention_mask[:, m_h : m_h + 1, start:end, :]
            out[:, h_idx : h_idx + 1, start:end, :] = F.scaled_dot_product_attention(
                q_chunk,
                k_h,
                v_h,
                attn_mask=mask_slice,
                dropout_p=0.0,
                is_causal=False,
            )
    return out


def get_catvton_trainable_attention_modules(unet: torch.nn.Module) -> torch.nn.ModuleList:
    """Return the 16 leaf UNet self-attention (``.attn1``) blocks in traversal order."""
    attn_blocks = torch.nn.ModuleList()
    for name, module in unet.named_modules():
        if name.endswith(".attn1"):
            attn_blocks.append(module)
    return attn_blocks


def load_catvton_attention_weights(
    unet: torch.nn.Module,
    ckpt_state_dict: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.float16,
) -> dict[str, int]:
    """Load CatVTON attn1 safetensors into UNet .attn1 blocks with exact shape checks.

    CatVTON's upstream checkpoint prefixes the 16 ``.attn1`` blocks with ModuleList
    indices (either ``0..15`` or Diffusers-0.25 stride-8 ``0, 8, ..., 120``). Mapping
    sorted group prefixes 1-to-1 against leaf ``.attn1`` blocks avoids index drift
    across Diffusers versions and verifies every tensor shape strictly.
    """
    attn1_leafs = [
        (name, module)
        for name, module in unet.named_modules()
        if name.endswith(".attn1")
    ]
    if not attn1_leafs:
        raise RuntimeError("UNet contains no '.attn1' blocks.")

    groups = sorted({int(key.split(".", 1)[0]) for key in ckpt_state_dict})
    if len(groups) != len(attn1_leafs):
        raise RuntimeError(
            f"Attention group count mismatch: checkpoint has {len(groups)} blocks, "
            f"UNet has {len(attn1_leafs)} '.attn1' blocks."
        )

    loaded_tensors = 0
    for group_id, (mod_name, mod) in zip(groups, attn1_leafs):
        prefix = f"{group_id}."
        sub_sd = {
            key[len(prefix) :]: tensor.to(dtype=dtype)
            for key, tensor in ckpt_state_dict.items()
            if key.startswith(prefix)
        }
        expected_sd = mod.state_dict()
        if set(sub_sd.keys()) != set(expected_sd.keys()):
            raise RuntimeError(
                f"Attention key mismatch on '{mod_name}' (group {group_id}): "
                f"missing={sorted(set(expected_sd.keys()) - set(sub_sd.keys()))}, "
                f"unexpected={sorted(set(sub_sd.keys()) - set(expected_sd.keys()))}"
            )
        for param_key, expected_tensor in expected_sd.items():
            if sub_sd[param_key].shape != expected_tensor.shape:
                raise RuntimeError(
                    f"Attention shape mismatch on '{mod_name}.{param_key}': "
                    f"expected {tuple(expected_tensor.shape)}, got {tuple(sub_sd[param_key].shape)}"
                )
        mod.load_state_dict(sub_sd, strict=True)
        loaded_tensors += len(sub_sd)

    return {"attn1_blocks": len(attn1_leafs), "loaded_tensors": loaded_tensors}


def init_catvton_adapter(
    unet,
    cross_attn_cls=SkipAttnProcessor,
    self_attn_cls=None,
    cross_attn_dim: int | None = None,
    **kwargs,
) -> torch.nn.ModuleList:
    """Configure CatVTON UNet attention processors following official model/utils.py."""
    if cross_attn_dim is None:
        cross_attn_dim = unet.config.cross_attention_dim

    attn_procs = {}
    for name in unet.attn_processors.keys():
        resolved_cross_dim = None if name.endswith("attn1.processor") else cross_attn_dim
        if name.startswith("mid_block"):
            hidden_size = unet.config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks.")])
            hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
        elif name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks.")])
            hidden_size = unet.config.block_out_channels[block_id]
        else:
            hidden_size = unet.config.block_out_channels[-1]

        if resolved_cross_dim is None:
            proc_cls = self_attn_cls or AttnProcessor2_0
            attn_procs[name] = proc_cls(
                hidden_size=hidden_size,
                cross_attention_dim=None,
                **kwargs,
            )
        else:
            attn_procs[name] = cross_attn_cls(
                hidden_size=hidden_size,
                cross_attention_dim=resolved_cross_dim,
                **kwargs,
            )

    unet.set_attn_processor(attn_procs)
    return torch.nn.ModuleList(unet.attn_processors.values())
