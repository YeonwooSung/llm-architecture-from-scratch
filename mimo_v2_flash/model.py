import torch
from torch import nn
from torch.nn import functional as F

from config import MiMoV2FlashConfig


class MiMoV2FlashRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        if eps <= 0:
            raise ValueError("layernorm_epsilon must be positive")
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class RoPE(nn.Module):
    """Rotate only the leading features, using a separate base for SWA."""

    def __init__(self, config: MiMoV2FlashConfig, is_swa: bool = False):
        super().__init__()
        head_dim = config.swa_head_dim if is_swa else config.head_dim
        self.dim = int(head_dim * config.partial_rotary_factor)
        self.theta = config.swa_rope_theta if is_swa else config.rope_theta
        self.max_seq_len = config.max_position_embeddings
        if not 0 < self.dim <= head_dim or self.dim % 2:
            raise ValueError("The partial rotary dimension must be positive, even, and <= head_dim")
        if self.theta <= 0 or self.max_seq_len <= 0:
            raise ValueError("RoPE base and max_position_embeddings must be positive")

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        batch, _, length, _ = x.shape
        if length > self.max_seq_len:
            raise ValueError("Sequence exceeds max_position_embeddings")
        if position_ids is None:
            position_ids = torch.arange(length, device=x.device)[None]
        if position_ids.shape not in ((1, length), (batch, length)):
            raise ValueError("position_ids must have shape [1 or batch, sequence]")
        if position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("position_ids must contain integer positions")
        if (position_ids < 0).any() or (position_ids >= self.max_seq_len).any():
            raise ValueError("position_ids must be within max_position_embeddings")

        # Compute frequencies on demand in float32, including after .bfloat16().
        frequencies = self.theta ** (-torch.arange(0, self.dim, 2, device=x.device).float() / self.dim)
        angles = position_ids.to(device=x.device, dtype=torch.float32)[..., None] * frequencies
        angles = torch.cat((angles, angles), dim=-1)[:, None]
        rotary, unchanged = x[..., :self.dim], x[..., self.dim:]
        left, right = rotary.chunk(2, dim=-1)
        rotated = rotary * angles.cos().to(x.dtype) + torch.cat((-right, left), -1) * angles.sin().to(x.dtype)
        return torch.cat((rotated, unchanged), dim=-1)


class MiMoV2FlashAttention(nn.Module):
    """Hybrid GQA with unequal Q/K and value widths and optional sink logits."""

    def __init__(self, config: MiMoV2FlashConfig, layer_idx: int = 0):
        super().__init__()
        if not 0 <= layer_idx < len(config.hybrid_layer_pattern):
            raise ValueError("hybrid_layer_pattern must specify each decoder layer")
        pattern = config.hybrid_layer_pattern[layer_idx]
        if pattern not in (0, 1):
            raise ValueError("Attention patterns must be 0 (full) or 1 (sliding)")

        self.is_swa = pattern == 1
        self.num_heads = config.swa_num_attention_heads if self.is_swa else config.num_attention_heads
        self.num_kv_heads = config.swa_num_key_value_heads if self.is_swa else config.num_key_value_heads
        self.head_dim = config.swa_head_dim if self.is_swa else config.head_dim
        self.v_head_dim = config.swa_v_head_dim if self.is_swa else config.v_head_dim
        if min(self.num_heads, self.num_kv_heads, self.head_dim, self.v_head_dim) <= 0:
            raise ValueError("Attention dimensions and head counts must be positive")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("Query head count must be a multiple of KV head count")

        self.window = config.sliding_window if self.is_swa else None
        if self.window is not None and self.window <= 0:
            raise ValueError("sliding_window must be positive")
        if not 0 <= config.attention_dropout <= 1:
            raise ValueError("attention_dropout must be between 0 and 1")

        self.dropout = config.attention_dropout
        self.v_scale = config.attention_value_scale
        self.rope = RoPE(config, self.is_swa)

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.v_head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)
        use_sink = config.add_swa_attention_sink_bias if self.is_swa else config.add_full_attention_sink_bias
        self.attention_sink_bias = nn.Parameter(torch.zeros(self.num_heads)) if use_sink else None


    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.v_head_dim).transpose(1, 2)
        q, k = self.rope(q, position_ids), self.rope(k, position_ids)
        if self.v_scale is not None:
            v = v * self.v_scale
        repeats = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)

        indices = torch.arange(length, device=x.device)
        distance = indices[:, None] - indices[None, :]
        allowed = (distance >= 0)[None, None]
        if self.window is not None:
            # The window includes the current token, as in HF's causal mask.
            allowed = allowed & (distance < self.window)
        if attention_mask is not None:
            if attention_mask.shape != (batch, length):
                raise ValueError("attention_mask must have shape [batch, sequence]")
            allowed = allowed & attention_mask.to(device=x.device, dtype=torch.bool)[:, None, None, :]

        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) * self.head_dim ** -0.5
            scores = scores.masked_fill(~allowed, -torch.inf)
            if self.attention_sink_bias is not None:
                # This extra softmax entry absorbs mass and has a zero value.
                sink = self.attention_sink_bias.float()[None, :, None, None].expand(batch, -1, length, 1)
                weights = F.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
            else:
                # Fully padded query rows contribute zero rather than NaN.
                has_keys = allowed.any(dim=-1, keepdim=True)
                weights = F.softmax(scores.masked_fill(~has_keys, 0), dim=-1).masked_fill(~allowed, 0)
        weights = F.dropout(weights, p=self.dropout, training=self.training).to(v.dtype)
        result = (weights @ v).transpose(1, 2).reshape(batch, length, self.num_heads * self.v_head_dim)
        return self.o_proj(result)


class MiMoV2FlashMLP(nn.Module):
    """Bias-free SwiGLU for both dense FFNs and routed experts."""

    def __init__(self, config: MiMoV2FlashConfig, intermediate_size: int | None = None):
        super().__init__()
        if config.hidden_act != "silu":
            raise NotImplementedError("Only hidden_act='silu' is supported")
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        if width <= 0:
            raise ValueError("Intermediate dimensions must be positive")
        self.gate_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiMoV2FlashMoEGate(nn.Module):
    """Sigmoid routing; correction bias affects selection, not mixture weights."""

    def __init__(self, config: MiMoV2FlashConfig):
        super().__init__()
        if config.scoring_func != "sigmoid" or config.topk_method != "noaux_tc":
            raise NotImplementedError("Only sigmoid routing with noaux_tc is supported")
        if config.n_group <= 0 or config.n_routed_experts <= 0 or config.n_routed_experts % config.n_group:
            raise ValueError("n_group must be positive and divide n_routed_experts")
        if not 1 <= config.topk_group <= config.n_group:
            raise ValueError("topk_group must be between 1 and n_group")
        per_group = config.n_routed_experts // config.n_group
        if config.n_group > 1 and per_group < 2:
            raise ValueError("Grouped routing requires at least two experts per group")
        if not 1 <= config.num_experts_per_tok <= config.topk_group * per_group:
            raise ValueError("num_experts_per_tok exceeds the available experts")
        self.config = config
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))
        nn.init.normal_(self.weight, std=config.initializer_range)
        self.e_score_correction_bias = nn.Parameter(torch.zeros(config.n_routed_experts), requires_grad=False)


    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = x.reshape(-1, x.size(-1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = F.linear(tokens.float(), self.weight.float()).sigmoid()
            choices = scores + self.e_score_correction_bias.float()
            if self.config.n_group > 1:
                grouped = choices.view(tokens.size(0), self.config.n_group, -1)
                group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
                groups = group_scores.topk(self.config.topk_group, dim=-1).indices
                allowed = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, groups, True)
                choices = grouped.masked_fill(~allowed[..., None], -torch.inf).flatten(1)
            indices = choices.topk(self.config.num_experts_per_tok, dim=-1).indices
            weights = scores.gather(1, indices)
            if self.config.num_experts_per_tok > 1 and self.config.norm_topk_prob:
                weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            scale = self.config.routed_scaling_factor
            weights = weights * (1.0 if scale is None else scale)
        return indices, weights


class MiMoV2FlashMoE(nn.Module):
    def __init__(self, config: MiMoV2FlashConfig):
        super().__init__()
        if config.n_shared_experts not in (None, 0):
            raise NotImplementedError("MiMo-V2-Flash uses no shared experts")
        self.gate = MiMoV2FlashMoEGate(config)
        self.experts = nn.ModuleList(
            MiMoV2FlashMLP(config, config.moe_intermediate_size) for _ in range(config.n_routed_experts)
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.reshape(-1, x.size(-1))
        indices, weights = self.gate(tokens)
        output = torch.zeros_like(tokens, dtype=torch.float32)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where(indices == expert_id)
            if token_ids.numel() == 0:
                continue
            contribution = expert(tokens[token_ids]).float() * weights[token_ids, slots, None]
            output = output.index_add(0, token_ids, contribution)
        return output.to(x.dtype).reshape_as(x)


class MiMoV2FlashBlock(nn.Module):
    def __init__(self, config: MiMoV2FlashConfig, layer_idx: int = 0):
        super().__init__()
        if not 0 <= layer_idx < len(config.moe_layer_freq) or config.moe_layer_freq[layer_idx] not in (0, 1):
            raise ValueError("moe_layer_freq must specify 0 (dense) or 1 (MoE) for each layer")
        self.input_layernorm = MiMoV2FlashRMSNorm(config.hidden_size, config.layernorm_epsilon)
        self.self_attn = MiMoV2FlashAttention(config, layer_idx)
        self.post_attention_layernorm = MiMoV2FlashRMSNorm(config.hidden_size, config.layernorm_epsilon)
        self.mlp = MiMoV2FlashMoE(config) if config.moe_layer_freq[layer_idx] else MiMoV2FlashMLP(config)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), attention_mask, position_ids)
        return x + self.mlp(self.post_attention_layernorm(x))


class MiMoV2FlashModel(nn.Module):
    """Decoder and language model head returning [batch, sequence, vocab] logits."""

    def __init__(self, config: MiMoV2FlashConfig):
        super().__init__()
        if min(config.num_hidden_layers, config.hidden_size, config.vocab_size) <= 0:
            raise ValueError("Layer counts and model dimensions must be positive")
        if len(config.hybrid_layer_pattern) < config.num_hidden_layers or len(config.moe_layer_freq) < config.num_hidden_layers:
            raise ValueError("Attention and MoE patterns must specify every decoder layer")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(MiMoV2FlashBlock(config, i) for i in range(config.num_hidden_layers))
        self.norm = MiMoV2FlashRMSNorm(config.hidden_size, config.layernorm_epsilon)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)


    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Process token IDs, an optional valid-key mask, and explicit positions.

        attention_mask: [batch, sequence], True/1 for valid keys.
        position_ids: [1 or batch, sequence], defaults to positions from zero.
        Padding masks affect attention only. No KV cache or loss is returned.
        """
        if x.ndim != 2 or x.size(1) == 0:
            raise ValueError("x must have shape [batch, nonempty sequence]")
        if x.size(1) > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings")
        x = self.token_embedding(x)
        for layer in self.layers:
            x = layer(x, attention_mask, position_ids)
        return self.lm_head(self.norm(x))
