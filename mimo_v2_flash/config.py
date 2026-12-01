"""
config: https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/main/config.json
"""
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class MiMoV2FlashConfig:
    architectures: list[str] = field(default_factory=lambda: ["MiMoV2FlashForCausalLM"])
    auto_map: dict[str, str] = field(
        default_factory=lambda: {
            "AutoConfig": "configuration_mimo_v2_flash.MiMoV2FlashConfig",
            "AutoModel": "modeling_mimo_v2_flash.MiMoV2FlashModel",
            "AutoModelForCausalLM": "modeling_mimo_v2_flash.MiMoV2FlashForCausalLM",
        }
    )
    quantization_config: dict[str, Any] = field(
        default_factory=lambda: {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "packed_modules_mapping": {},
            "quant_method": "fp8",
            "ignored_layers": [f"model.layers.{i}.self_attn.o_proj" for i in range(48)]
            + ["model.decoder.self_attn.o_proj"],
            "weight_block_size": [128, 128],
        }
    )
    attention_dropout: float = 0.0
    attention_value_scale: float = 0.707
    hidden_act: str = "silu"
    hidden_size: int = 4096
    initializer_range: float = 0.02
    intermediate_size: int = 16384
    max_position_embeddings: int = 262144
    model_type: str = "mimo_v2_flash"
    num_attention_heads: int = 64
    head_dim: int = 192
    num_hidden_layers: int = 48
    num_key_value_heads: int = 4
    layernorm_epsilon: float = 1e-05
    rope_theta: float = 5000000
    tie_word_embeddings: bool = False
    torch_dtype: str = "bfloat16"
    transformers_version: str = "4.40.1"
    use_cache: bool = True
    vocab_size: int = 152576
    partial_rotary_factor: float = 0.334
    sliding_window: int = 128
    swa_rope_theta: float = 10000
    attention_bias: bool = False
    v_head_dim: int = 128
    hybrid_layer_pattern: list[int] = field(
        default_factory=lambda: [0, 1, 1, 1, 1] + [0, 1, 1, 1, 1, 1] * 7 + [0]
    )
    add_swa_attention_sink_bias: bool = True
    add_full_attention_sink_bias: bool = False
    sliding_window_size: int = 128
    attention_chunk_size: int = 128
    moe_layer_freq: list[int] = field(default_factory=lambda: [0] + [1] * 47)
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 256
    n_shared_experts: Optional[int] = None
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    n_group: int = 1
    topk_group: int = 1
    topk_method: str = "noaux_tc"
    routed_scaling_factor: Optional[float] = None
    swa_num_attention_heads: int = 64
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 192
    swa_v_head_dim: int = 128
