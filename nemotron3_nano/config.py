"""
config: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A4B/blob/main/config.json
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Nemotron3NanoConfig:
    architectures: list[str] = field(default_factory=lambda: ["NemotronHForCausalLM"])
    attention_bias: bool = False
    attention_dropout: float = 0.0
    auto_map: dict[str, str] = field(
        default_factory=lambda: {
            "AutoConfig": "configuration_nemotron_h.NemotronHConfig",
            "AutoModel": "modeling_nemotron_h.NemotronHForCausalLM",
            "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM",
        }
    )
    bos_token_id: int = 1
    chunk_size: int = 128
    conv_kernel: int = 4
    eos_token_id: int = 2
    expand: int = 2
    head_dim: int = 128
    hidden_dropout: float = 0.0
    hidden_size: int = 2688
    hybrid_override_pattern: str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    initializer_range: float = 0.02
    intermediate_size: int = 1856
    layer_norm_epsilon: float = 1e-05
    mamba_head_dim: int = 64
    mamba_hidden_act: str = "silu"
    mamba_num_heads: int = 64
    mamba_proj_bias: bool = False
    mamba_ssm_cache_dtype: str = "float32"
    max_position_embeddings: int = 262144
    mlp_bias: bool = False
    mlp_hidden_act: str = "relu2"
    model_type: str = "nemotron_h"
    moe_intermediate_size: int = 1856
    moe_shared_expert_intermediate_size: int = 3712
    n_group: int = 1
    n_groups: int = 8
    n_routed_experts: int = 128
    n_shared_experts: int = 1
    norm_eps: float = 1e-05
    norm_topk_prob: bool = True
    num_attention_heads: int = 32
    num_experts_per_tok: int = 6
    num_hidden_layers: int = 52
    num_key_value_heads: int = 2
    num_logits_to_keep: int = 1
    pad_token_id: int = 0
    partial_rotary_factor: float = 1.0
    rescale_prenorm_residual: bool = True
    residual_in_fp32: bool = False
    rope_theta: float = 10000
    routed_scaling_factor: float = 2.5
    sliding_window: Optional[int] = None
    ssm_state_size: int = 128
    tie_word_embeddings: bool = False
    time_step_floor: float = 0.0001
    time_step_max: float = 0.1
    time_step_min: float = 0.001
    topk_group: int = 1
    torch_dtype: str = "bfloat16"
    transformers_version: str = "4.55.4"
    use_bias: bool = False
    use_cache: bool = True
    use_conv_bias: bool = True
    use_mamba_kernels: bool = True
    vocab_size: int = 131072
