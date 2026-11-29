# LLM architecture from scratch

[![Trendshift](https://img.shields.io/badge/Trendshift-View%20Stats-blue)](https://trendshift.io/repositories/304940)

Implementing LLM architectures from scratch for deep understanding of modern LLM architectures.

## Implemented

| Model | Model Size | Modality | Normalization | Positional Encoding | Attention | Mixture of Experts |
| --- | --- | --- | --- | --- | --- | --- |
| [GPT-2 XL](./gpt2-xl) | 1.5B | Text | LayerNorm | Learned Absolute | Multi-Head Self-Attention (causal) | ❌ |
| [Llama3-8B](./llama3-8b) | 8B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ❌ |
| [Llama 3.2-3B](./llama-3-2-3b/) | 3B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ❌ |
| [OlMo 2 7B](./olmo2/) | 7B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ❌ |
| [Phi-4](./phi4/) | 14B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ❌ |
| [DeepSeek v3](./deepseekv3/) | 671B | Text | RMSNorm | RoPE | Multi-head Latent Attention | ✅ |
| [Gemma 3](./gemma3/) | 27B | Text + Image | RMSNorm | RoPE | Sliding window + GQA | ❌ |
| [xLSTM](./xlstm/) | 7B | Text | RMSNorm | RoPE | mLSTM | ❌ |
| [Mistral 3.1 Small](./mistral_3_1/) | 24B | Text + Image | RMSNorm | RoPE | Sliding window + GQA | ❌ |
| [Llama 4 Maverick](./llama4_maverick/) | 400B | Text | RMSNorm | RoPE + NoPE | GQA | ✅ |
| [Qwen3](./qwen3_32b/) | 32B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) |  ❌ |
| [Qwen3 (235B-A22B)](./qwen3_235b_a22b/) | 235B A22B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ✅ |
| [SmolLM3](./smollm3/) | 3B | Text | RMSNorm | RoPE + NoPE | Grouped-Query Attention (causal) |  ❌ |
| [Kimi K2](./kimi_k2/) | 1T | Text | RMSNorm | RoPE | Multi-head Latent Attention | ✅ |
| [GPT OSS](./gpt_oss/) | 120B | Text | RMSNorm | YaRN RoPE | Grouped-Query Attention (causal) | ✅ |
| [GLM 4.5](./glm4_5/) | 355B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ✅ |
| [Grok 2.5](./grok2_5/) | 270B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ✅ |
| [MiniMax M2 (230B)](./minimax_m2/) | 230B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ✅ |
| [Qwen3 Next](./qwen3_next/) | 80B-A3B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ✅ |
| [Ouro Thinking](./ouro_thinking/) | 2.6B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ❌ |
| [OLMo3](./olmo3/) | 32B | Text | RMSNorm | RoPE | Grouped-Query Attention (causal) | ❌ |
| [DeepSeek v3.2](./deepseekv3_2/) | 671B | Text | RMSNorm | YaRN RoPE | Multi-head Latent Attention + DeepSeek Sparse Attention | ✅ |
| [Mistral Large 3](./mistral_3_large/) | 673B-A41B | Text | RMSNorm | YaRN RoPE | Multi-head Latent Attention (causal) | ✅ |

## In progress

- Nemotron 3 Nano (30B-A3B)
- Xiaomi MiMo-V2-Flash (309B)
- GLM-4.7 (355B)
- Arcee AI Trinity Large (400B)
- Kimi K2.5 (1T)
- LongCat-Flash-Lite (68.5B-A3B)
