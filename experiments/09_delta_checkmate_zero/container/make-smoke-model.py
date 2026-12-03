"""Create a tiny weight fixture with the production Qwen vocabulary and tied head."""
import sys

import torch
from transformers import AutoModelForCausalLM, Qwen3Config


torch.manual_seed(42)
config = Qwen3Config(
    hidden_size=128, intermediate_size=256, num_hidden_layers=2,
    num_attention_heads=2, num_key_value_heads=1, head_dim=64,
    vocab_size=151936, tie_word_embeddings=True, use_cache=False,
)
AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(sys.argv[1])
