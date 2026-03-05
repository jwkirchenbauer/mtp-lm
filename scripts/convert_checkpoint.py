#!/usr/bin/env python3
"""Convert litgpt checkpoint to HuggingFace format."""
import sys
from pathlib import Path
from litgpt.scripts.convert_lit_checkpoint import convert_lit_checkpoint

checkpoint_dir = Path(sys.argv[1])
output_dir = Path(sys.argv[2])

convert_lit_checkpoint(
    checkpoint_dir=checkpoint_dir,
    output_dir=output_dir,
    config_class_path="litgpt.transformers_local.llama.configuration_llama.LlamaConfig",
    model_class_path="litgpt.transformers_local.llama.modeling_llama.LlamaForCausalLM",
)
print("Conversion complete!")
