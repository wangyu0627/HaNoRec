"""Small, randomly initialized Qwen checkpoints for offline CPU integration tests."""

from __future__ import annotations

from pathlib import Path


_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
_CHAT = (
    "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' }}"
    "{% if m.content is string %}{{ m.content | replace('<image>', '" + _IMAGE + "') }}"
    "{% else %}{% for part in m.content %}"
    "{% if part.type == 'image' %}" + _IMAGE +
    "{% elif part.type == 'text' %}{{ part.text }}{% endif %}"
    "{% endfor %}{% endif %}{{ '<|im_end|>\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def _tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import Qwen2TokenizerFast

    # All byte values are present, so arbitrary titles remain distinguishable.
    specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
    ]
    merges = [("Y", "e"), ("Ye", "s"), ("N", "o"), ("y", "e"), ("ye", "s"), ("n", "o")]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokens = specials + alphabet + [a + b for a, b in merges]
    backend = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return Qwen2TokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=specials[1:],
        chat_template=_CHAT,
        model_max_length=4096,
    )


def create_model(path: Path, text_only: bool = False) -> Path:
    """Save a real one-layer Qwen2 or Qwen2.5-VL model, without downloading assets."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tokenizer = _tokenizer()
    options = dict(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2025)
        if text_only:
            model = Qwen2ForCausalLM(Qwen2Config(**options))
            tokenizer.save_pretrained(path)
        else:
            from transformers import (
                Qwen2_5_VLConfig,
                Qwen2_5_VLForConditionalGeneration,
                Qwen2_5_VLProcessor,
                Qwen2VLImageProcessor,
            )

            config = Qwen2_5_VLConfig(
                **options,
                image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
                video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
                vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
                vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"),
                rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
                vision_config=dict(
                    depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                    out_hidden_size=32, fullatt_block_indexes=[0],
                ),
            )
            model = Qwen2_5_VLForConditionalGeneration(config)
            processor = Qwen2_5_VLProcessor(
                image_processor=Qwen2VLImageProcessor(min_pixels=28**2, max_pixels=56**2),
                tokenizer=tokenizer,
                chat_template=_CHAT,
            )
            processor.save_pretrained(path)
        model.save_pretrained(path)
    return path
