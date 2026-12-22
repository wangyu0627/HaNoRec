"""Export merged SFT or SFT+DPO weights without hard-coded dataset paths."""
import argparse
from pathlib import Path


def main():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sft", required=True, help="Selected SFT epoch directory")
    parser.add_argument("--dpo", help="Selected DPO epoch directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cls = AutoModelForCausalLM if args.text_only else Qwen2_5_VLForConditionalGeneration
    processor = AutoTokenizer if args.text_only else AutoProcessor
    model = cls.from_pretrained(args.model, torch_dtype="auto")
    for adapter in (args.sft, args.dpo):
        if adapter:
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output, safe_serialization=True)
    processor.from_pretrained(args.model).save_pretrained(args.output)


if __name__ == "__main__":
    main()
