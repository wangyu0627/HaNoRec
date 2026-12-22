"""Offline integration of real Qwen models, PEFT adapters and HaNoRec scoring."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.hanorec.tiny_model import create_model


_DEPS = ("torch", "transformers", "tokenizers", "peft", "PIL")


@unittest.skipUnless(all(find_spec(p) for p in _DEPS), "Install the training dependencies")
class NativeIntegrationTest(unittest.TestCase):
    def test_qwen2_5_vl_scoring(self):
        self._check_scoring(text_only=False)

    def test_qwen2_text_scoring(self):
        self._check_scoring(text_only=True)

    def _check_scoring(self, text_only):
        import torch
        from peft import LoraConfig, get_peft_model
        from PIL import Image
        from transformers import (
            AutoModelForCausalLM, AutoProcessor, AutoTokenizer,
            Qwen2_5_VLForConditionalGeneration,
        )

        from hanorec.nodo import disable_gradient_checkpointing_for_nodo, perturb_lora_weights
        from hanorec.scoring import AnswerBatch, answer_logps
        from hanorec.trainer.dpo import hanorec_dpo_loss

        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            root = Path(tmp)
            path = create_model(root / "model", text_only=text_only)
            loader = AutoTokenizer if text_only else AutoProcessor
            backbone = AutoModelForCausalLM if text_only else Qwen2_5_VLForConditionalGeneration
            processor = loader.from_pretrained(path, local_files_only=True)
            base = backbone.from_pretrained(path, local_files_only=True)
            model = get_peft_model(base, LoraConfig(
                task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
            ))
            model.train()
            model.gradient_checkpointing_enable()
            with self.assertRaisesRegex(RuntimeError, "gradient checkpointing"):
                with perturb_lora_weights(model, sigma=0.05):
                    self.fail("NoDO accepted checkpointed layers")
            disable_gradient_checkpointing_for_nodo(model)

            image = root / "item.png"
            Image.new("RGB", (56, 56), color="red").save(image)
            prompts = ["A", "Title 2", "Two titles: \N{BLACK SUN WITH RAYS} and Sky"]
            rows = []
            for index, prompt in enumerate(prompts):
                count = 0 if text_only else (2 if index == 2 else 1)
                rows.append({
                    "messages": [{"role": "user", "content": "<image>" * count + prompt}],
                    "images": [str(image)] * count,
                })
            answers = ["Yes", "\N{CHECK MARK}", "A long title", "No", "Book", "X"]
            requests = list(zip(rows * 2, answers, strict=True))
            builder = AnswerBatch(processor, text_only, cutoff_len=512)
            batch, labels = builder(requests, device="cpu")
            self.assertTrue((batch["attention_mask"] == 0).any())
            self.assertTrue((labels[batch["attention_mask"] == 0] == -100).all())
            self.assertEqual("pixel_values" in batch, not text_only)
            if not text_only:
                self.assertEqual(len(batch["image_grid_thw"]), 8)

            # Baseline uses the ordinary full vocabulary projection at every
            # sequence position and the standard shifted causal log likelihood.
            def full_scores():
                logits = model(**batch, use_cache=False).logits[:, :-1].float()
                targets = labels[:, 1:]
                valid = targets != -100
                indices = targets.masked_fill(~valid, 0).unsqueeze(-1)
                selected = logits.log_softmax(-1).gather(-1, indices).squeeze(-1)
                return (selected * valid).sum(-1)

            with torch.no_grad(), model.disable_adapter():
                reference = full_scores()
                compact_reference, lengths = answer_logps(model, batch, labels)
                torch.testing.assert_close(compact_reference, reference, rtol=1e-5, atol=1e-5)
                self.assertEqual(lengths.tolist(), [
                    len(builder.tok.encode(answer, add_special_tokens=False)) + 1
                    for answer in answers
                ])
            params = [p for p in model.parameters() if p.requires_grad]
            self.assertTrue(params)

            def policy_step(compact):
                with perturb_lora_weights(model, sigma=0.05, generator=torch.Generator().manual_seed(13)):
                    scores = answer_logps(model, batch, labels)[0] if compact else full_scores()
                loss, _ = hanorec_dpo_loss(
                    *scores.chunk(2), *reference.chunk(2), torch.tensor([0.9, 1.0, 1.1])
                )
                # Backward happens only after both temporary hook contexts exit.
                return scores.detach(), torch.autograd.grad(loss, params)

            full, full_grads = policy_step(False)
            compact, compact_grads = policy_step(True)
            torch.testing.assert_close(compact, full, rtol=1e-5, atol=1e-5)
            for exact, observed in zip(full_grads, compact_grads, strict=True):
                self.assertTrue(torch.isfinite(observed).all())
                self.assertGreater(observed.norm().item(), 0)
                torch.testing.assert_close(observed, exact, rtol=1e-3, atol=1e-6)
            with torch.no_grad(), model.disable_adapter():
                torch.testing.assert_close(full_scores(), reference)


if __name__ == "__main__":
    unittest.main()
