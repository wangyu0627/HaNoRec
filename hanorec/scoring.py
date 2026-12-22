"""One causal scoring path for SFT, pairwise DPO, validation and test."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class AnswerBatch:
    """Tokenize prompt and response separately so no prompt token contributes to loss."""

    def __init__(self, processor, text_only, cutoff_len):
        self.processor = processor
        self.text_only = text_only
        self.tok = processor if text_only else processor.tokenizer
        self.cutoff_len = cutoff_len
        if self.tok.eos_token_id is None:
            raise ValueError("A chat model with an end-of-turn token is required")

    def encode(self, row, response, eos):
        from PIL import Image

        content = row["messages"][0]["content"]
        paths = row["images"]
        if content.count("<image>") != len(paths):
            raise ValueError("Image placeholders and history images do not match")
        if "<|" in content or "<|" in response:
            raise ValueError("Unexpected chat control token in user data")
        marker = "" if self.text_only else "<|vision_start|><|image_pad|><|vision_end|>"
        if self.text_only:
            content = content.replace("[image unavailable] ", "").replace("<image> ", "")
        content = content.replace("<image>", marker)
        chat = [{"role": "user", "content": content}]
        formatter = self.tok if self.tok.chat_template else self.processor
        prefix = formatter.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        if self.text_only:
            data = self.tok(prefix, add_special_tokens=False, return_tensors="pt")
        else:
            images = []
            for path in paths:
                with Image.open(Path(path)) as image:
                    images.append(image.convert("RGB"))
            data = self.processor(text=[prefix], images=images or None, return_tensors="pt",
                                  add_special_tokens=False)
        answer = self.tok.encode(response, add_special_tokens=False)
        if not answer:
            raise ValueError("Empty response")
        if eos:
            answer.append(self.tok.eos_token_id)
        prompt = data["input_ids"][0]
        ids = torch.cat((prompt, torch.tensor(answer, dtype=torch.long)))
        if len(ids) > self.cutoff_len:
            raise ValueError(f"Input has {len(ids)} tokens. Raise cutoff_len or reduce image_max_pixels.")
        labels = ids.clone()
        labels[:len(prompt)] = -100
        return ids, labels, data

    def __call__(self, requests, device, *, eos=True):
        encoded = [self.encode(row, answer, eos) for row, answer in requests]
        ids, labels, features = zip(*encoded)
        pad = self.tok.pad_token_id
        if pad is None:
            pad = self.tok.eos_token_id
        x = pad_sequence(ids, batch_first=True, padding_value=pad)
        batch = {
            "input_ids": x,
            "attention_mask": (torch.arange(x.shape[1])[None, :] <
                               torch.tensor([len(t) for t in ids])[:, None]).long(),
        }
        for key in ("pixel_values", "image_grid_thw"):
            values = [f[key] for f in features if key in f]
            if values:
                batch[key] = torch.cat(values)
        return ({k: v.to(device) for k, v in batch.items()},
                pad_sequence(labels, batch_first=True, padding_value=-100).to(device))


def answer_logps(model, batch, labels, *, compact=True):
    """Sum log probabilities of answer tokens, including the EOS when requested."""
    targets = labels[:, 1:]
    rows, cols = (targets != -100).nonzero(as_tuple=True)
    counts = torch.bincount(rows, minlength=len(labels))
    if (counts == 0).any():
        raise ValueError("At least one example has no answer tokens")
    hook = None
    if compact:
        # Qwen2 / Qwen2.5-VL 4.49 apply a linear output head. Project only the
        # positions that predict an answer, avoiding a [batch, 4096, vocab] tensor.
        module = getattr(model, "module", model)
        head = module.get_output_embeddings()
        hook = head.register_forward_pre_hook(lambda _, args: (args[0][rows, cols].unsqueeze(0),))
    try:
        logits = model(**batch, use_cache=False, return_dict=True).logits
    finally:
        if hook is not None:
            hook.remove()
    selected = logits[0] if compact else logits[rows, cols]
    token_logps = -F.cross_entropy(selected.float(), targets[rows, cols], reduction="none")
    summed = token_logps.new_zeros(len(labels)).index_add(0, rows, token_logps)
    if not torch.isfinite(summed).all():
        raise FloatingPointError("Non-finite response score")
    return summed, counts


def score_one(row, scores, hit):
    """Return one auditable record. Never infer ground truth from generated text."""
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid candidate score")
    result = {"user_id": row["user_id"], "target_item_id": row["target_item_id"]}
    if hit == 1:
        if len(scores) != 2:
            raise ValueError("Expected scores for Yes and No")
        truth = row["messages"][1]["content"]
        if truth not in ("Yes", "No") or (truth == "Yes") != (row["query_item_id"] == row["target_item_id"]):
            raise ValueError("Binary response and query ID disagree")
        result.update(label=int(truth == "Yes"), query_item_id=row["query_item_id"],
                      score=scores[0] - scores[1], logp_yes=scores[0], logp_no=scores[1])
        return result
    ids = row["candidate_item_ids"]
    if hit != 3 or len(set(ids)) != 10 or len(ids) != 10 or len(scores) != 10:
        raise ValueError("Ranking requires exactly ten distinct candidates")
    if len(set(row["candidate_titles"])) != 10 or result["target_item_id"] not in ids:
        raise ValueError("Ambiguous candidate set or absent ground truth")
    ordered = sorted(range(10), key=lambda i: -scores[i])
    result.update(candidate_item_ids=ids, scores=scores, top3=[ids[i] for i in ordered[:3]])
    return result


def metrics(records, hit):
    if not records or len({r["user_id"] for r in records}) != len(records):
        raise ValueError("Expected one prediction per user and a non-empty split")
    n = len(records)
    if hit == 1:
        from sklearn.metrics import roc_auc_score
        labels = [r["label"] for r in records]
        if set(labels) != {0, 1}:
            raise ValueError("AUC requires both positive and negative test queries")
        return {"n": n, "AUC": float(roc_auc_score(labels, [r["score"] for r in records]))}
    hits, dcg = 0, 0.0
    for r in records:
        if r["target_item_id"] in r["top3"]:
            hits += 1
            dcg += 1 / math.log2(r["top3"].index(r["target_item_id"]) + 2)
    return {"n": n, "HR@3": hits / n, "NDCG@3": dcg / n}


@torch.inference_mode()
def evaluate(model, rows, builder, hit, device, batch_size):
    model.eval()
    out = []
    for row in rows:
        answers = ["Yes", "No"] if hit == 1 else row["candidate_titles"]
        scores = []
        for start in range(0, len(answers), batch_size):
            requests = [(row, t) for t in answers[start:start+batch_size]]
            batch, labels = builder(requests, device, eos=(hit == 3))
            ll, lengths = answer_logps(model, batch, labels)
            # Score complete titles with length normalization to avoid a short-title prior.
            scores.extend((ll if hit == 1 else ll / lengths).tolist())
        out.append(score_one(row, scores, hit))
    return metrics(out, hit), out
