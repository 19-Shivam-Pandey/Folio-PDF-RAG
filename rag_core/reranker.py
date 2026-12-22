"""Local cross-encoder with stable fallback to the incoming order."""
import logging
from pathlib import Path
from threading import Lock

import numpy as np

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, name):
        self.name = name
        self.model = None
        self.lock = Lock()
        self.unavailable = False

    def load(self):
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(self.name)
        if not path.is_dir():
            cached = try_to_load_from_cache(self.name, "config.json")
            if not isinstance(cached, str):
                raise FileNotFoundError("No cached cross-encoder")
            path = Path(cached).parent
        kwargs = dict(local_files_only=True, trust_remote_code=False, token=False)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path.resolve()), **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(path.resolve()), use_safetensors=True, **kwargs)
        if model.config.num_labels != 1:
            raise ValueError("Expected a single relevance score per pair")
        self.model = model.eval()

    def score(self, question, candidates):
        import torch
        with torch.inference_mode():
            batch = self.tokenizer([question] * len(candidates),
                                   [row["body"] for row in candidates],
                                   padding=True, truncation=True, max_length=384, return_tensors="pt")
            return self.model(**batch).logits[:, 0].cpu().numpy()

    def scores(self, question, candidates):
        if not candidates or self.name.lower() == "off":
            return None
        with self.lock:
            if self.unavailable:
                return None
            if self.model is None:
                try:
                    self.load()
                except Exception as exc:
                    self.unavailable = True
                    log.warning("Reranker unavailable (%s). Using RRF.", type(exc).__name__)
                    return None
            try:
                scores = self.score(question, candidates)
                if len(scores) != len(candidates) or not np.isfinite(scores).all():
                    raise ValueError("Invalid relevance scores")
                return scores
            except Exception as exc:
                log.warning("Reranking failed (%s). Using RRF.", type(exc).__name__)
                return None

    def rank(self, question, candidates):
        scores = self.scores(question, candidates) if len(candidates) > 1 else None
        if scores is None:
            return candidates
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [candidates[i] for i in order]
