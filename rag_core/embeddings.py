"""Lazy CPU encoder. Always require cached weights, never fetch on demand."""
from pathlib import Path
from threading import Lock

import numpy as np

from .config import RagError


class Encoder:
    def __init__(self, name):
        self.name = name
        self.model = None
        self.lock = Lock()

    def encode(self, texts):
        try:
            with self.lock:
                if self.model is None:
                    from sentence_transformers import SentenceTransformer
                    from huggingface_hub import try_to_load_from_cache
                    # Resolve locally first. Even offline Hub requests by repo ID can
                    # build authorization headers before looking at cached weights.
                    directory = Path(self.name)
                    if not directory.is_dir():
                        config = try_to_load_from_cache(self.name, "config.json")
                        if not isinstance(config, str):
                            raise FileNotFoundError("No cached embedding snapshot")
                        directory = Path(config).parent
                    self.model = SentenceTransformer(str(directory.resolve()), device="cpu",
                                                     local_files_only=True, trust_remote_code=False,
                                                     token=False)
                vectors = self.model.encode(texts, normalize_embeddings=True,
                                            show_progress_bar=False, convert_to_numpy=True)
            if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
                    or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0)):
                raise ValueError
            return vectors
        except Exception:
            raise RagError(503, "embedding_error",
                           "Embedding failed. Check the local model cache and dependencies.") from None
