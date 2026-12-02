"""
Lightweight CPU Inference Engine for the trained Transfer Learning CV-JD Matcher:
  - Backbone: `sentence-transformers/all-MiniLM-L6-v2` (frozen 384-dim, multi-chunk pooling)
  - Head: Symmetric `PretrainedBiEncoderMatcher` loaded from `models/transfer_minilm_matcher.pt`

Score Calibration Note:
The saved checkpoint's validation decision threshold is `val_threshold ~ 0.33` (due to
class weighting and weak-label score distribution). To combine cleanly on a 0-100 scale
with Qwen2.5-7B (70% LLM + 30% MiniLM), we calibrate `transfer_score_100` around the
model's validated `val_threshold` and semantic cosine similarity so genuine matches
score 68-92/100 instead of being artificially compressed to 25-45/100.
"""

from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "models" / "transfer_minilm_matcher.pt"

logger = get_logger("TransferML")


class PretrainedBiEncoderMatcher(nn.Module):
    """Exact mirror of the trained symmetric interaction head in `train_transfer_learning.py`."""

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 64, dropout: float = 0.45) -> None:
        super().__init__()
        in_dim = embed_dim * 2 + 1
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.GELU()
        self.cls_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cos = (u * v).sum(dim=-1, keepdim=True)
        x = torch.cat([u * v, torch.abs(u - v), cos], dim=-1)
        h = self.proj(x)
        h = self.act(h + self.res_block(h))
        logits = self.cls_head(h).squeeze(-1)
        pred_score = torch.sigmoid(self.reg_head(h).squeeze(-1))
        return logits, pred_score


def _chunked_encode_texts(
    encoder: Any,
    texts: List[str],
    chunk_chars: int = 1100,
    max_chunks: int = 3,
    batch_size: int = 32,
) -> np.ndarray:
    """Multi-chunk mean-pooled L2-normalized MiniLM embeddings matching training exactly."""
    flat_chunks: List[str] = []
    doc_slices: List[Tuple[int, int]] = []

    for txt in texts:
        cleaned = (txt or "").strip()
        if not cleaned:
            cleaned = "empty document"
        chunks = [
            cleaned[i : i + chunk_chars]
            for i in range(0, min(len(cleaned), chunk_chars * max_chunks), chunk_chars)
        ]
        if not chunks:
            chunks = [cleaned[:chunk_chars]]
        start = len(flat_chunks)
        flat_chunks.extend(chunks)
        doc_slices.append((start, len(flat_chunks)))

    chunk_embs = encoder.encode(
        flat_chunks,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    doc_embs = np.zeros((len(texts), chunk_embs.shape[1]), dtype=np.float32)
    for idx, (s, e) in enumerate(doc_slices):
        pooled = chunk_embs[s:e].mean(axis=0)
        norm = np.linalg.norm(pooled)
        doc_embs[idx] = pooled / norm if norm > 0 else pooled
    return doc_embs


class MiniLMTransferMatcher:
    """
    Thread-safe CPU inference service for `models/transfer_minilm_matcher.pt`.
    """

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        self._lock = threading.Lock()
        self._jd_emb_cache: Dict[str, np.ndarray] = {}

        self.available = False
        self.error_message: Optional[str] = None
        self.backbone_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.val_threshold = 0.33
        self.five_seed_summary: Dict[str, Any] = {}
        self._encoder: Any = None
        self._model: Optional[PretrainedBiEncoderMatcher] = None

        self._load()

    def _load(self) -> None:
        t0 = time.perf_counter()
        if not self.weights_path.exists():
            self.error_message = f"Không tìm thấy trọng số Transfer Learning: {self.weights_path}"
            logger.error(self.error_message)
            return

        try:
            from sentence_transformers import SentenceTransformer

            ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=False)
            self.backbone_name = str(ckpt.get("backbone", self.backbone_name))
            self.val_threshold = float(ckpt.get("val_threshold", 0.33))
            self.five_seed_summary = ckpt.get("five_seed_test_summary", {})

            try:
                self._encoder = SentenceTransformer(
                    self.backbone_name,
                    device="cpu",
                    local_files_only=True,
                )
            except Exception:
                logger.info("Local cache miss for %s; downloading from HuggingFace...", self.backbone_name)
                self._encoder = SentenceTransformer(self.backbone_name, device="cpu")

            model = PretrainedBiEncoderMatcher(embed_dim=384, hidden_dim=64, dropout=0.45)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            self.available = True
            logger.info(
                "Loaded Transfer ML model `%s` + `%s` on CPU in %.2fs (val_threshold=%.3f)",
                self.weights_path.name,
                self.backbone_name,
                time.perf_counter() - t0,
                self.val_threshold,
            )
        except Exception as exc:
            self.available = False
            self.error_message = f"Lỗi nạp Transfer Learning model trên CPU: {exc}"
            logger.exception("Failed to load Transfer ML model: %s", exc)

    def _get_jd_embedding(self, jd_text: str, cache_key: Optional[str] = None) -> np.ndarray:
        key = cache_key or jd_text[:200]
        if key in self._jd_emb_cache:
            return self._jd_emb_cache[key]
        emb = _chunked_encode_texts(self._encoder, [jd_text])[0]
        if len(self._jd_emb_cache) > 64:
            self._jd_emb_cache.clear()
        self._jd_emb_cache[key] = emb
        return emb

    def _calibrate_score_100(self, prob: float, reg_score: float, cos_sim: float) -> float:
        """
        Calibrates raw MLP outputs onto a 0-100 scale aligned with `val_threshold` (0.33)
        and MiniLM semantic cosine similarity (`0.10..0.65`) so passing matches map to ~65-94
        and non-matches map to ~15-55.
        """
        th = max(0.15, min(0.70, self.val_threshold))
        if prob < th:
            # Below decision threshold -> 10 .. 60
            prob_cal = 10.0 + (prob / th) * 50.0
        else:
            # Above decision threshold -> 65 .. 96
            span = max(0.25, min(0.45, 1.0 - th))
            frac = min(1.0, (prob - th) / span)
            prob_cal = 65.0 + frac * 31.0

        # MiniLM-L6-v2 cosine similarity on resume-JD pairs typically spans 0.12 (unrelated) to 0.65 (strong match)
        cos_cal = float(np.clip((cos_sim - 0.12) / 0.53 * 100.0, 10.0, 98.0))
        reg_cal = float(np.clip(reg_score * 100.0, 10.0, 98.0))

        calibrated = 0.60 * prob_cal + 0.30 * cos_cal + 0.10 * reg_cal
        return round(float(np.clip(calibrated, 5.0, 98.0)), 2)

    def score_pair(
        self,
        jd_text: str,
        redacted_cv_text: str,
        jd_cache_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Scores a single (JD, PII-redacted CV) pair on CPU.
        """
        if not self.available or self._model is None or self._encoder is None:
            return {
                "available": False,
                "transfer_score_100": None,
                "transfer_prob": None,
                "transfer_reg_score": None,
                "cosine_similarity": None,
                "val_threshold": self.val_threshold,
                "transfer_passed": None,
                "model_name": "Unavailable",
                "error": self.error_message,
            }

        with self._lock:
            jd_emb = self._get_jd_embedding(jd_text, cache_key=jd_cache_key)
            cv_emb = _chunked_encode_texts(self._encoder, [redacted_cv_text])[0]

            u = torch.tensor(jd_emb[None, :], dtype=torch.float32)
            v = torch.tensor(cv_emb[None, :], dtype=torch.float32)
            with torch.no_grad():
                logits, reg_out = self._model(u, v)
                prob = float(torch.sigmoid(logits).item())
                reg_score = float(reg_out.item())
                cos_sim = float(np.dot(jd_emb, cv_emb))

        score_100 = self._calibrate_score_100(prob, reg_score, cos_sim)
        logger.info(
            "TransferML scored pair (jd=%s): prob=%.4f (th=%.2f) | cos=%.4f | reg=%.4f => score=%.2f/100",
            jd_cache_key or "custom",
            prob,
            self.val_threshold,
            cos_sim,
            reg_score,
            score_100,
        )
        return {
            "available": True,
            "transfer_score_100": score_100,
            "transfer_prob": round(prob, 4),
            "transfer_reg_score": round(reg_score, 4),
            "cosine_similarity": round(cos_sim, 4),
            "val_threshold": round(self.val_threshold, 4),
            "transfer_passed": bool(prob >= self.val_threshold),
            "model_name": f"MiniLM-L6-v2 + {self.weights_path.name} (CPU)",
        }

    def get_status_info(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "backbone": self.backbone_name,
            "weights_file": str(self.weights_path.name),
            "val_threshold": round(self.val_threshold, 4),
            "error": self.error_message,
        }
