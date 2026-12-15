"""Multimodal & Visual Embedding Models.

Supports SigLIP (MPS/CPU accelerated) for true cross-modal text-to-image retrieval,
alongside dual multimodal representations (SigLIP visual vector + BGE-M3 caption vector).
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from PIL import Image

from retrieval.base import EmbeddingModel, MultimodalEmbeddingModel
from retrieval.embeddings.text_embeddings import (
    FastTextEmbeddingModel,
    _allow_hf_download,
    _resolve_device,
    get_text_embedding_model,
)

logger = logging.getLogger(__name__)


class FastVisualEmbeddingModel(MultimodalEmbeddingModel):
    """Deterministic visual layout & perceptual embedder for offline unit tests."""

    def __init__(self, dimension: int = 768):
        self._dim = dimension

    @property
    def visual_dimension(self) -> int:
        return self._dim

    def _embed_single_image(self, image_path: str) -> List[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        p = Path(image_path)
        if not p.is_file():
            h = hashlib.sha256(image_path.encode("utf-8")).digest()
            for i in range(min(self._dim, len(h) * 16)):
                byte_val = h[i % len(h)]
                vec[i % self._dim] += (float(byte_val) / 128.0) - 1.0
            norm = np.linalg.norm(vec)
            return (vec / norm if norm > 0 else vec).tolist()

        try:
            with Image.open(p) as img:
                img_rgb = img.convert("RGB")
                w, h = img_rgb.size

                vec[0] = float(w) / max(1.0, float(h))
                vec[1] = float(w) / 1000.0
                vec[2] = float(h) / 1000.0

                thumb = img_rgb.resize((8, 8), Image.Resampling.BILINEAR)
                arr = np.array(thumb, dtype=np.float32) / 255.0
                flat_thumb = arr.flatten()
                feat_len = min(len(flat_thumb), self._dim - 10)
                vec[10 : 10 + feat_len] = flat_thumb[:feat_len]

                hash_bytes = hashlib.sha256(p.name.encode("utf-8")).digest()
                for k in range(len(hash_bytes)):
                    idx = (200 + k * 7) % self._dim
                    vec[idx] += float(hash_bytes[k]) / 255.0
        except Exception as e:
            logger.warning(f"Error reading image {image_path}: {e}")
            h = hashlib.sha256(image_path.encode("utf-8")).digest()
            for i in range(self._dim):
                vec[i] = (float(h[i % len(h)]) / 128.0) - 1.0

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_images(self, image_paths: List[str]) -> List[List[float]]:
        return [self._embed_single_image(p) for p in image_paths]

    def embed_text_queries(self, texts: List[str]) -> List[List[float]]:
        """Deterministic text projection into visual dimension for offline fallback."""
        text_embedder = FastTextEmbeddingModel(dimension=self._dim)
        return text_embedder.embed_documents(texts)

    def embed_image_and_text(
        self, image_path: Optional[str], text: Optional[str]
    ) -> Dict[str, List[float]]:
        result = {}
        if image_path:
            result["visual"] = self._embed_single_image(image_path)
        if text:
            result["caption"] = self.embed_text_queries([text])[0]
        return result


class SigLIPEmbeddingModel(MultimodalEmbeddingModel):
    """SigLIP visual layout and cross-modal text-image embedder (Apple Silicon MPS/CPU friendly).

    Defaults to `google/siglip-base-patch16-224` (768-dim) or `google/siglip-so400m-patch14-384` (1152-dim).
    Supports both `embed_images` and `embed_text_queries` in the shared SigLIP space.
    """

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        dimension: int = 768,
    ):
        self.model_name = model_name
        self._dim = dimension
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._initialized = False
        self._fallback = FastVisualEmbeddingModel(dimension=dimension)

    def _ensure_model_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        if os.environ.get("DISABLE_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
            logger.warning(f"DISABLE_HF_DOWNLOAD set; using FastVisualEmbeddingModel instead of '{self.model_name}'.")
            return

        try:
            from transformers import AutoModel, AutoProcessor

            self._device = _resolve_device()
            try:
                self._processor = AutoProcessor.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
                logger.info(f"Loaded local SigLIP '{self.model_name}' on device='{self._device}'.")
            except Exception:
                if _allow_hf_download():
                    logger.info(f"Downloading SigLIP '{self.model_name}'...")
                    self._processor = AutoProcessor.from_pretrained(self.model_name)
                    self._model = AutoModel.from_pretrained(self.model_name)
                else:
                    self._model = None
                    self._processor = None
                    logger.warning(
                        f"'{self.model_name}' not cached locally and ALLOW_HF_DOWNLOAD!=1; "
                        f"falling back to FastVisualEmbeddingModel."
                    )

            if self._model is not None:
                self._model = self._model.to(self._device)
                self._model.eval()
                if hasattr(self._model, "config") and hasattr(self._model.config, "vision_config"):
                    self._dim = getattr(self._model.config.vision_config, "hidden_size", self._dim)
                    self._fallback = FastVisualEmbeddingModel(dimension=self._dim)
        except Exception as e:
            logger.warning(f"Could not load SigLIP model '{self.model_name}': {e}. Using fallback.")
            self._model = None
            self._processor = None

    @property
    def visual_dimension(self) -> int:
        self._ensure_model_loaded()
        return self._dim

    @property
    def is_active(self) -> bool:
        self._ensure_model_loaded()
        return self._model is not None

    def embed_images(self, image_paths: List[str]) -> List[List[float]]:
        if not image_paths:
            return []
        self._ensure_model_loaded()
        if self._model is not None and self._processor is not None:
            try:
                import torch

                images = []
                for path in image_paths:
                    if path and Path(path).is_file():
                        images.append(Image.open(path).convert("RGB"))
                    else:
                        images.append(Image.new("RGB", (224, 224), color="white"))

                inputs = self._processor(images=images, return_tensors="pt").to(self._device)
                with torch.no_grad():
                    image_features = self._model.get_image_features(**inputs)
                    # transformers >=5 may return BaseModelOutputWithPooling or tensor
                    if hasattr(image_features, "pooler_output"):
                        image_features = image_features.pooler_output
                    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                return image_features.cpu().numpy().tolist()
            except Exception as e:
                logger.warning(f"SigLIP image encoding failed: {e}. Using fallback.")

        return self._fallback.embed_images(image_paths)

    def embed_text_queries(self, texts: List[str]) -> List[List[float]]:
        """Encode text queries into the SigLIP visual-text shared space for cross-modal retrieval."""
        if not texts:
            return []
        self._ensure_model_loaded()
        if self._model is not None and self._processor is not None:
            try:
                import torch

                inputs = self._processor(
                    text=texts,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                ).to(self._device)
                with torch.no_grad():
                    text_features = self._model.get_text_features(**inputs)
                    if hasattr(text_features, "pooler_output"):
                        text_features = text_features.pooler_output
                    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
                return text_features.cpu().numpy().tolist()
            except Exception as e:
                logger.warning(f"SigLIP text encoding failed: {e}. Using fallback.")

        return self._fallback.embed_text_queries(texts)

    def embed_image_and_text(
        self, image_path: Optional[str], text: Optional[str]
    ) -> Dict[str, List[float]]:
        result = {}
        if image_path:
            result["visual"] = self.embed_images([image_path])[0]
        if text:
            result["caption"] = self.embed_text_queries([text])[0]
        return result


class DualMultimodalEmbedder:
    """Dual representation embedder for extracted figures, charts, and diagrams."""

    def __init__(
        self,
        visual_model: Optional[MultimodalEmbeddingModel] = None,
        text_model: Optional[EmbeddingModel] = None,
    ):
        self.visual_model = visual_model or FastVisualEmbeddingModel(dimension=1024)
        self.text_model = text_model or get_text_embedding_model()

    def embed_figure(
        self,
        image_path: Optional[str],
        caption: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, List[float]]:
        """Compute dual embeddings (visual layout + semantic caption/description)."""
        result: Dict[str, List[float]] = {}

        if image_path:
            visual_vecs = self.visual_model.embed_images([image_path])
            if visual_vecs:
                result["visual"] = visual_vecs[0]

        combined_text = " ".join(filter(None, [caption, description]))
        if combined_text:
            result["caption"] = self.text_model.embed_query(combined_text)
        elif image_path:
            result["caption"] = self.text_model.embed_query(Path(image_path).stem)

        return result


def get_visual_embedding_model(
    model_name: Optional[str] = None,
    dimension: int = 768,
    provider: Optional[str] = None,
) -> MultimodalEmbeddingModel:
    """Factory function for visual/SigLIP embedding model."""
    if provider in ("fast", "mock", "hash"):
        return FastVisualEmbeddingModel(dimension=dimension)
    return SigLIPEmbeddingModel(
        model_name=model_name or "google/siglip-base-patch16-224",
        dimension=dimension,
    )
