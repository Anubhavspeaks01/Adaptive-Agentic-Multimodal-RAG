"""Multimodal & Visual Embedding Models.

Supports SigLIP layout and visual chart embeddings alongside dual multimodal representation
(visual layout embedding + BGE-M3 caption embedding).
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from PIL import Image

from retrieval.base import EmbeddingModel, MultimodalEmbeddingModel
from retrieval.embeddings.text_embeddings import FastTextEmbeddingModel, get_text_embedding_model

logger = logging.getLogger(__name__)


class FastVisualEmbeddingModel(MultimodalEmbeddingModel):
    """Deterministic visual layout & perceptual embedder for testing and low-overhead environments.
    
    Extracts image spatial/perceptual statistics (color distribution, luminance grid, aspect ratio,
    and perceptual hash) into a normalized dense vector (default 1024 dimensions).
    """

    def __init__(self, dimension: int = 1024):
        self._dim = dimension

    @property
    def visual_dimension(self) -> int:
        return self._dim

    def _embed_single_image(self, image_path: str) -> List[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        p = Path(image_path)
        if not p.is_file():
            # If path doesn't exist, produce deterministic vector from path string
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
                
                # Spatial aspect ratio features
                aspect_ratio = float(w) / max(1.0, float(h))
                vec[0] = aspect_ratio
                vec[1] = float(w) / 1000.0
                vec[2] = float(h) / 1000.0

                # 8x8 Thumbnail grid features (64 spatial patches x 3 RGB channels = 192 features)
                thumb = img_rgb.resize((8, 8), Image.Resampling.BILINEAR)
                arr = np.array(thumb, dtype=np.float32) / 255.0  # (8, 8, 3)
                flat_thumb = arr.flatten()
                feat_len = min(len(flat_thumb), self._dim - 10)
                vec[10 : 10 + feat_len] = flat_thumb[:feat_len]

                # Hash components for additional high-frequency features
                raw_bytes = p.name.encode("utf-8")
                hash_bytes = hashlib.sha256(raw_bytes).digest()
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

    def embed_image_and_text(
        self, image_path: Optional[str], text: Optional[str]
    ) -> Dict[str, List[float]]:
        result = {}
        if image_path:
            result["visual"] = self._embed_single_image(image_path)
        if text:
            text_embedder = FastTextEmbeddingModel(dimension=self._dim)
            result["caption"] = text_embedder.embed_query(text)
        return result


class SigLIPEmbeddingModel(MultimodalEmbeddingModel):
    """SigLIP visual layout and figure embedder.
    
    Supports Google's SigLIP models (e.g. google/siglip-base-patch16-224 or google/siglip-so400m-patch14-384)
    using HuggingFace Transformers / PyTorch, falling back to FastVisualEmbeddingModel if unavailable.
    """

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        dimension: int = 1024,
    ):
        self.model_name = model_name
        self._dim = dimension
        self._processor = None
        self._model = None
        self._initialized = False
        self._fallback = FastVisualEmbeddingModel(dimension=dimension)

    def _ensure_model_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        if os.environ.get("DISABLE_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
            return

        try:
            from transformers import AutoModel, AutoProcessor
            import torch

            try:
                self._processor = AutoProcessor.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
            except Exception:
                if os.environ.get("ALLOW_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
                    self._processor = AutoProcessor.from_pretrained(self.model_name)
                    self._model = AutoModel.from_pretrained(self.model_name)
                else:
                    self._model = None
                    self._processor = None

            if self._model is not None:
                self._model.eval()
                if hasattr(self._model, "config") and hasattr(self._model.config, "vision_config"):
                    self._dim = getattr(self._model.config.vision_config, "hidden_size", self._dim)
        except Exception as e:
            logger.warning(
                f"Could not load SigLIP model '{self.model_name}': {e}. "
                f"Using FastVisualEmbeddingModel fallback."
            )
            self._model = None
            self._processor = None

    @property
    def visual_dimension(self) -> int:
        return self._dim

    def embed_images(self, image_paths: List[str]) -> List[List[float]]:
        self._ensure_model_loaded()
        if self._model is not None and self._processor is not None:
            try:
                import torch
                images = []
                for path in image_paths:
                    if Path(path).is_file():
                        images.append(Image.open(path).convert("RGB"))
                    else:
                        images.append(Image.new("RGB", (224, 224), color="white"))
                
                inputs = self._processor(images=images, return_tensors="pt")
                with torch.no_grad():
                    image_features = self._model.get_image_features(**inputs)
                    # L2 normalize
                    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                return image_features.cpu().numpy().tolist()
            except Exception as e:
                logger.warning(f"SigLIP image encoding failed: {e}. Using fallback.")

        return self._fallback.embed_images(image_paths)

    def embed_image_and_text(
        self, image_path: Optional[str], text: Optional[str]
    ) -> Dict[str, List[float]]:
        result = {}
        if image_path:
            result["visual"] = self.embed_images([image_path])[0]
        if text:
            text_embedder = FastTextEmbeddingModel(dimension=self._dim)
            result["caption"] = text_embedder.embed_query(text)
        return result


class DualMultimodalEmbedder:
    """Dual representation embedder for extracted figures, charts, and diagrams.
    
    Indexes visual figures via:
    1. Visual layout embeddings (SigLIP / FastVisual)
    2. Semantic caption & description embeddings (BGE-M3 / FastText)
    """

    def __init__(
        self,
        visual_model: Optional[MultimodalEmbeddingModel] = None,
        text_model: Optional[EmbeddingModel] = None,
    ):
        self.visual_model = visual_model or FastVisualEmbeddingModel(dimension=1024)
        self.text_model = text_model or get_text_embedding_model()

    def embed_figure(
        self, image_path: Optional[str], caption: Optional[str] = None, description: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """Compute dual embeddings for a visual evidence item."""
        result: Dict[str, List[float]] = {}
        
        # 1. Visual vector
        if image_path:
            visual_vecs = self.visual_model.embed_images([image_path])
            if visual_vecs:
                result["visual"] = visual_vecs[0]

        # 2. Textual caption / description vector
        combined_text = " ".join(filter(None, [caption, description]))
        if combined_text:
            result["caption"] = self.text_model.embed_query(combined_text)
        elif image_path:
            # Fallback to image filename as minimal caption
            result["caption"] = self.text_model.embed_query(Path(image_path).stem)

        return result
