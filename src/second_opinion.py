"""
TrustVision - CLIP as a second opinion (src/second_opinion.py)

The CNN (S2) sorts alone when it is confident. When it hesitates, CLIP and its linear
probe (S0), more accurate but about 18 times slower, give their own answer.
The operator sees both and decides.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import torch
from PIL import Image
from torchvision import transforms

from src.data import NEU_CLASSES

TO_CLIP_INPUT = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(),
])


class ClipSecondOpinion:
    """Loads CLIP on first use, or shares a model already in memory through `clip_provider`."""

    def __init__(self, root: Union[str, Path], clip_provider: Optional[Callable[[], Any]] = None):
        self.root = Path(root)
        self._clip_provider = clip_provider
        self._clip = None
        self._probe = None

    def _load(self) -> None:
        from src.clip_attn import LinearProbe, load_clip

        saved = torch.load(self.root / "checkpoints/clip_linear_probe.pt", map_location="cpu", weights_only=True)
        probe = LinearProbe(saved["in_features"], saved["num_classes"])
        probe.load_state_dict(saved["linear_probe_state_dict"])
        clip = self._clip_provider() if self._clip_provider else load_clip()[0]
        self._probe = probe.to(next(clip.parameters()).device).eval()
        self._temperature = float(saved["optimal_temperature"])
        self._clip = clip

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        from src.clip_attn import _normalize_clip_images, extract_tensor_features

        if self._clip is None:
            self._load()
        x = TO_CLIP_INPUT(image.convert("RGB")).unsqueeze(0).to(next(self._clip.parameters()).device)
        with torch.no_grad():
            features = extract_tensor_features(self._clip.get_image_features(_normalize_clip_images(x)))
            features = features / features.norm(dim=-1, keepdim=True)
            confidence, index = torch.softmax(self._probe(features) / self._temperature, dim=1).max(dim=1)
        return {"predicted_class": NEU_CLASSES[int(index)], "confidence": float(confidence)}
