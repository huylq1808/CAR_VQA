"""CLIP and BLIP-2 encoder wrappers for text/image embedding and captioning."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Optional, Union


def _extract_embedding(outputs, candidate_attrs: List[str]) -> torch.Tensor:
    """Extract the embedding tensor from a model output.

    Depending on the transformers version, CLIP feature methods may return
    a plain tensor or a model-output object; handle both.
    """
    if isinstance(outputs, torch.Tensor):
        return outputs
    for attr in candidate_attrs:
        if hasattr(outputs, attr):
            value = getattr(outputs, attr)
            if attr == "last_hidden_state":
                return value[:, 0, :]
            return value
    return outputs[0]


class CLIPEncoder:
    """CLIP encoder for text and image embeddings."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        device: str = "cuda",
        use_fp16: bool = True,
    ):
        from transformers import CLIPProcessor, CLIPModel

        self.device = device
        self.use_fp16 = use_fp16 and device == "cuda"

        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.use_fp16 else torch.float32,
        )
        self.model.to(device)
        self.model.eval()
        self.embedding_dim = self.model.config.projection_dim

    @torch.no_grad()
    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        inputs = self.processor(
            text=texts, return_tensors="pt",
            padding=True, truncation=True, max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model.get_text_features(**inputs)
        emb = _extract_embedding(outputs, ["text_embeds", "pooler_output"])
        emb = F.normalize(emb, dim=1)
        return emb.cpu().detach().numpy()

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model.get_image_features(**inputs)
        emb = _extract_embedding(
            outputs, ["image_embeds", "pooler_output", "last_hidden_state"]
        )
        emb = F.normalize(emb, dim=1)
        return emb.cpu().detach().numpy()


class BLIP2Captioner:
    """BLIP-2 model for image captioning."""

    def __init__(
        self,
        model_id: str = "Salesforce/blip2-opt-2.7b",
        device: str = "cuda",
        use_fp16: bool = True,
    ):
        from transformers import AutoProcessor, Blip2ForConditionalGeneration

        self.device = device
        self.use_fp16 = use_fp16 and device == "cuda"

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.use_fp16 else torch.float32,
        )
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def generate_caption(self, image: Image.Image) -> str:
        dtype = torch.float16 if self.use_fp16 else torch.float32
        inputs = self.processor(images=image, return_tensors="pt").to(self.device, dtype)

        generated_ids = self.model.generate(**inputs)
        caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        return caption


class EncoderManager:
    """Unified interface for all encoders."""

    def __init__(
        self,
        clip_model_id: str = "openai/clip-vit-large-patch14",
        blip2_model_id: str = "Salesforce/blip2-opt-2.7b",
        device: str = "cuda",
        use_fp16: bool = True,
        load_blip2: bool = True,
    ):
        print(f"Loading CLIP encoder: {clip_model_id}")
        self.clip = CLIPEncoder(clip_model_id, device, use_fp16)

        self.blip2: Optional[BLIP2Captioner] = None
        if load_blip2:
            print(f"Loading BLIP2 captioner: {blip2_model_id}")
            self.blip2 = BLIP2Captioner(blip2_model_id, device, use_fp16)

        self.device = device
        self.embedding_dim = self.clip.embedding_dim

    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        return self.clip.encode_text(texts)

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return self.clip.encode_image(image)

    def generate_caption(self, image: Image.Image) -> str:
        if self.blip2 is None:
            return ""
        return self.blip2.generate_caption(image)
