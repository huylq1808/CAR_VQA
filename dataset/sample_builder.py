"""
Sample builder for the MAGIC-VQA pipeline.

Encodes a raw VQA sample (question, image, choices) and retrieves
cognitive-aware commonsense knowledge for each of the three query
streams (image, question, caption). Returns a text-centric dict
ready for VLM prompt building.
"""

from typing import Any, Dict


class SampleBuilder:
    """Builds text-centric samples from raw VQA inputs."""

    def __init__(self, encoder_manager, retriever):
        self.encoder = encoder_manager
        self.retriever = retriever

    def build_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Build a processed sample from raw VQA data.

        Returns a dict with question/caption/choices text, retrieved
        commonsense text (flat and structured), the PIL images, and
        the ground-truth label.
        """
        image = sample.get("image")
        question = sample["question"]
        choices = sample.get("choices", [])

        q_emb_np = self.encoder.encode_text(question)
        i_emb_np = self.encoder.encode_image(image) if image else None

        caption_text = ""
        c_emb_np = None
        if image and hasattr(self.encoder, "blip2") and self.encoder.blip2:
            try:
                caption_text = self.encoder.generate_caption(image)
                c_emb_np = self.encoder.encode_text(caption_text)
            except Exception as e:
                print(f"Caption error: {e}")

        cs_q = self._process_retrieval(q_emb_np)
        cs_i = self._process_retrieval(i_emb_np) if i_emb_np is not None else self._empty()
        cs_c = self._process_retrieval(c_emb_np) if c_emb_np is not None else self._empty()

        result = {
            "question_text": question,
            "caption_text": caption_text,
            "choices_text": choices,
            "image": image,
            "label": int(sample.get("answer", 0)),
            "num_options": len(choices),
            "cs_q_text": cs_q["text"],
            "cs_i_text": cs_i["text"],
            "cs_c_text": cs_c["text"],
            "cs_q_structured": cs_q["structured"],
            "cs_i_structured": cs_i["structured"],
            "cs_c_structured": cs_c["structured"],
        }

        if sample.get("images"):
            result["images"] = sample["images"]
        if sample.get("id"):
            result["id"] = sample["id"]
        if sample.get("question_type"):
            result["question_type"] = sample["question_type"]
        if "raw_answer" in sample:
            result["raw_answer"] = sample["raw_answer"]
        if sample.get("answers"):
            result["answers"] = sample["answers"]
        if sample.get("ocr_tokens"):
            result["ocr_tokens"] = sample["ocr_tokens"]

        return result

    # ------------------------------------------------------------------

    def _process_retrieval(self, query_emb) -> Dict[str, Any]:
        df = self.retriever.retrieve(query_emb)
        return {
            "text": self.retriever.get_text_with_relevance(df),
            "structured": self.retriever.get_structured_text(df),
        }

    @staticmethod
    def _empty() -> Dict[str, Any]:
        return {"text": [], "structured": {}}
