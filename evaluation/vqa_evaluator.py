"""
Open-ended VQA evaluation.

Implements the official VQA accuracy metric, ported from:
  - Official VQA eval: https://github.com/GT-Vision-Lab/VQA
  - lmms-eval EvalAIAnswerProcessor: https://github.com/EvolvingLMMs-Lab/lmms-eval

The core metric: for each question with N annotator answers,
    acc(pred) = mean over i of min(1, count(other_annotators == pred) / 3)

This module is dataset-agnostic and works for any open-ended VQA dataset
with multi-annotator ground truths (TextVQA, VQAv2, OK-VQA, ...).
"""

import json
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List

ARTICLES = ["a", "an", "the"]
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(?<=\d)(\,)+(?=\d)")
PUNCTUATIONS = [
    ";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\",
    "_", "-", ">", "<", "@", "`", ",", "?", "!",
]

NUMBER_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10",
}

CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't",
    "couldve": "could've", "couldnt": "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've",
    "hasnt": "hasn't", "havent": "haven't", "hed": "he'd",
    "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's",
    "howd": "how'd", "howll": "how'll", "hows": "how's",
    "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm", "Ive": "I've",
    "isnt": "isn't", "itd": "it'd", "itd've": "it'd've",
    "it'dve": "it'd've", "itll": "it'll", "let's": "let's",
    "maam": "ma'am", "mightnt": "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've",
    "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
    "neednt": "needn't", "notve": "not've", "oclock": "o'clock",
    "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at",
    "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
    "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've", "somebodyll": "somebody'll",
    "somebodys": "somebody's", "someoned": "someone'd",
    "someoned've": "someone'd've", "someone'dve": "someone'd've",
    "someonell": "someone'll", "someones": "someone's",
    "somethingd": "something'd", "somethingd've": "something'd've",
    "something'dve": "something'd've", "somethingll": "something'll",
    "thats": "that's", "thered": "there'd", "thered've": "there'd've",
    "there'dve": "there'd've", "therere": "there're",
    "theres": "there's", "theyd": "they'd", "theyd've": "they'd've",
    "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're",
    "theyve": "they've", "twas": "'twas", "wasnt": "wasn't",
    "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've",
    "werent": "weren't", "whatll": "what'll", "whatre": "what're",
    "whats": "what's", "whatve": "what've", "whens": "when's",
    "whered": "where'd", "wheres": "where's", "whereve": "where've",
    "whod": "who'd", "whod've": "who'd've", "who'dve": "who'd've",
    "wholl": "who'll", "whos": "who's", "whove": "who've",
    "whyll": "why'll", "whyre": "why're", "whys": "why's",
    "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've",
    "yall": "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll",
    "yall'd've": "y'all'd've", "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've",
    "you'dve": "you'd've", "youll": "you'll", "youre": "you're",
    "youve": "you've",
}


class EvalAIAnswerProcessor:
    """Normalizes an answer string following the VQA evaluation protocol."""

    def word_tokenize(self, word: str) -> str:
        word = word.lower()
        word = word.replace(",", "").replace("?", "").replace("'s", " 's")
        return word.strip()

    def process_punctuation(self, in_text: str) -> str:
        out_text = in_text
        for p in PUNCTUATIONS:
            if (p + " " in in_text or " " + p in in_text) or (
                re.search(COMMA_STRIP, in_text) is not None
            ):
                out_text = out_text.replace(p, "")
            else:
                out_text = out_text.replace(p, " ")
        out_text = PERIOD_STRIP.sub("", out_text, re.UNICODE)
        return out_text

    def process_digit_article(self, in_text: str) -> str:
        out_text = []
        temp_text = in_text.lower().split()
        for word in temp_text:
            word = NUMBER_MAP.get(word, word)
            if word not in ARTICLES:
                out_text.append(word)
        for word_id, word in enumerate(out_text):
            if word in CONTRACTIONS:
                out_text[word_id] = CONTRACTIONS[word]
        return " ".join(out_text)

    def __call__(self, item: str) -> str:
        item = self.word_tokenize(item)
        item = item.replace("\n", " ").replace("\t", " ").strip()
        item = self.process_punctuation(item)
        item = self.process_digit_article(item)
        return item


def parse_open_answer(response: str) -> str:
    """Extract the answer from a VLM response string.

    Tries to match an 'Answer: ...' pattern; falls back to the full response.
    """
    m = re.search(r"[Aa]nswer\s*[:\-]\s*(.+)", response)
    if m:
        return m.group(1).strip()
    return response.strip()


def compute_vqa_accuracy(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute VQA accuracy using the official evaluation protocol.

    Args:
        predictions: list of {"question_id": id, "answer": str}
        ground_truths: list of {"question_id": id, "answers": list[str]}

    Returns:
        Dict with overall accuracy (0-100), per-question scores, and count.
    """
    processor = EvalAIAnswerProcessor()

    gt_map: Dict[Any, List[str]] = {}
    for gt in ground_truths:
        qid = gt["question_id"]
        gt_map[qid] = [processor(a) for a in gt["answers"]]

    per_question: Dict[Any, float] = {}
    accuracies: List[float] = []

    for pred in predictions:
        qid = pred["question_id"]
        pred_answer = processor(pred["answer"])

        if qid not in gt_map:
            per_question[qid] = 0.0
            accuracies.append(0.0)
            continue

        gt_answers = gt_map[qid]
        gt_acc = []

        for i in range(len(gt_answers)):
            other_answers = [gt_answers[j] for j in range(len(gt_answers)) if j != i]
            matching = sum(1 for a in other_answers if a == pred_answer)
            acc = min(1.0, matching / 3.0)
            gt_acc.append(acc)

        avg_acc = statistics.mean(gt_acc) if gt_acc else 0.0
        per_question[qid] = round(avg_acc * 100, 2)
        accuracies.append(avg_acc)

    overall = (statistics.mean(accuracies) * 100) if accuracies else 0.0

    return {
        "overall": round(overall, 2),
        "per_question": per_question,
        "num_questions": len(predictions),
    }


class OpenEndedEvaluator:
    """Evaluates open-ended VQA predictions using the official VQA accuracy metric.

    Works for any dataset whose ground truth is a list of annotator answers
    per question (TextVQA, VQAv2, OK-VQA, ...).

    Usage:
        evaluator = OpenEndedEvaluator()
        results = evaluator.evaluate(inference_results)
        evaluator.save_results(results, "outputs/results.json")
    """

    def evaluate(
        self,
        inference_results: List[Dict[str, Any]],
        parse_answers: bool = True,
    ) -> Dict[str, Any]:
        """Run evaluation on inference results.

        Args:
            inference_results: list of dicts, each with:
                - "id" or "question_id": question identifier
                - "raw_response" or "predicted": the VLM's output string
                - "answers": list of GT annotator answer strings
            parse_answers: if True, apply parse_open_answer to extract the
                predicted answer from the raw VLM response text.

        Returns:
            Dict with overall accuracy, per-question scores, and counts.
        """
        predictions = []
        ground_truths = []

        for r in inference_results:
            qid = r.get("id") or r.get("question_id")
            if qid is None:
                continue
            qid = str(qid)

            if parse_answers:
                raw = r.get("raw_response") or r.get("predicted", "")
                pred_answer = parse_open_answer(raw)
            else:
                pred_answer = r.get("predicted")
                if pred_answer is None or pred_answer == "":
                    pred_answer = r.get("raw_response") or ""
                pred_answer = str(pred_answer)

            gt_answers = r.get("answers", [])
            if not gt_answers:
                continue

            predictions.append({"question_id": qid, "answer": pred_answer})
            ground_truths.append({"question_id": qid, "answers": gt_answers})

        scores = compute_vqa_accuracy(predictions, ground_truths)

        return {
            "overall_accuracy": scores["overall"],
            "per_question": scores["per_question"],
            "num_evaluated": scores["num_questions"],
            "num_skipped": len(inference_results) - scores["num_questions"],
        }

    @staticmethod
    def save_results(
        results: Dict[str, Any],
        output_path: str,
        dataset: str = "VQA",
        model_info: Dict[str, str] = None,
    ) -> None:
        """Save evaluation results to a JSON file."""
        output = {
            "dataset": dataset,
            "metric": "VQA Accuracy",
            "overall_accuracy": results["overall_accuracy"],
            "num_evaluated": results["num_evaluated"],
        }
        if "num_skipped" in results:
            output["num_skipped"] = results["num_skipped"]
        if model_info:
            output["model_info"] = model_info
        output["per_question"] = results["per_question"]

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
