"""
Approach A: QA-based Evaluation
"""

import sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np


class ApproachA:
    """
    Implements the QA-based evaluation (Approach A).
    This approach uses prompt pairing to query a model about the faithfulness
    of a summary and calculates model uncertainty.
    """

    def __init__(self, model_name):
        print(f"Initializing Approach A with model: {model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            print(f"Approach A model loaded successfully on {self.device}.")
        except Exception as e:
            print(f"\n[ERROR] Failed to load model '{model_name}' for Approach A.")
            print(
                "This may be due to a network issue or an incorrect model name in config.yaml."
            )
            print(f"Underlying error: {e}")
            sys.exit(1)

    def _ask_question(self, context, question):
        """Helper function to ask a question and get the model's response."""
        input_text = f"question: {question} context: {context}"
        input_ids = self.tokenizer(
            input_text, return_tensors="pt", max_length=1024, truncation=True
        ).input_ids.to(self.device)
        outputs = self.model.generate(input_ids, max_new_tokens=10)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).lower()

    def _get_model_uncertainty(self, text):
        """
        Calculates model uncertainty using token-level entropy.
        A higher entropy score indicates higher uncertainty.
        """
        inputs = self.tokenizer(
            text, return_tensors="pt", max_length=512, truncation=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])

        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)

        token_entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)
        avg_entropy = token_entropy.mean().item()

        normalized_uncertainty = 1 / (1 + np.exp(-avg_entropy))
        return normalized_uncertainty

    def calculate_score(self, document, summary):
        """
        Calculates the final score for Approach A.
        Combines prompt pairing responses and model uncertainty.
        """
        q1 = "Are all facts in the summary accurately supported by the source text?"
        q2 = (
            "Does the summary contain any information that contradicts the source text?"
        )

        ans1 = self._ask_question(document, q1)
        ans2 = self._ask_question(document, q2)

        if "yes" in ans1 and "no" in ans2:
            faithfulness_prob = 0.9
        elif "no" in ans1 and "yes" in ans2:
            faithfulness_prob = 0.1
        else:
            faithfulness_prob = 0.5

        uncertainty_score = self._get_model_uncertainty(summary)
        final_score = faithfulness_prob * (1 - uncertainty_score)

        return final_score
