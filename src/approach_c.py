"""
Approach C: Component-Based Evaluation.
"""

import sys
from sentence_transformers import CrossEncoder, SentenceTransformer, util
import numpy as np
import torch


class ApproachC:
    """
    Implements the Component-Based Evaluation (Approach C).
    Combines NLI scores and Topic Drift.
    """

    def __init__(self, nli_model_name, topic_drift_model_name, batch_size=32):
        print(
            f"Initializing Approach C with NLI model '{nli_model_name}' and Topic Drift model '{topic_drift_model_name}'"
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Approach C will run on {self.device}")
        try:
            self.nli_model = CrossEncoder(nli_model_name, device=self.device)
            self.topic_model = SentenceTransformer(
                topic_drift_model_name, device=self.device
            )
            print("Approach C models loaded successfully.")
        except Exception as e:
            print(f"\n[ERROR] Failed to load a model for Approach C: {e}")
            sys.exit(1)
        self.batch_size = batch_size

    def calculate_scores_batch(self, documents, summaries):
        """
        Calculates scores for a batch of documents and summaries.
        """
        # 1. NLI Scores
        sentence_pairs = list(zip(documents, summaries))
        nli_scores_raw = self.nli_model.predict(
            sentence_pairs, batch_size=self.batch_size, show_progress_bar=True
        )

        # Softmax and score calculation
        probs = np.exp(nli_scores_raw) / np.sum(
            np.exp(nli_scores_raw), axis=1, keepdims=True
        )
        p_contradict = probs[:, 0]
        p_entail = probs[:, 1]
        nli_scores = (p_entail - p_contradict + 1) / 2  # Normalize to [0, 1]

        # 2. Topic Drift Scores
        doc_embeddings = self.topic_model.encode(
            documents,
            batch_size=self.batch_size,
            convert_to_tensor=True,
            show_progress_bar=True,
        )
        sum_embeddings = self.topic_model.encode(
            summaries,
            batch_size=self.batch_size,
            convert_to_tensor=True,
            show_progress_bar=True,
        )

        cosine_similarities = util.cos_sim(doc_embeddings, sum_embeddings)
        topic_scores = torch.diag(cosine_similarities).cpu().numpy()

        # 3. Combine scores
        final_scores = (nli_scores + topic_scores) / 2
        return final_scores

    # Keep a single-instance method for the demo script
    def calculate_score(self, document, summary):
        """Calculates score for a single document-summary pair."""
        return self.calculate_scores_batch([document], [summary])[0]
