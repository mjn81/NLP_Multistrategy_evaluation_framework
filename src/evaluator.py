"""
evaluator module
This module provides the Evaluator class to calculate and save evaluation metrics.
"""

import json
import os
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np


class Evaluator:
    """
    Calculates and saves evaluation metrics.
    """

    def __init__(self, y_true, y_pred_scores):
        self.y_true = y_true
        self.y_pred_scores = y_pred_scores
        # Find the best threshold to convert scores to binary predictions
        self.best_threshold = self._find_best_threshold()
        self.y_pred_binary = (self.y_pred_scores > self.best_threshold).astype(int)

    def _find_best_threshold(self):
        """Finds the optimal classification threshold based on F1-score."""
        best_f1 = 0
        best_thresh = 0.5
        for threshold in np.linspace(0, 1, 100):
            preds = (self.y_pred_scores > threshold).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(
                self.y_true, preds, average="binary", zero_division=0
            )
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = threshold
        return best_thresh

    def evaluate(self):
        """Calculates precision, recall, F1-score, and accuracy."""
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_true, self.y_pred_binary, average="binary", zero_division=0
        )
        accuracy = accuracy_score(self.y_true, self.y_pred_binary)

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "accuracy": accuracy,
            "best_threshold": self.best_threshold,
        }

    def save_results(self, results_dir, filename):
        """Saves the evaluation results to a JSON file."""
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        results_path = os.path.join(results_dir, filename)
        with open(results_path, "w") as f:
            json.dump(self.evaluate(), f, indent=4)
        print(f"Results saved to {results_path}")
