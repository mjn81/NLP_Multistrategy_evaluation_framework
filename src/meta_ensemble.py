import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.optim as optim


class TemperatureScaler(nn.Module):
    """
    A simple PyTorch module to learn the optimal temperature for scaling logits.
    """

    def __init__(self):
        super(TemperatureScaler, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature

    def predict(self, logits):
        with torch.no_grad():
            calibrated_logits = self(logits)
            return torch.sigmoid(calibrated_logits).numpy().flatten()


class MetaEnsemble:
    """
    Combines scores from multiple approaches into a single faithfulness score.
    """

    def __init__(self, calibration_method="isotonic"):
        self.weights = None
        self.calibrators = {}
        self.calibration_method = calibration_method

    def fit(self, X_train, y_train):
        """
        Fits the calibrators for each scoring approach on the training data.
        """
        print(">>> Fitting calibrators on training data...")
        for col in X_train.columns:
            scores_np = X_train[col].values.reshape(-1, 1)
            labels_np = y_train.values

            if self.calibration_method == "isotonic":
                calibrator = IsotonicRegression(out_of_bounds="clip")
                calibrator.fit(scores_np.flatten(), labels_np)
                self.calibrators[col] = calibrator

            elif self.calibration_method == "temperature":
                calibrator = TemperatureScaler()
                logits = torch.from_numpy(scores_np.astype(np.float32))
                labels_tensor = torch.from_numpy(labels_np.astype(np.float32)).view(
                    -1, 1
                )

                criterion = nn.BCEWithLogitsLoss()
                optimizer = optim.LBFGS([calibrator.temperature], lr=0.01, max_iter=50)

                def eval():
                    optimizer.zero_grad()
                    loss = criterion(calibrator(logits), labels_tensor)
                    loss.backward()
                    return loss

                optimizer.step(eval)
                self.calibrators[col] = calibrator

            else:  # Default to min-max scaling
                calibrator = MinMaxScaler()
                calibrator.fit(scores_np)
                self.calibrators[col] = calibrator

    def find_best_weights(self, X_val, y_val, weight_grid):
        """
        Finds the optimal weights for combining scores using Grid Search on the validation data.
        """
        if not self.calibrators:
            raise RuntimeError(
                "You must call 'fit' on training data before finding weights."
            )

        # First, apply the fitted calibrators to the validation data
        calibrated_scores_val = self.predict_calibrated(X_val)

        best_f1 = -1
        best_weights = None

        print(">>> Searching for optimal weights on validation data...")
        for weights in weight_grid:
            fused_scores = np.dot(calibrated_scores_val.values, weights)
            thresholds = np.linspace(0.01, 0.99, 100)
            f1_scores = [
                f1_score(y_val, fused_scores > t, zero_division=0) for t in thresholds
            ]
            max_f1 = np.max(f1_scores)

            if max_f1 > best_f1:
                best_f1 = max_f1
                best_weights = weights

        self.weights = best_weights

    def predict_calibrated(self, X):
        """
        Applies the fitted calibrators to a new dataset X.
        """
        calibrated_scores = pd.DataFrame(index=X.index)
        for col in X.columns:
            scores_np = X[col].values.reshape(-1, 1)
            calibrator = self.calibrators[col]

            if self.calibration_method == "isotonic":
                calibrated_scores[col] = calibrator.predict(scores_np.flatten())
            elif self.calibration_method == "temperature":
                logits = torch.from_numpy(scores_np.astype(np.float32))
                calibrated_scores[col] = calibrator.predict(logits)
            else:  # Min-Max
                calibrated_scores[col] = calibrator.transform(scores_np).flatten()
        return calibrated_scores

    def predict(self, X_test):
        """
        Predicts the final fused score for new data.
        """
        if self.weights is None:
            raise RuntimeError(
                "The ensemble weights have not been set. Call 'find_best_weights' first."
            )

        calibrated_scores_test = self.predict_calibrated(X_test)
        fused_scores = np.dot(calibrated_scores_test.values, self.weights)
        return fused_scores
