"""
Matrix Factorization Model for Learning Path Recommendation
Uses Alternating Least Squares (ALS) via collaborative filtering
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings("ignore")


class MatrixFactorizationModel:
    """
    Collaborative Filtering via Matrix Factorization (SGD-based).
    Decomposes the intern-course rating matrix into latent factors:
        R ≈ P × Q^T
    where P = intern latent factors, Q = course latent factors.
    """

    def __init__(self, n_factors: int = 15, lr: float = 0.01,
                 reg: float = 0.1, n_epochs: int = 50, verbose: bool = True):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.verbose = verbose

        # Will be set during fit
        self.P = None          # Intern latent matrix  [n_interns × n_factors]
        self.Q = None          # Course latent matrix  [n_courses × n_factors]
        self.global_mean = 0
        self.intern_bias = None
        self.course_bias = None
        self.intern_map = {}   # intern_id → index
        self.course_map = {}   # course_id → index
        self.train_losses = []

    def _build_mappings(self, interactions_df: pd.DataFrame):
        intern_ids = interactions_df["intern_id"].unique()
        course_ids = interactions_df["course_id"].unique()
        self.intern_map = {iid: i for i, iid in enumerate(intern_ids)}
        self.course_map = {cid: i for i, cid in enumerate(course_ids)}
        self.n_interns = len(intern_ids)
        self.n_courses = len(course_ids)

    def fit(self, interactions_df: pd.DataFrame):
        self._build_mappings(interactions_df)

        self.global_mean = interactions_df["rating"].mean()
        self.intern_bias = np.zeros(self.n_interns)
        self.course_bias = np.zeros(self.n_courses)

        np.random.seed(42)
        self.P = np.random.normal(0, 0.1, (self.n_interns, self.n_factors))
        self.Q = np.random.normal(0, 0.1, (self.n_courses, self.n_factors))

        records = interactions_df[["intern_id", "course_id", "rating"]].values

        for epoch in range(self.n_epochs):
            np.random.shuffle(records)
            epoch_loss = 0.0

            for intern_id, course_id, rating in records:
                if intern_id not in self.intern_map or course_id not in self.course_map:
                    continue
                u = self.intern_map[intern_id]
                i = self.course_map[course_id]

                pred = self._predict_single(u, i)
                err = float(rating) - pred
                epoch_loss += err ** 2

                # Update biases
                self.intern_bias[u] += self.lr * (err - self.reg * self.intern_bias[u])
                self.course_bias[i] += self.lr * (err - self.reg * self.course_bias[i])

                # Update latent factors
                P_u = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * P_u       - self.reg * self.Q[i])

            rmse = np.sqrt(epoch_loss / len(records))
            self.train_losses.append(rmse)

            if self.verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d}/{self.n_epochs} | Train RMSE: {rmse:.4f}")

        return self

    def _predict_single(self, u: int, i: int) -> float:
        pred = self.global_mean + self.intern_bias[u] + self.course_bias[i] + self.P[u] @ self.Q[i]
        return float(np.clip(pred, 1.0, 5.0))

    def predict(self, intern_id: str, course_id: str) -> float:
        if intern_id not in self.intern_map or course_id not in self.course_map:
            return self.global_mean
        u = self.intern_map[intern_id]
        i = self.course_map[course_id]
        return self._predict_single(u, i)

    def recommend(self, intern_id: str, courses_df: pd.DataFrame,
                  seen_courses: list = None, top_n: int = 5) -> pd.DataFrame:
        """Return top-N recommended courses for an intern."""
        seen_courses = seen_courses or []
        all_courses = courses_df["course_id"].tolist()
        unseen = [c for c in all_courses if c not in seen_courses]

        preds = [(cid, self.predict(intern_id, cid)) for cid in unseen]
        preds.sort(key=lambda x: x[1], reverse=True)
        top = preds[:top_n]

        recs = []
        for cid, score in top:
            row = courses_df[courses_df["course_id"] == cid].iloc[0]
            recs.append({
                "course_id": cid,
                "title": row["title"],
                "category": row["category"],
                "level": row["level"],
                "duration_hrs": row["duration_hrs"],
                "predicted_rating": round(score, 3),
            })
        return pd.DataFrame(recs)

    def evaluate(self, test_df: pd.DataFrame) -> dict:
        """Compute RMSE and MAE on a held-out test set."""
        y_true, y_pred = [], []
        for _, row in test_df.iterrows():
            pred = self.predict(row["intern_id"], row["course_id"])
            y_true.append(row["rating"])
            y_pred.append(pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae  = np.mean(np.abs(np.array(y_true) - np.array(y_pred)))
        return {"rmse": round(rmse, 4), "mae": round(mae, 4), "n_samples": len(y_true)}

    def save(self, path: str = "models/mf_model.pkl"):
        Path(path).parent.mkdir(exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"💾 Model saved → {path}")

    @classmethod
    def load(cls, path: str = "models/mf_model.pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)
