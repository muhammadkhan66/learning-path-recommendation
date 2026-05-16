"""
Unit Tests — Learning Path Recommendation System
Run: python -m pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_interns, generate_interactions, COURSES
from src.model import MatrixFactorizationModel


# ------------------------------------------------------------------ #
#  Fixtures
# ------------------------------------------------------------------ #
@pytest.fixture(scope="module")
def sample_data():
    interns_df = generate_interns(30)
    interactions_df = generate_interactions(interns_df, n_interactions_per_intern=(2, 6))
    courses_df = pd.DataFrame(COURSES)
    return interns_df, interactions_df, courses_df


@pytest.fixture(scope="module")
def trained_model(sample_data):
    _, interactions_df, _ = sample_data
    model = MatrixFactorizationModel(n_factors=5, lr=0.01, reg=0.1, n_epochs=10, verbose=False)
    model.fit(interactions_df)
    return model


# ------------------------------------------------------------------ #
#  Data Tests
# ------------------------------------------------------------------ #
class TestDataGeneration:
    def test_intern_count(self):
        df = generate_interns(50)
        assert len(df) == 50

    def test_intern_columns(self):
        df = generate_interns(10)
        assert {"intern_id", "role_type", "experience_level"}.issubset(df.columns)

    def test_interactions_not_empty(self, sample_data):
        _, interactions_df, _ = sample_data
        assert len(interactions_df) > 0

    def test_ratings_in_range(self, sample_data):
        _, interactions_df, _ = sample_data
        assert interactions_df["rating"].between(1.0, 5.0).all()

    def test_no_duplicate_interactions(self, sample_data):
        _, interactions_df, _ = sample_data
        dups = interactions_df.duplicated(subset=["intern_id", "course_id"])
        assert not dups.any()

    def test_completion_pct_range(self, sample_data):
        _, interactions_df, _ = sample_data
        assert interactions_df["completion_pct"].between(0, 100).all()


# ------------------------------------------------------------------ #
#  Model Tests
# ------------------------------------------------------------------ #
class TestMatrixFactorization:
    def test_model_fits(self, trained_model):
        assert trained_model.P is not None
        assert trained_model.Q is not None

    def test_latent_factor_shapes(self, trained_model):
        assert trained_model.P.shape[1] == 5
        assert trained_model.Q.shape[1] == 5

    def test_prediction_in_range(self, trained_model, sample_data):
        _, interactions_df, _ = sample_data
        row = interactions_df.iloc[0]
        pred = trained_model.predict(row["intern_id"], row["course_id"])
        assert 1.0 <= pred <= 5.0

    def test_unknown_intern_returns_mean(self, trained_model):
        pred = trained_model.predict("UNKNOWN_INTERN", "C001")
        assert pred == trained_model.global_mean

    def test_training_loss_decreases(self, trained_model):
        losses = trained_model.train_losses
        assert losses[0] >= losses[-1], "Loss should decrease over training"

    def test_evaluate_returns_metrics(self, trained_model, sample_data):
        _, interactions_df, _ = sample_data
        metrics = trained_model.evaluate(interactions_df.iloc[:20])
        assert "rmse" in metrics
        assert "mae" in metrics
        assert metrics["rmse"] >= 0
        assert metrics["mae"] >= 0

    def test_recommend_returns_dataframe(self, trained_model, sample_data):
        interns_df, interactions_df, courses_df = sample_data
        intern_id = interns_df["intern_id"].iloc[0]
        seen = interactions_df[interactions_df["intern_id"] == intern_id]["course_id"].tolist()
        recs = trained_model.recommend(intern_id, courses_df, seen, top_n=3)
        assert isinstance(recs, pd.DataFrame)
        assert len(recs) <= 3

    def test_recommend_excludes_seen(self, trained_model, sample_data):
        interns_df, interactions_df, courses_df = sample_data
        intern_id = interns_df["intern_id"].iloc[0]
        seen = interactions_df[interactions_df["intern_id"] == intern_id]["course_id"].tolist()
        recs = trained_model.recommend(intern_id, courses_df, seen, top_n=10)
        assert not any(c in seen for c in recs["course_id"].tolist())

    def test_recommendations_sorted_by_rating(self, trained_model, sample_data):
        interns_df, interactions_df, courses_df = sample_data
        intern_id = interns_df["intern_id"].iloc[0]
        seen = interactions_df[interactions_df["intern_id"] == intern_id]["course_id"].tolist()
        recs = trained_model.recommend(intern_id, courses_df, seen, top_n=5)
        ratings = recs["predicted_rating"].tolist()
        assert ratings == sorted(ratings, reverse=True)
