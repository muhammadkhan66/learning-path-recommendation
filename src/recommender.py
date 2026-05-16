"""
Recommendation Engine — Full Pipeline
Ties together data loading, model training, evaluation, and path generation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from pathlib import Path

from src.data_generator import save_data
from src.model import MatrixFactorizationModel


class LearningPathRecommender:
    """End-to-end recommender: data → model → personalized learning paths."""

    def __init__(self, n_factors: int = 15, n_epochs: int = 50):
        self.model = MatrixFactorizationModel(n_factors=n_factors, n_epochs=n_epochs)
        self.interns_df = None
        self.interactions_df = None
        self.courses_df = None
        self.metrics = {}

    # ------------------------------------------------------------------ #
    #  Data
    # ------------------------------------------------------------------ #
    def load_data(self, data_dir: str = "data"):
        p = Path(data_dir)
        if not (p / "interns.csv").exists():
            print("📦 Generating synthetic data …")
            save_data(data_dir)

        self.interns_df       = pd.read_csv(p / "interns.csv")
        self.interactions_df  = pd.read_csv(p / "interactions.csv")
        self.courses_df       = pd.read_csv(p / "courses.csv")

        print(f"✅ Loaded {len(self.interns_df)} interns, "
              f"{len(self.interactions_df)} interactions, "
              f"{len(self.courses_df)} courses")
        return self

    # ------------------------------------------------------------------ #
    #  Train
    # ------------------------------------------------------------------ #
    def train(self, test_size: float = 0.2):
        train_df, test_df = train_test_split(
            self.interactions_df, test_size=test_size, random_state=42
        )
        print(f"\n🔧 Training on {len(train_df)} samples …")
        self.model.fit(train_df)

        self.metrics = self.model.evaluate(test_df)
        print(f"\n📊 Evaluation — RMSE: {self.metrics['rmse']} | MAE: {self.metrics['mae']}")
        return self

    # ------------------------------------------------------------------ #
    #  Recommend
    # ------------------------------------------------------------------ #
    def get_learning_path(self, intern_id: str, top_n: int = 5) -> dict:
        intern_row = self.interns_df[self.interns_df["intern_id"] == intern_id]
        if intern_row.empty:
            return {"error": f"Intern {intern_id} not found."}

        seen = self.interactions_df[
            self.interactions_df["intern_id"] == intern_id
        ]["course_id"].tolist()

        recs = self.model.recommend(intern_id, self.courses_df, seen, top_n)

        intern_info = intern_row.iloc[0].to_dict()
        completed = self.interactions_df[
            (self.interactions_df["intern_id"] == intern_id) &
            (self.interactions_df["completion_pct"] >= 80)
        ]["course_id"].tolist()

        return {
            "intern": intern_info,
            "completed_courses": len(completed),
            "courses_seen": len(seen),
            "recommendations": recs,
        }

    def batch_recommend(self, top_n: int = 5) -> pd.DataFrame:
        """Generate recommendations for ALL interns."""
        rows = []
        for intern_id in self.interns_df["intern_id"]:
            result = self.get_learning_path(intern_id, top_n)
            if "error" in result:
                continue
            for rank, (_, rec) in enumerate(result["recommendations"].iterrows(), 1):
                rows.append({
                    "intern_id": intern_id,
                    "role_type": result["intern"]["role_type"],
                    "rank": rank,
                    **rec.to_dict(),
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    #  Plots
    # ------------------------------------------------------------------ #
    def plot_training_loss(self, save_path: str = "outputs/training_loss.png"):
        Path("outputs").mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.model.train_losses, color="#4F46E5", linewidth=2)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("RMSE", fontsize=12)
        ax.set_title("Training Loss (RMSE per Epoch)", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"📈 Saved → {save_path}")

    def plot_category_distribution(self, recs_df: pd.DataFrame,
                                   save_path: str = "outputs/category_dist.png"):
        Path("outputs").mkdir(exist_ok=True)
        dist = recs_df.groupby(["role_type", "category"]).size().unstack(fill_value=0)
        colors = ["#4F46E5", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

        fig, ax = plt.subplots(figsize=(10, 5))
        dist.plot(kind="bar", ax=ax, color=colors[:len(dist.columns)], width=0.7)
        ax.set_title("Recommended Course Categories by Role Type", fontsize=14, fontweight="bold")
        ax.set_xlabel("Role Type", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.legend(title="Category", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"📊 Saved → {save_path}")

    def plot_rating_distribution(self, save_path: str = "outputs/rating_dist.png"):
        Path("outputs").mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(self.interactions_df["rating"], bins=20, color="#4F46E5",
                edgecolor="white", alpha=0.85)
        ax.axvline(self.interactions_df["rating"].mean(), color="#EF4444",
                   linestyle="--", linewidth=2, label=f"Mean: {self.interactions_df['rating'].mean():.2f}")
        ax.set_xlabel("Rating", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title("Distribution of Intern Course Ratings", fontsize=14, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"📊 Saved → {save_path}")


if __name__ == "__main__":
    engine = LearningPathRecommender(n_factors=15, n_epochs=50)
    engine.load_data()
    engine.train()

    # Single intern recommendation
    sample_id = engine.interns_df["intern_id"].iloc[0]
    result = engine.get_learning_path(sample_id, top_n=5)
    print(f"\n🎓 Learning Path for {sample_id} ({result['intern']['role_type']}):")
    print(result["recommendations"].to_string(index=False))

    # Batch + plots
    all_recs = engine.batch_recommend(top_n=5)
    all_recs.to_csv("outputs/all_recommendations.csv", index=False)

    engine.plot_training_loss()
    engine.plot_rating_distribution()
    engine.plot_category_distribution(all_recs)

    engine.model.save()
    print("\n✅ Pipeline complete!")
