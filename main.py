"""
Learning Path Recommendation System — Entry Point
Run: python main.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.recommender import LearningPathRecommender


def main():
    print("=" * 60)
    print("  🎓 Learning Path Recommendation System")
    print("  Collaborative Filtering — Matrix Factorization")
    print("=" * 60)

    # 1. Build engine
    engine = LearningPathRecommender(n_factors=15, n_epochs=50)

    # 2. Load / generate data
    engine.load_data(data_dir="data")

    # 3. Train model
    engine.train(test_size=0.2)

    # 4. Demo: recommend for first 3 interns
    print("\n" + "=" * 60)
    print("  📋 Sample Recommendations")
    print("=" * 60)
    for intern_id in engine.interns_df["intern_id"].iloc[:3]:
        result = engine.get_learning_path(intern_id, top_n=5)
        info = result["intern"]
        print(f"\n👤 {intern_id}  |  Role: {info['role_type']}  |  Level: {info['experience_level']}")
        print(f"   Courses seen: {result['courses_seen']}  |  Completed: {result['completed_courses']}")
        print("   ── Recommended Path ──────────────────────────────")
        for _, rec in result["recommendations"].iterrows():
            print(f"   {rec['rank'] if 'rank' in rec else '·'}. [{rec['predicted_rating']:.2f}★]  "
                  f"{rec['title']}  ({rec['level']} · {rec['duration_hrs']}h)")

    # 5. Batch output + plots
    print("\n📦 Generating batch recommendations & plots …")
    Path("outputs").mkdir(exist_ok=True)
    all_recs = engine.batch_recommend(top_n=5)
    all_recs.to_csv("outputs/all_recommendations.csv", index=False)

    engine.plot_training_loss()
    engine.plot_rating_distribution()
    engine.plot_category_distribution(all_recs)

    # 6. Save model
    engine.model.save("models/mf_model.pkl")

    print("\n" + "=" * 60)
    print("  ✅ Done! Outputs saved to outputs/ and models/")
    print(f"  📊 Final RMSE: {engine.metrics.get('rmse')}  |  MAE: {engine.metrics.get('mae')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
