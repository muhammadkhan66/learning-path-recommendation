"""
Data Generator for Learning Path Recommendation System
Generates synthetic intern learning patterns and course metadata
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)


COURSES = [
    {"course_id": "C001", "title": "Python Fundamentals",         "category": "Programming",  "level": "Beginner",      "duration_hrs": 10, "skills": ["python", "programming"]},
    {"course_id": "C002", "title": "Data Analysis with Pandas",   "category": "Data Science", "level": "Intermediate",  "duration_hrs": 12, "skills": ["pandas", "data analysis", "python"]},
    {"course_id": "C003", "title": "Machine Learning Basics",     "category": "ML/AI",        "level": "Intermediate",  "duration_hrs": 20, "skills": ["ml", "scikit-learn", "python"]},
    {"course_id": "C004", "title": "Deep Learning with PyTorch",  "category": "ML/AI",        "level": "Advanced",      "duration_hrs": 30, "skills": ["deep learning", "pytorch", "neural networks"]},
    {"course_id": "C005", "title": "SQL for Data Science",        "category": "Database",     "level": "Beginner",      "duration_hrs": 8,  "skills": ["sql", "database"]},
    {"course_id": "C006", "title": "Data Visualization",          "category": "Data Science", "level": "Intermediate",  "duration_hrs": 10, "skills": ["matplotlib", "seaborn", "visualization"]},
    {"course_id": "C007", "title": "Statistics for ML",           "category": "Mathematics",  "level": "Intermediate",  "duration_hrs": 15, "skills": ["statistics", "probability", "math"]},
    {"course_id": "C008", "title": "NLP Fundamentals",            "category": "ML/AI",        "level": "Advanced",      "duration_hrs": 25, "skills": ["nlp", "text processing", "transformers"]},
    {"course_id": "C009", "title": "Cloud & MLOps",               "category": "Engineering",  "level": "Advanced",      "duration_hrs": 20, "skills": ["aws", "docker", "mlops", "deployment"]},
    {"course_id": "C010", "title": "Git & Version Control",       "category": "Engineering",  "level": "Beginner",      "duration_hrs": 5,  "skills": ["git", "github", "collaboration"]},
    {"course_id": "C011", "title": "Feature Engineering",         "category": "Data Science", "level": "Advanced",      "duration_hrs": 18, "skills": ["feature engineering", "data preprocessing"]},
    {"course_id": "C012", "title": "Model Evaluation & Tuning",   "category": "ML/AI",        "level": "Advanced",      "duration_hrs": 15, "skills": ["cross-validation", "hyperparameter tuning"]},
    {"course_id": "C013", "title": "Time Series Analysis",        "category": "Data Science", "level": "Advanced",      "duration_hrs": 20, "skills": ["time series", "forecasting"]},
    {"course_id": "C014", "title": "Data Engineering Basics",     "category": "Engineering",  "level": "Intermediate",  "duration_hrs": 12, "skills": ["etl", "pipelines", "data engineering"]},
    {"course_id": "C015", "title": "Business & Communication",    "category": "Soft Skills",  "level": "Beginner",      "duration_hrs": 6,  "skills": ["communication", "presentation", "teamwork"]},
]

INTERN_PROFILES = [
    {"type": "data_scientist",   "preferred_categories": ["Data Science", "ML/AI", "Mathematics"]},
    {"type": "ml_engineer",      "preferred_categories": ["ML/AI", "Engineering", "Programming"]},
    {"type": "data_engineer",    "preferred_categories": ["Engineering", "Database", "Programming"]},
    {"type": "analyst",          "preferred_categories": ["Data Science", "Database", "Soft Skills"]},
    {"type": "generalist",       "preferred_categories": ["Programming", "Data Science", "Soft Skills", "ML/AI"]},
]


def generate_interns(n_interns: int = 100) -> pd.DataFrame:
    profiles = np.random.choice(INTERN_PROFILES, size=n_interns)
    interns = []
    for i, profile in enumerate(profiles):
        interns.append({
            "intern_id": f"I{i+1:03d}",
            "name": f"Intern_{i+1}",
            "role_type": profile["type"],
            "experience_level": np.random.choice(["Beginner", "Intermediate", "Advanced"], p=[0.5, 0.35, 0.15]),
            "join_month": np.random.randint(1, 13),
        })
    return pd.DataFrame(interns)


def generate_interactions(interns_df: pd.DataFrame, n_interactions_per_intern: tuple = (3, 12)) -> pd.DataFrame:
    course_ids = [c["course_id"] for c in COURSES]
    course_categories = {c["course_id"]: c["category"] for c in COURSES}
    course_levels = {c["course_id"]: c["level"] for c in COURSES}

    level_order = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
    records = []

    for _, intern in interns_df.iterrows():
        n = np.random.randint(*n_interactions_per_intern)
        intern_level = intern["experience_level"]
        role_type = intern["role_type"]
        profile = next(p for p in INTERN_PROFILES if p["type"] == role_type)

        for _ in range(n):
            course_id = np.random.choice(course_ids)
            category = course_categories[course_id]
            course_level = course_levels[course_id]

            # Base rating
            rating = np.random.uniform(2.5, 5.0)

            # Boost if preferred category
            if category in profile["preferred_categories"]:
                rating = min(5.0, rating + np.random.uniform(0.3, 1.0))

            # Penalize if level mismatch
            level_diff = abs(level_order[course_level] - level_order[intern_level])
            rating = max(1.0, rating - level_diff * 0.5)

            records.append({
                "intern_id": intern["intern_id"],
                "course_id": course_id,
                "rating": round(rating, 2),
                "completion_pct": min(100, int(rating / 5 * 100 + np.random.randint(-10, 15))),
                "time_spent_hrs": round(np.random.uniform(1, 15), 1),
            })

    df = pd.DataFrame(records).drop_duplicates(subset=["intern_id", "course_id"])
    return df


def save_data(output_dir: str = "data"):
    Path(output_dir).mkdir(exist_ok=True)

    interns_df = generate_interns(100)
    interactions_df = generate_interactions(interns_df)
    courses_df = pd.DataFrame(COURSES)

    interns_df.to_csv(f"{output_dir}/interns.csv", index=False)
    interactions_df.to_csv(f"{output_dir}/interactions.csv", index=False)
    courses_df.to_csv(f"{output_dir}/courses.csv", index=False)

    print(f"✅ Interns: {len(interns_df)}")
    print(f"✅ Interactions: {len(interactions_df)}")
    print(f"✅ Courses: {len(courses_df)}")
    print(f"✅ Sparsity: {1 - len(interactions_df) / (len(interns_df) * len(courses_df)):.2%}")
    return interns_df, interactions_df, courses_df


if __name__ == "__main__":
    save_data()
