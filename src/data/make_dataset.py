import pandas as pd
import numpy as np

def generate_mortgage_data(n_samples=1000, seed=42):
    np.random.seed(seed)

    df = pd.DataFrame({
        "applicant_income":     np.random.randint(30000, 150000, n_samples),
        "co_applicant_income":  np.random.randint(0, 80000, n_samples),
        "loan_amount":          np.random.randint(50000, 500000, n_samples),
        "loan_term_months":     np.random.choice([120, 180, 240, 360], n_samples),
        "credit_score":         np.random.randint(550, 850, n_samples),
        "employment_years":     np.random.randint(0, 30, n_samples),
        "num_dependents":       np.random.randint(0, 5, n_samples),
        "education":            np.random.choice(["Graduate", "Not Graduate"], n_samples),
        "self_employed":        np.random.choice(["Yes", "No"], n_samples),
        "property_area":        np.random.choice(["Urban", "Suburban", "Rural"], n_samples),
    })

    # Create a realistic approval logic
    score = (
        (df["credit_score"] > 700).astype(int) * 3 +
        (df["applicant_income"] > 60000).astype(int) * 2 +
        (df["employment_years"] > 2).astype(int) * 2 +
        (df["loan_amount"] < df["applicant_income"] * 4).astype(int) * 2 +
        (df["self_employed"] == "No").astype(int) * 1 +
        (df["education"] == "Graduate").astype(int) * 1
    )

    # Approved if score >= 6, with some noise
    noise = np.random.randint(0, 3, n_samples)
    df["approved"] = ((score + noise) >= 7).astype(int)

    return df

if __name__ == "__main__":
    df = generate_mortgage_data()
    df.to_csv("data/raw/mortgage_data.csv", index=False)
    print(f"Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Approval rate: {df['approved'].mean():.1%}")