# src/descriptives.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import joblib

PROC_DIR = os.path.join("data", "processed")
OUT_TABLES = os.path.join("output", "tables")
OUT_FIG = os.path.join("output", "figures")
os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

def load_merged():
    fp = os.path.join(PROC_DIR, "merged_registry_health.csv")
    if not os.path.exists(fp):
        raise FileNotFoundError(fp + " not found. Run preprocessing.py first.")
    df = pd.read_csv(fp, parse_dates=["date"], dayfirst=False)
    return df

def demographics(df):
    s = df[df['ayushman_id'].notna()].copy()
    by_district = s.groupby("district_name").agg(
        n_patients=("ayushman_id", "nunique"),
        n_transactions=("ayushman_id", "count"),
        mean_age=("age", "mean")
    ).sort_values("n_patients", ascending=False).reset_index()
    by_gender = s.groupby("gender").agg(n_patients=("ayushman_id", "nunique")).reset_index()
    by_social = s.groupby("social_category").agg(n_patients=("ayushman_id", "nunique")).reset_index()
    by_district.to_csv(os.path.join(OUT_TABLES, "demographics_by_district.csv"), index=False)
    by_gender.to_csv(os.path.join(OUT_TABLES, "demographics_by_gender.csv"), index=False)
    by_social.to_csv(os.path.join(OUT_TABLES, "demographics_by_social_category.csv"), index=False)
    plt.figure(figsize=(8,5))
    sns.histplot(s['age'].dropna(), bins=20, kde=False)
    plt.title("Age distribution of patients with Ayushman ID")
    plt.xlabel("Age")
    plt.savefig(os.path.join(OUT_FIG, "age_distribution.png"), dpi=150)
    plt.close()
    return by_district, by_gender, by_social

def treatments(df):
    top_procedures = df['procedure'].value_counts().head(20).rename_axis('procedure').reset_index(name='count')
    top_depts = df['dept'].value_counts().head(20).rename_axis('dept').reset_index(name='count')
    top_procedures.to_csv(os.path.join(OUT_TABLES, "top_procedures.csv"), index=False)
    top_depts.to_csv(os.path.join(OUT_TABLES, "top_departments.csv"), index=False)
    plt.figure(figsize=(10,6))
    sns.barplot(y='procedure', x='count', data=top_procedures.head(10))
    plt.title("Top 10 Procedures")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "top_procedures.png"), dpi=150)
    plt.close()
    return top_procedures, top_depts

def aggregate_spending(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year_month'] = df['date'].dt.to_period('M').astype(str)
    agg_month = df.groupby('year_month').agg(
        total_spend=('claim_amount','sum'),
        n_claims=('claim_amount','count'),
        n_unique_patients=('ayushman_id','nunique')
    ).reset_index()
    agg_month['spend_per_patient'] = agg_month['total_spend'] / agg_month['n_unique_patients'].replace(0, np.nan)
    agg_month.to_csv(os.path.join(OUT_TABLES, "monthly_spend.csv"), index=False)
    plt.figure(figsize=(10,5))
    sns.lineplot(x='year_month', y='total_spend', data=agg_month)
    plt.xticks(rotation=45)
    plt.title("Total monthly spending (BSKY) over time")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "monthly_total_spend.png"), dpi=150)
    plt.close()
    plt.figure(figsize=(10,5))
    sns.lineplot(x='year_month', y='spend_per_patient', data=agg_month)
    plt.xticks(rotation=45)
    plt.title("Spending per patient (monthly)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "monthly_spend_per_patient.png"), dpi=150)
    plt.close()
    return agg_month

def claim_acceptance_model(df):
    mdf = df.copy()
    mdf = mdf[mdf['claim_status'].isin(['Approved', 'Rejected'])]
    mdf['y'] = (mdf['claim_status'] == 'Approved').astype(int)
    mdf['log_claim'] = np.log1p(mdf['claim_amount'].clip(lower=0))
    mdf['age'] = pd.to_numeric(mdf['age'], errors='coerce').fillna(-1)
    mdf['found_in_social_registry'] = mdf['found_in_social_registry'].astype(int)
    top_depts = mdf['dept'].value_counts().head(10).index.tolist()
    mdf['dept_top'] = mdf['dept'].where(mdf['dept'].isin(top_depts), other='Other')
    top_procs = mdf['procedure'].value_counts().head(20).index.tolist()
    mdf['proc_top'] = mdf['procedure'].where(mdf['procedure'].isin(top_procs), other='Other')
    cat_cols = ['dept_top','proc_top','gender']
    mdf_cat = pd.get_dummies(mdf[cat_cols].fillna('missing'), drop_first=True)
    X = pd.concat([mdf[['log_claim','age','found_in_social_registry']].fillna(-1), mdf_cat], axis=1)
    y = mdf['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=1000, solver='liblinear')
    model.fit(X_train, y_train)
    y_pred_prob = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, y_pred_prob)
    report = classification_report(y_test, model.predict(X_test), output_dict=True)
    joblib.dump(model, os.path.join("output", "claim_acceptance_model.joblib"))
    coefs = pd.Series(model.coef_[0], index=X.columns).sort_values(ascending=False).reset_index()
    coefs.columns = ['feature','coef']
    coefs.to_csv(os.path.join(OUT_TABLES, "claim_model_coefficients.csv"), index=False)
    with open(os.path.join(OUT_TABLES, "claim_model_metrics.txt"), "w") as f:
        f.write(f"AUC: {auc}\n")
        f.write(str(report))
    return auc, report, coefs

def main():
    df = load_merged()
    print("Computing demographics ...")
    demographics(df)
    print("Computing treatments ...")
    treatments(df)
    print("Computing aggregate spending ...")
    aggregate_spending(df)
    print("Fitting claim acceptance model ...")
    auc, report, coefs = claim_acceptance_model(df)
    print("Model AUC:", auc)
    print("Descriptive outputs saved to output/tables/ and output/figures/")

if __name__ == "__main__":
    main()
