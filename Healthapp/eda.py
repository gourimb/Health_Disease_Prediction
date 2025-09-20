import base64
import io
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import numpy as np

def generate_eda():
    df = pd.read_csv("Training.csv")   # adjust path if needed

    # Dataset Info
    total_rows, total_cols = df.shape
    columns = list(df.columns)

    # Plots dictionary
    symptom_freq = None
    heatmap = None
    symptom_count_plot = None
    top_corr_pairs = None
    prognosis_symptom_boxplot = None

    # ---------------- Symptom frequency (Top 20) ----------------
    if "prognosis" in df.columns:
        symptom_counts = df.drop(columns=["prognosis"]).sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(symptom_counts.index[:20], symptom_counts.values[:20], color="orange")
        plt.xticks(rotation=90)
        ax.set_title("Top 20 Symptom Frequency")
        symptom_freq = fig_to_base64(fig)

    # ---------------- Correlation heatmap (10 random symptoms) ----------------
    numeric_df = df.drop(columns=["prognosis"], errors="ignore").select_dtypes(include="number")
    if numeric_df.shape[1] > 10:
        sampled_cols = random.sample(list(numeric_df.columns), 10)
        corr = numeric_df[sampled_cols].corr()

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, cmap="coolwarm", annot=True, fmt=".2f", ax=ax)
        ax.set_title("Correlation Heatmap (10 Random Symptoms)")
        heatmap = fig_to_base64(fig)

    # ---------------- Distribution of symptoms per patient ----------------
    df_no_prog = df.drop(columns=["prognosis"], errors="ignore")
    symptom_counts_per_row = df_no_prog.sum(axis=1)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(symptom_counts_per_row, bins=20, kde=False, color="green", ax=ax)
    ax.set_title("Distribution of Number of Symptoms per Patient")
    ax.set_xlabel("Number of Symptoms")
    ax.set_ylabel("Frequency")
    symptom_count_plot = fig_to_base64(fig)

  



    # ---------------- Top correlated symptom pairs ----------------
    corr_matrix = df_no_prog.corr()

    # Take upper triangle only (to avoid duplicates)
    corr_matrix = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Unstack and sort
    corr_pairs = corr_matrix.unstack().dropna().sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 5))
    corr_pairs.plot(kind="bar", ax=ax, color="purple")
    ax.set_title("Top 20 Symptom Correlations")
    ax.set_ylabel("Correlation")
    ax.set_xticklabels([f"{i[0]} vs {i[1]}" for i in corr_pairs.index], rotation=90)
    top_corr_pairs = fig_to_base64(fig)

    # ---------------- Top correlated symptom pairs ----------------
    corr_matrix = df_no_prog.corr()

    # Take upper triangle only (to avoid duplicates)
    corr_matrix = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Unstack and sort
    corr_pairs = (
       corr_matrix.unstack()
       .dropna()
       .sort_values(ascending=False)
       .head(20)
    )


   # Convert into DataFrame for table
    top_corr_df = pd.DataFrame(
       [(i[0], i[1], v) for i, v in corr_pairs.items()],
       columns=["Symptom 1", "Symptom 2", "Correlation"]
    )




    # ---------------- Avg symptoms per prognosis (boxplot) ----------------
    if "prognosis" in df.columns:
        df["symptom_count"] = df_no_prog.sum(axis=1)
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.boxplot(x="prognosis", y="symptom_count", data=df, ax=ax)
        plt.xticks(rotation=90)
        ax.set_title("Symptom Count Distribution per Prognosis")
        prognosis_symptom_boxplot = fig_to_base64(fig)

    return {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "columns": columns,
        "symptom_freq": symptom_freq,
        "heatmap": heatmap,
        "symptom_count_plot": symptom_count_plot,
        "top_corr_pairs": top_corr_pairs,
        "prognosis_symptom_boxplot": prognosis_symptom_boxplot,
    }

def fig_to_base64(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    plt.close(fig)
    return img_base64


