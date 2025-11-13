#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set(style="whitegrid", context="talk")

def safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b == 0, np.nan, a / b)

def load_data(filepath):
    df = pd.read_excel(filepath)
    df.columns = [c.strip() for c in df.columns]
    required = ["Season","Club","Match","Match start","Time played (Min)","Goals","Assist",
                "Shoots","On Target","Passes","Completed Passes","MV"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["Season"] = df["Season"].astype(str)
    return df

def compute_metrics(df):
    minutes = df["Time played (Min)"].to_numpy()
    matches = df["Match"].to_numpy()

    # Per 90 production
    scale_90 = safe_div(minutes, 90)
    df["Goals_per90"]   = safe_div(df["Goals"],  scale_90)
    df["Assists_per90"] = safe_div(df["Assist"], scale_90)

    # Accuracy (0–1)
    df["Shot_Accuracy"] = safe_div(df["On Target"], df["Shoots"])
    df["Pass_Accuracy"] = safe_div(df["Completed Passes"], df["Passes"])

    # Minutes intensity per match
    df["Time_Ratio"] = safe_div(minutes, matches * 90)

    # Transparent overall rating (tunable weights)
    w_goals, w_assists, w_shot, w_pass = 0.35, 0.15, 0.30, 0.20
    rating = (w_goals*df["Goals_per90"] + w_assists*df["Assists_per90"] +
              w_shot*df["Shot_Accuracy"] + w_pass*df["Pass_Accuracy"])
    rmin, rmax = np.nanmin(rating), np.nanmax(rating)
    df["Overall_Rating"] = rating
    df["Overall_Rating_Norm"] = (rating - rmin) / (rmax - rmin) if rmax != rmin else 0.5
    return df

def compute_expected_goals(df, recent_weight=0.4, prior_total_weight=0.6, tolerance=0.2):
    """
    Weighted historical expected goals:
    - Recent season receives recent_weight
    - Earlier seasons share prior_total_weight equally
    - tolerance reduces overconfidence
    """
    n = len(df)
    weights = np.zeros(n)
    if n >= 1:
        weights[-1] = recent_weight
    if n > 1:
        weights[:-1] = prior_total_weight / (n - 1)

    per90_combo    = 0.6*df["Goals_per90"] + 0.4*df["Assists_per90"]
    accuracy_combo = 0.6*df["Shot_Accuracy"] + 0.4*df["Pass_Accuracy"]
    x_factor       = df["Time_Ratio"] * per90_combo * accuracy_combo
    y_value        = x_factor * (df["Goals"] + df["On Target"])

    new_goals_comp = y_value.to_numpy() * weights * (1 - tolerance)
    exp_goals      = np.nansum(new_goals_comp)

    df["X_Factor"] = x_factor
    df["Y_Value"] = y_value
    df["Weight"] = weights
    df["New_Goals_Component"] = new_goals_comp
    return exp_goals

def plot_descriptive(df, outdir):
    seasons = df["Season"].to_numpy()
    width = 0.25
    x = np.arange(len(seasons))
    fig, ax = plt.subplots(figsize=(14,6))
    ax.bar(x - width, df["Match"], width, label="Matches", color="#4e79a7")
    ax.bar(x,          df["Goals"], width, label="Goals",   color="#f28e2b")
    ax.bar(x + width,  df["Assist"], width, label="Assists", color="#e15759")
    ax.set_xticks(x); ax.set_xticklabels(seasons, rotation=45, ha="right")
    ax.set_ylabel("Count"); ax.set_title("Matches, Goals, Assists by Season")
    ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "01_bar_matches_goals_assists.png", dpi=200)

def plot_per90(df, outdir):
    seasons = df["Season"].to_numpy()
    fig, ax = plt.subplots(figsize=(14,6))
    ax.plot(seasons, df["Goals_per90"], marker="o", label="Goals per 90", color="#59a14f")
    ax.plot(seasons, df["Assists_per90"], marker="o", label="Assists per 90", color="#edc948")
    ax.set_ylabel("Per 90"); ax.set_title("Per-90 production by Season")
    ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "02_line_per90.png", dpi=200)

def plot_accuracy(df, outdir):
    seasons = df["Season"].to_numpy()
    fig, ax = plt.subplots(figsize=(14,6))
    ax.plot(seasons, df["Shot_Accuracy"], marker="o", label="Shot accuracy (On Target / Shoots)", color="#b07aa1")
    ax.plot(seasons, df["Pass_Accuracy"], marker="o", label="Pass accuracy (Completed / Passes)", color="#76b7b2")
    ax.set_ylabel("Accuracy (0–1)"); ax.set_title("Accuracy by Season")
    ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "03_line_accuracy.png", dpi=200)

def plot_rating_and_mv(df, outdir):
    seasons = df["Season"].to_numpy()
    fig, ax = plt.subplots(figsize=(14,6))
    ax.plot(seasons, df["Overall_Rating_Norm"], marker="o", label="Overall rating (normalized)", color="#ff9da7")
    ax.set_ylabel("0–1"); ax.set_title("Overall rating trend")
    ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "04_line_overall_rating.png", dpi=200)

    fig, ax = plt.subplots(figsize=(14,6))
    ax.plot(seasons, df["MV"], marker="o", label="Market value", color="#9c755f")
    ax.set_ylabel("Market Value (consistent units)"); ax.set_title("Market value trend")
    ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "05_line_market_value.png", dpi=200)

def save_tables(df, outdir):
    cols = ["Season","Club","Match","Match start","Time played (Min)","Goals","Assist",
            "Shoots","On Target","Passes","Completed Passes","MV",
            "Goals_per90","Assists_per90","Shot_Accuracy","Pass_Accuracy",
            "Time_Ratio","Overall_Rating","Overall_Rating_Norm","X_Factor","Y_Value","Weight","New_Goals_Component"]
    df[cols].to_csv(outdir / "metrics_table.csv", index=False)
    df.to_excel(outdir / "processed_metrics.xlsx", index=False)

def run(input_path=r"c:\Users\Youssef\Desktop\Halland-Project\Data\Erling_Haaland.xlsx.xlsx", output_dir="outputs"):
    outdir = Path(output_dir); outdir.mkdir(parents=True, exist_ok=True)
    df = load_data(input_path)
    df = compute_metrics(df)
    exp_goals = compute_expected_goals(df)

    print(f"Expected Goals (weighted historical method): {exp_goals:.2f}")

    plot_descriptive(df, outdir)
    plot_per90(df, outdir)
    plot_accuracy(df, outdir)
    plot_rating_and_mv(df, outdir)
    save_tables(df, outdir)

if __name__ == "__main__":
    run()
