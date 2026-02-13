# weather_analysis.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_FILE = "weather_data.csv"
OUT_DIR = "weather_reports"

def ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)

def load_data(path=DATA_FILE):
    df = pd.read_csv(path)
    # parse date column
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.sort_values('date').reset_index(drop=True)
    return df

def basic_checks(df):
    print("=== HEAD ===")
    print(df.head(), "\n")
    print("=== INFO ===")
    print(df.info(), "\n")
    print("=== DESCRIBE ===")
    print(df.describe(include='all'), "\n")
    print("Missing values per column:")
    print(df.isna().sum(), "\n")
    print("Date range:", df['date'].min(), "to", df['date'].max())

def preprocess(df):
    # create month and year columns for aggregation
    df['month'] = df['date'].dt.month
    df['month_name'] = df['date'].dt.month_name()
    # basic imputation example: fill missing numeric with column means
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    return df

def save_summary(df):
    summary = df.describe()
    summary.to_csv(os.path.join(OUT_DIR, "summary_stats.csv"))
    print("Saved summary_stats.csv")

def plot_temperature_time_series(df):
    plt.figure(figsize=(10,5))
    plt.plot(df['date'], df['temp_avg'], marker='o', linestyle='-')
    plt.title("Average Temperature Over Time")
    plt.xlabel("Date")
    plt.ylabel("Temp (°C)")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "temp_time_series.png")
    plt.savefig(out)
    print("Saved", out)
    plt.close()

def plot_rainfall_by_month(df):
    agg = df.groupby('month_name', sort=False).agg({'rainfall_mm':'sum'}).reindex(
        pd.date_range(df['date'].min().replace(day=1), periods=12, freq='MS').month_name(),
        fill_value=0
    ).dropna(how='all')
    # fallback if reindexing fails (small sample): do simple groupby
    if agg.empty:
        agg = df.groupby('month_name').agg({'rainfall_mm':'sum'})
    plt.figure(figsize=(8,4))
    plt.bar(agg.index, agg['rainfall_mm'])
    plt.xticks(rotation=45, ha='right')
    plt.title("Total Rainfall by Month")
    plt.ylabel("Rainfall (mm)")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "rainfall_by_month.png")
    plt.savefig(out)
    print("Saved", out)
    plt.close()

def plot_distributions(df):
    # Histogram for avg temp
    plt.figure(figsize=(6,4))
    plt.hist(df['temp_avg'].dropna(), bins=10)
    plt.title("Temperature (avg) Distribution")
    plt.xlabel("Temp (°C)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "temp_histogram.png"))
    plt.close()

    # Boxplot for rainfall
    plt.figure(figsize=(6,4))
    plt.boxplot(df['rainfall_mm'].dropna(), vert=True)
    plt.title("Rainfall (mm) - Boxplot")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rainfall_boxplot.png"))
    plt.close()
    print("Saved distribution plots")

def correlation_heatmap(df):
    corr = df.select_dtypes(include=np.number).corr()
    plt.figure(figsize=(6,5))
    im = plt.imshow(corr, interpolation='nearest', aspect='auto')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ticks = range(len(corr.columns))
    plt.xticks(ticks, corr.columns, rotation=45, ha='right')
    plt.yticks(ticks, corr.columns)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "correlation_matrix.png"))
    plt.close()
    print("Saved correlation matrix")

def monthly_summary(df):
    m = df.groupby(['month','month_name']).agg({
        'temp_avg':'mean',
        'rainfall_mm':'sum',
        'humidity':'mean'
    }).reset_index().sort_values('month')
    out = os.path.join(OUT_DIR, "monthly_summary.csv")
    m.to_csv(out, index=False)
    print("Saved", out)
    return m

def main():
    ensure_out_dir()
    df = load_data()
    basic_checks(df)
    df = preprocess(df)
    save_summary(df)
    plot_temperature_time_series(df)
    plot_rainfall_by_month(df)
    plot_distributions(df)
    correlation_heatmap(df)
    monthly_summary(df)
    print("Done. Check the 'weather reports' folder for images and CSVs.")

if __name__ == "__main__":
    main()
