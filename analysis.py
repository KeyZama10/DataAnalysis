import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from scipy import stats
import os

# Set aesthetic style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# 1. Data Understanding
print("--- Step 1: Data Understanding ---")
df = pd.read_csv('/Users/irfanahmedshaikh/Desktop/DALIA2/stock_prices_daily.csv')
print(f"First 5 rows:\n{df.head()}")
print(f"\nDataset Shape: {df.shape}")
print(f"\nColumn names and types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# 2. Data Cleaning
print("\n--- Step 2: Data Cleaning ---")
# Handling missing values (though initial check showed 0, good to be robust)
df.dropna(inplace=True)
# Removing duplicates
df.drop_duplicates(inplace=True)
# Convert date columns to datetime
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce', utc=True)
    df.dropna(subset=['Date'], inplace=True)
print("Data cleaned.")

# 3. Exploratory Data Analysis
print("\n--- Step 3: EDA ---")
print(f"Summary Statistics:\n{df.describe()}")

# Boxplots for outliers
numeric_cols = df.select_dtypes(include=[np.number]).columns
plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols):
    plt.subplot(3, 3, i+1)
    sns.boxplot(y=df[col])
    plt.title(f'Boxplot of {col}')
plt.tight_layout()
plt.savefig('boxplots.png')
plt.close()

# Histograms with KDE
plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols):
    plt.subplot(3, 3, i+1)
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.savefig('histograms.png')
plt.close()

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.savefig('heatmap.png')
plt.close()

# 4. Sampling Techniques
print("\n--- Step 4: Sampling ---")
sample_df = df.sample(frac=0.3, random_state=42)
print(f"Original shape: {df.shape}, Sample shape: {sample_df.shape}")
print("\nComparison of means (Original vs Sample):")
print(pd.DataFrame({'Original': df[numeric_cols].mean(), 'Sample': sample_df[numeric_cols].mean()}))

# 5. Probability Distribution
print("\n--- Step 5: Probability Distribution ---")
for col in numeric_cols:
    skewness = df[col].skew()
    kurtosis = df[col].kurtosis()
    print(f"{col}: Skewness = {skewness:.2f}, Kurtosis = {kurtosis:.2f}")

# 6. Statistical Properties
print("\n--- Step 6: Statistical Properties ---")
stats_props = pd.DataFrame({
    'Mean': df[numeric_cols].mean(),
    'Median': df[numeric_cols].median(),
    'Variance': df[numeric_cols].var(),
    'Std Dev': df[numeric_cols].std()
})
print(stats_props)

# 7. Clustering
print("\n--- Step 7: Clustering ---")
# Use Close and Volume for clustering
X_cluster = df[['Close', 'Volume']].dropna()
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_cluster)

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Close', y='Volume', hue='Cluster', palette='viridis')
plt.title('K-Means Clustering (Close vs Volume)')
plt.savefig('clustering.png')
plt.close()

# 8. Linear Regression
print("\n--- Step 8: Linear Regression ---")
# Predict Close from Open, High, Low
X = df[['Open', 'High', 'Low']]
y = df['Close']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)
print(f"Coefficient: {lr.coef_}")
print(f"Intercept: {lr.intercept_:.2f}")

# 9. Statistical Inference
print("\n--- Step 9: Statistical Inference ---")
corr, p_value = stats.pearsonr(df['Open'], df['Close'])
print(f"Pearson Correlation between Open and Close: {corr:.4f}")
print(f"P-value: {p_value:.4e}")
if p_value < 0.05:
    print("Interpretation: The correlation is statistically significant (p < 0.05).")
else:
    print("Interpretation: The correlation is NOT statistically significant.")

# 10. Time Series Analysis
print("\n--- Step 10: Time Series Analysis ---")
if 'Date' in df.columns:
    df_ts = df.groupby('Date')['Close'].mean().reset_index()
    df_ts.set_index('Date', inplace=True)
    
    plt.figure(figsize=(14, 7))
    plt.plot(df_ts.index, df_ts['Close'], label='Daily Avg Close Price')
    plt.title('Stock Price Trend Over Time')
    plt.xlabel('Date')
    plt.ylabel('Price')
    
    # Moving Average
    df_ts['MA30'] = df_ts['Close'].rolling(window=30).mean()
    plt.plot(df_ts.index, df_ts['MA30'], label='30-Day Moving Average', color='red')
    plt.legend()
    plt.savefig('timeseries.png')
    plt.close()
    print("Time series plots generated.")

print("\nAnalysis Complete.")
