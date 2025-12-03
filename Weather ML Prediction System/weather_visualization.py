import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# =====================
# LOAD DATA
# =====================
df = pd.read_csv("weather - weather.csv", low_memory=False)

# KEEP ONLY NUMERIC COLUMNS
df = df.select_dtypes(include="number")

# DROP COLUMNS WITH TOO MANY NANS
threshold = 0.2 * len(df)
df = df.dropna(thresh=threshold, axis=1)

# IMPUTE MISSING VALUES
df = df.fillna(df.median(numeric_only=True))

# =====================
# 1. DISTRIBUTION DE LA TEMPÉRATURE
# =====================
plt.figure(figsize=(6,4))
sns.histplot(df["MeanTemp"], kde=True, bins=40, color="orange")
plt.title("Distribution de la température moyenne (MeanTemp)")
plt.xlabel("Température (°C)")
plt.ylabel("Fréquence")
plt.savefig("plot_weather_distribution.png")
plt.show()

# =====================
# 2. MATrice DE CORRÉLATION
# =====================
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Matrice de corrélation du dataset météo")
plt.savefig("plot_weather_heatmap.png")
plt.show()

# =====================
# 3. SCATTER PLOT
# =====================
plt.figure(figsize=(6,4))
plt.scatter(df["MaxTemp"], df["MeanTemp"], alpha=0.5)
plt.xlabel("MaxTemp")
plt.ylabel("MeanTemp")
plt.title("Lien entre la température maximale et moyenne")
plt.savefig("plot_weather_scatter.png")
plt.show()
