import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("C:\\Users\\LENOVO\\Downloads\\datacdr1971-2012.csv")

# Show dataset
print(df.head())

# -------------------------
# CLEAN COLUMN NAMES
# -------------------------
df.columns = df.columns.str.strip()
print(df.columns)

# Rename columns safely (based on position)
df.rename(columns={
    df.columns[0]: 'state',
    df.columns[1]: 'year',
    df.columns[2]: 'death_rate'
}, inplace=True)

# -------------------------
# CHECK MISSING VALUES
# -------------------------
print(df.isnull().sum())

# Fill missing values
df.fillna(method='ffill', inplace=True)

# -------------------------
# DATASET INFO
# -------------------------
print(df.info())


# -------------------------
# ANALYSIS 1: Death rate by state
# -------------------------
state_death = df.groupby('state')['death_rate'].mean()
print(state_death)
plt.figure()
state_death.plot(kind='bar')
plt.xlabel("State")
plt.ylabel("Average Death Rate")
plt.title("Death Rate by State")
plt.show()

# -------------------------
# ANALYSIS 2: Year-wise trend
# -------------------------
year_trend = df.groupby('year')['death_rate'].mean()

plt.figure()
year_trend.plot()
plt.xlabel("Year")
plt.ylabel("Death Rate")
plt.title("Death Rate Trend Over Years")
plt.show()

# -------------------------
# ANALYSIS 3: Top 5 states
# -------------------------
top_states = state_death.sort_values(ascending=False).head(5)

plt.figure()
sns.barplot(x=top_states.values, y=top_states.index)
plt.title("Top 5 States with Highest Death Rate")
plt.show()

# -------------------------
# ANALYSIS 4: 
# -------------------------
top_states = state_death.sort_values(ascending=False).head(5)

plt.figure()
plt.pie(top_states, labels=top_states.index, autopct='%1.1f%%')
plt.title("Top 5 States Contribution in Death Rate")
plt.show()

# -------------------------
# ANALYSIS 5: Heatmap
# -------------------------
pivot = df.pivot_table(values='death_rate', index='state', columns='year')

plt.figure(figsize=(10,6))
sns.heatmap(pivot, cmap="YlOrRd")
plt.title("State vs Year Death Rate Heatmap")
plt.show()

# -------------------------
# MACHINE LEARNING MODEL
# -------------------------
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X = df[['year']]
y = df['death_rate']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("R2 Score:", r2_score(y_test, pred))

plt.scatter(X_test, y_test)
plt.plot(X_test, pred)
plt.xlabel("Year")
plt.ylabel("Death Rate")
plt.title("Death Rate Prediction")
plt.show()