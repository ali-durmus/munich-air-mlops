import requests
import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

# 1. Fetching Real-time Air Quality Data for Munich
print("Fetching air quality data from Open-Meteo API...")
url = "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=48.1374&longitude=11.5754&hourly=pm10,pm2_5,nitrogen_dioxide&past_days=90"

response = requests.get(url)
data = response.json()

# 2. Data Preprocessing
print("Processing data...")
df = pd.DataFrame(data['hourly'])
df = df.dropna()

# Features for our Anomaly Detection model
features = ['pm10', 'pm2_5', 'nitrogen_dioxide']
X = df[features]

# 3. Model Training (Isolation Forest)
# We assume 5% of the data could be anomalies (pollution spikes)
print("Training Isolation Forest model...")
model = IsolationForest(contamination=0.05, random_state=42)
model.fit(X)

# 4. Save the Trained Model
print("Saving the model as 'air_quality_model.pkl'...")
joblib.dump(model, 'air_quality_model.pkl')

print("✅ Step 1 Completed: Model is trained and saved.")
