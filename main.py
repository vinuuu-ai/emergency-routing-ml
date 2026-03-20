import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load dataset
data = pd.read_csv("traffic_data.csv")

# Encode data
encoders = {}
for col in data.columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# Split data
X = data.drop("Traffic_Level", axis=1)
y = data["Traffic_Level"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

print("Model trained successfully!")

# Prediction function
def predict_traffic(time, day, road, hist):
    input_data = [[
        encoders["Time_of_Day"].transform([time])[0],
        encoders["Day_Type"].transform([day])[0],
        encoders["Road_Type"].transform([road])[0],
        encoders["Historical_Traffic"].transform([hist])[0]
    ]]
    
    pred = model.predict(input_data)[0]
    return encoders["Traffic_Level"].inverse_transform([pred])[0]

# Test routes
routes = [
    {"name": "Route 1", "time": "Morning", "day": "Weekday", "road": "City", "hist": "High"},
    {"name": "Route 2", "time": "Morning", "day": "Weekday", "road": "Highway", "hist": "Medium"},
    {"name": "Route 3", "time": "Morning", "day": "Weekday", "road": "City", "hist": "Medium"}
]

traffic_map = {"Low": 1, "Medium": 2, "High": 3}

best_route = None
best_score = float('inf')

print("\nTraffic Prediction:")

for route in routes:
    traffic = predict_traffic(route["time"], route["day"], route["road"], route["hist"])
    score = traffic_map[traffic]
    
    print(route["name"], "→", traffic)
    
    if score < best_score:
        best_score = score
        best_route = route["name"]

print("\nBest Route:", best_route)