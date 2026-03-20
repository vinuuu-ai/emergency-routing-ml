from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import datetime
import random


# ✅ CREATE APP FIRST
app = Flask(__name__)

# ---------------------------
# Load and Train Model
# ---------------------------
data = pd.read_csv("traffic_data.csv")

encoders = {}
for col in data.columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

X = data.drop("Traffic_Level", axis=1)
y = data["Traffic_Level"]

model = DecisionTreeClassifier()
model.fit(X, y)

# ---------------------------
# Prediction Function
# ---------------------------
def predict_traffic(time, day, road, hist):
    input_data = [[
        encoders["Time_of_Day"].transform([time])[0],
        encoders["Day_Type"].transform([day])[0],
        encoders["Road_Type"].transform([road])[0],
        encoders["Historical_Traffic"].transform([hist])[0]
    ]]
    
    pred = model.predict(input_data)[0]
    return encoders["Traffic_Level"].inverse_transform([pred])[0]

# ---------------------------
# ROUTE (must come AFTER app)
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    source = destination = ""
    
    # ✅ DEFINE THESE FIRST
    route_results = []
    best_route = None

    if request.method == "POST":
        import datetime, random

        source = request.form["source"]
        destination = request.form["destination"]

        # Auto time
        hour = datetime.datetime.now().hour
        
        if hour < 12:
            time = "Morning"
        elif hour < 17:
            time = "Afternoon"
        elif hour < 20:
            time = "Evening"
        else:
            time = "Night"

        # Auto day
        day = "Weekday" if datetime.datetime.today().weekday() < 5 else "Weekend"

        routes = ["Route 1", "Route 2", "Route 3"]
        traffic_map = {"Low": 1, "Medium": 2, "High": 3}

        best_score = float('inf')

        for r in routes:
            road = random.choice(["City", "Highway"])
            hist = random.choice(["Low", "Medium", "High"])

            traffic = predict_traffic(time, day, road, hist)
            route_results.append((r, traffic))

            if traffic_map[traffic] < best_score:
                best_score = traffic_map[traffic]
                best_route = r

        result = "Prediction Done"

    return render_template("index.html",
                           result=result,
                           source=source,
                           destination=destination,
                           route_results=route_results,
                           best_route=best_route)
# ---------------------------
# RUN APP
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)