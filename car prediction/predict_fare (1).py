import pandas as pd
import joblib
import os

data_path = 'ride_data.csv'
model_path = '.'

df = pd.read_csv(data_path, parse_dates=['pickup_time'])
print(df.head())

model = joblib.load(os.path.join(model_path, 'model_rf.joblib'))
le_pick = joblib.load(os.path.join(model_path, 'labelencoder_pick.joblib'))
le_drop = joblib.load(os.path.join(model_path, 'labelencoder_drop.joblib'))

def predict_fare(distance_km, passenger_count, pickup_zone, drop_zone, pickup_hour, pickup_dayofweek):
    pz = le_pick.transform([pickup_zone])[0] if pickup_zone in le_pick.classes_ else 0
    dz = le_drop.transform([drop_zone])[0] if drop_zone in le_drop.classes_ else 0
    X = pd.DataFrame([{'distance_km': distance_km,
                       'passenger_count': passenger_count,
                       'hour': pickup_hour,
                       'dayofweek': pickup_dayofweek,
                       'pickup_zone_enc': pz,
                       'drop_zone_enc': dz}])
    return model.predict(X)[0]

print('Example prediction:', predict_fare(5.2, 1, 'Zone_5_2', 'Zone_5_3', 9, 2))
