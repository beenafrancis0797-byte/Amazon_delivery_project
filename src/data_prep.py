# src/data_prep.py
import pandas as pd
import numpy as np
import math
from pathlib import Path

def haversine(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return np.nan
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2 * math.asin(math.sqrt(a)) * 6371

def prepare_data(path):
    df = pd.read_csv(path)
    if 'Weather' in df.columns:
        df['Weather'] = df['Weather'].fillna('unknown').astype(str).str.lower()
    if 'Agent_Rating' in df.columns:
        df['Agent_Rating'] = pd.to_numeric(df['Agent_Rating'], errors='coerce')
        df['Agent_Rating'] = df['Agent_Rating'].fillna(df['Agent_Rating'].median())
    if 'Order_Date' in df.columns and 'Order_Time' in df.columns:
        df['order_datetime'] = pd.to_datetime(df['Order_Date'].astype(str) + ' ' + df['Order_Time'].astype(str), errors='coerce')
    else:
        df['order_datetime'] = pd.to_datetime(df.get('Order_Time'), errors='coerce')
    if 'Pickup_Time' in df.columns:
        df['pickup_datetime'] = pd.to_datetime(df['Order_Date'].astype(str) + ' ' + df['Pickup_Time'].astype(str), errors='coerce')
    else:
        df['pickup_datetime'] = pd.to_datetime(df.get('Pickup_Time'), errors='coerce')
    df['pickup_lag_minutes'] = (df['pickup_datetime'] - df['order_datetime']).dt.total_seconds() / 60.0
    df['order_hour'] = df['order_datetime'].dt.hour
    df['order_dayofweek'] = df['order_datetime'].dt.dayofweek
    latlon_cols = ['Store_Latitude','Store_Longitude','Drop_Latitude','Drop_Longitude']
    if all(c in df.columns for c in latlon_cols):
        df['distance_km'] = df.apply(lambda r: haversine(r['Store_Latitude'], r['Store_Longitude'],
                                                         r['Drop_Latitude'], r['Drop_Longitude']), axis=1)
    else:
        df['distance_km'] = np.nan
    for c in ['Weather','Traffic','Vehicle','Area','Category']:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower().replace({'nan':'unknown','none':'unknown'})
    critical = ['order_datetime','pickup_datetime','pickup_lag_minutes']
    df = df.dropna(subset=[c for c in critical if c in df.columns])
    return df.reset_index(drop=True)

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "notebooks\\amazon_delivery.csv"
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = prepare_data(path)
    df.to_csv(out_dir / "processed_amazon_delivery.csv", index=False)
    print("Saved cleaned data to outputs/processed_amazon_delivery.csv. Shape:", df.shape)
