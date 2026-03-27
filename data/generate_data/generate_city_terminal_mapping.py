import pandas as pd
import numpy as np

# load datasets
cities = pd.read_csv("cities_with_lat_lon.csv")
terminals = pd.read_csv("rail_terminals.csv")

# haversine function
def haversine(lat1, lon1, lat2, lon2):

    R = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))

    return R * c


rows = []

for _, city in cities.iterrows():

    best_terminal = None
    best_distance = float("inf")

    for _, terminal in terminals.iterrows():

        dist = haversine(
            city["latitude"],
            city["longitude"],
            terminal["lat"],
            terminal["lon"]
        )

        if dist < best_distance:
            best_distance = dist
            best_terminal = terminal["station_code"]

    rows.append({
        "city": city["city"],
        "terminal": best_terminal,
        "distance_km": round(best_distance,2)
    })


mapping = pd.DataFrame(rows)

mapping.to_csv("city_terminal_mapping.csv", index=False)

print("city_terminal_mapping.csv generated!")