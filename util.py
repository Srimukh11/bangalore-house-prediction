import json
import pickle
import numpy as np
import os

__locations = None
__data_columns = None
__model = None

def load_saved_artifacts():
    print("Loading saved artifacts...")

    global __data_columns
    global __locations
    global __model

    try:
        # Get absolute paths
        base_dir = os.path.dirname(os.path.abspath(__file__))
        columns_path = os.path.join(base_dir, '../model/columns.json')
        model_path = os.path.join(base_dir, '../model/banglore_home_prices_model.pickle')

        with open(columns_path, 'r') as f:
            data = json.load(f)
            __data_columns = data['data_columns']
            __locations = __data_columns[3:]  # Assuming first 3 are sqft, bath, bhk

        with open(model_path, 'rb') as f:
            __model = pickle.load(f)

        print("Artifacts loaded successfully.")
    except Exception as e:
        print("Error loading artifacts:", str(e))

def get_location_names():
    if __locations is None:
        print("Locations not loaded.")
        return []
    return __locations

def get_estimated_price(location, sqft, bhk, bath):
    try:
        loc_index = __data_columns.index(location.lower())
    except:
        loc_index = -1

    x = np.zeros(len(__data_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    return round(__model.predict([x])[0], 2)
