import joblib
import numpy as np

# Load the trained model
model = joblib.load("model/house_price_model.pkl")

def predict_price(house_data):

    # Extract features from the input dictionary
    bedrooms = house_data["bedrooms"]
    bathrooms = house_data["bathrooms"]
    sqft_living = house_data["sqft_living"]
    sqft_lot = house_data["sqft_lot"]
    floors = house_data["floors"]
    water_front = house_data["water_front"]
    view = house_data["view"]
    condition = house_data["condition"]
    grade = house_data["grade"]
    sqft_above = house_data["sqft_above"]
    sqft_basement = house_data["sqft_basement"]
    lat = house_data["lat"]
    long = house_data["long"]
    sqft_living15 = house_data["sqft_living15"]
    sqft_lot15 = house_data["sqft_lot15"]
    house_age = house_data["house_age"]
    
    # ------------- Feature engineering ------------------
    total_rooms = bedrooms + bathrooms

    living_quality = grade * sqft_living

    sqft_per_room = sqft_living / (total_rooms + 1)

    # Create a numpy array with the input features
    features = np.array([[
        bedrooms,
        bathrooms,
        sqft_living,
        sqft_lot,
        floors,
        water_front,
        view,
        condition,
        grade,
        sqft_above,
        sqft_basement,
        lat,
        long,
        sqft_living15,
        sqft_lot15,
        total_rooms,
        living_quality,
        sqft_per_room,
        house_age
    ]])

    
    # Make the prediction
    prediction_log = model.predict(features)

    prediction = np.expm1(prediction_log)  # Convert back from log scale
    
    return prediction[0]