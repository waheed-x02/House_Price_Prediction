import streamlit as st

from predict import predict_price

st.title("🏠 House Price Prediction")

st.write(
    """
    Estimate the selling price of a house using a
    Linear Regression model trained on the
    King County Housing dataset.
    """
)

# Sidebar
st.sidebar.title("About this model")

st.sidebar.write("**Algorithm:** Random Forest Regressor")

st.sidebar.write("**Dataset:** King County House Sales")

st.sidebar.write("**Features:** 19")

st.sidebar.subheader("Built With")

st.sidebar.write("- Python")

st.sidebar.write("- scikit-learn")

st.sidebar.write("- Streamlit")

# Property Details
st.header("Property Details")

bedrooms = st.slider("Bedrooms", 1, 10, 3)
bathrooms = st.number_input("Bathrooms", 1.0, 10.0, 2.0)
floors = st.selectbox("Floors", [1, 1.5, 2, 2.5, 3,], index=2)
house_age = st.slider("House Age", 0, 150, 20)

# House Size
st.header("House Size")

sqft_living = st.number_input("Living Area (sqft)", 500, 10000, 2000)
sqft_lot = st.number_input("Lot Size (sqft)", 500, 50000, 5000)
sqft_above = st.number_input("Above Ground Area", 500, 10000, 1500)
sqft_basement = st.number_input("Basement Area", 0, 5000, 0)

# House Quality
st.header("House Quality")

waterfront = st.radio("Waterfront", ["Yes", "No"],)
waterfront = 1 if waterfront == "Yes" else 0
view = st.slider("View Rating", 0, 4, 2)
condition = st.slider("Condition", 1, 5, 3)
grade = st.slider("Grade", 1, 13, 7)

# Advanced Features
with st.expander("Advanced Features"):
    lat = st.number_input("Latitude", value=47.50)
    long = st.number_input("Longitude", value=-122.20)
    sqft_living15 = st.number_input("Average Nearby Living Area", 500, 10000, 1800)
    sqft_lot15 = st.number_input("Average Nearby Lot Size", 500, 50000, 6000)

house_data = {
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "sqft_living": sqft_living,
    "sqft_lot": sqft_lot,
    "floors": floors,
    "waterfront": waterfront,
    "view": view,
    "condition": condition,
    "grade": grade,
    "sqft_above": sqft_above,
    "sqft_basement": sqft_basement,
    "lat": lat,
    "long": long,
    "sqft_living15": sqft_living15,
    "sqft_lot15": sqft_lot15,
    "house_age": house_age
}

if st.button("Predict Price"):
    price = predict_price(house_data)

    st.success(f"Estimated House Price\n\n${price:,.2f}")