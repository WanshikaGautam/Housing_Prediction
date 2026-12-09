
import streamlit as st
import pandas as pd
import joblib
import base64

from pathlib import Path


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HOMESCAPE | Property Valuation",
    page_icon="🏠",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

ASSETS_PATH = PROJECT_ROOT / "assets"

MODEL_PATH = (
    PROJECT_ROOT / "models" / "house_price_model.joblib"
)

DATA_PATH = (
    PROJECT_ROOT / "dataset" / "housing_cleaned.csv"
)

CSS_PATH = ASSETS_PATH / "style.css"

HERO_PATH = ASSETS_PATH / "hero.html"

IMAGE_PATH = ASSETS_PATH / "#dream.jpg"



# ==========================================
# 3. LOAD EXTERNAL CSS AND BACKGROUND IMAGE
# ==========================================

if not CSS_PATH.exists():
    st.error("Missing file: assets/style.css")
    st.stop()

if not IMAGE_PATH.exists():
    st.error("Missing file: assets/ocean-villa.jpg")
    st.stop()

css_content = CSS_PATH.read_text(encoding="utf-8")

image_base64 = base64.b64encode(
    IMAGE_PATH.read_bytes()
).decode("utf-8")

image_url = f"data:image/jpeg;base64,{image_base64}"

css_content = css_content.replace(
    "BACKGROUND_IMAGE",
    image_url
)

st.html(f"<style>{css_content}</style>")


# ==========================================
# 4. LOAD HERO HTML
# ==========================================

if not HERO_PATH.exists():
    st.error("Missing file: assets/hero.html")
    st.stop()

hero_content = HERO_PATH.read_text(encoding="utf-8")

st.html(hero_content)


# ==========================================
# 5. LOAD TRAINED ML MODEL
# ==========================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


try:

    model = load_model()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================
# 6. LOAD HOUSING DATASET
# ==========================================

@st.cache_data
def load_housing_data():

    return pd.read_csv(DATA_PATH)


try:

    housing_data = load_housing_data()

except Exception as e:

    st.error(f"Dataset loading failed: {e}")
    st.stop()


# ==========================================
# 7. SUCCESS MESSAGE
# ==========================================

st.success(
    "Property intelligence engine is ready."
)


# ==========================================
# 8. LOCATION OPTIONS
# ==========================================

city_options = sorted(
    housing_data["city"].dropna().unique()
)

zip_options = sorted(
    housing_data["statezip"].dropna().unique()
)


# ==========================================
# 9. PROPERTY VALUATION SECTION
# ==========================================

st.divider()

st.header("Discover Your Property's Value")

st.write(
    "Enter your property details to receive "
    "a machine-learning-powered valuation."
)


# ==========================================
# 10. PROPERTY INPUT FORM
# ==========================================

with st.form("house_prediction_form"):

    col1, col2 = st.columns(2)


    # --------------------------------------
    # PROPERTY INFORMATION
    # --------------------------------------

    with col1:

        st.subheader("Property Information")

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            max_value=20,
            value=3
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0.5,
            max_value=20.0,
            value=2.0,
            step=0.5
        )

        sqft_living = st.number_input(
            "Living Area (sqft)",
            min_value=100,
            value=1800
        )

        sqft_lot = st.number_input(
            "Lot Area (sqft)",
            min_value=100,
            value=5000
        )

        floors = st.number_input(
            "Floors",
            min_value=1.0,
            max_value=5.0,
            value=1.0,
            step=0.5
        )

        waterfront = st.selectbox(
            "Waterfront Property",
            options=[0, 1],
            format_func=lambda x:
                "Yes" if x == 1 else "No"
        )

        view = st.number_input(
            "View Rating",
            min_value=0,
            max_value=4,
            value=0
        )

        condition = st.number_input(
            "Property Condition (1-5)",
            min_value=1,
            max_value=5,
            value=3
        )


    # --------------------------------------
    # ADDITIONAL PROPERTY DETAILS
    # --------------------------------------

    with col2:

        st.subheader("Additional Details")

        sqft_above = st.number_input(
            "Above Ground Area (sqft)",
            min_value=0,
            value=1500
        )

        sqft_basement = st.number_input(
            "Basement Area (sqft)",
            min_value=0,
            value=300
        )

        yr_built = st.number_input(
            "Year Built",
            min_value=1800,
            max_value=2014,
            value=2000
        )

        yr_renovated = st.number_input(
            "Year Renovated (0 if never)",
            min_value=0,
            max_value=2014,
            value=0
        )

        city = st.selectbox(
            "City",
            options=city_options
        )

        statezip = st.selectbox(
            "ZIP Code",
            options=zip_options
        )

        # Dataset contains sales from 2014
        sale_year = 2014

        sale_month = st.selectbox(
            "Sale Month",
            options=[5, 6, 7],
            format_func=lambda x: {
                5: "May",
                6: "June",
                7: "July"
            }[x]
        )


    # --------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------

    submit_button = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )


# ==========================================
# 11. HOUSE PRICE PREDICTION
# ==========================================

if submit_button:

    input_data = {

        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "yr_built": yr_built,
        "yr_renovated": yr_renovated,
        "city": city,
        "statezip": statezip,
        "sale_year": sale_year,
        "sale_month": sale_month

    }

    input_df = pd.DataFrame([input_data])

    try:

        predicted_price = model.predict(input_df)[0]

        st.divider()

        st.subheader("Your Property Valuation")

        st.metric(
            label="Estimated Property Price",
            value=f"${predicted_price:,.2f}"
        )

        st.success(
            "Your property valuation has been generated successfully!"
        )

        st.info(
            "This estimate is generated using your trained "
            "Linear Regression model. It is not a formal appraisal."
        )

        st.caption(
            "Currency: USD"
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    HOMESCAPE · INTELLIGENT PROPERTY VALUATION
</div>
""", unsafe_allow_html=True)
