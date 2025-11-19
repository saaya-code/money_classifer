import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# ------------------------------
# CONFIG
# ------------------------------

st.set_page_config(
    page_title="Tunisian Money Detector",
    page_icon="💸",
    layout="centered"
)

# Load YOLO model
@st.cache_resource
def load_model():
    model = YOLO("best.pt")   # <-- your model file
    return model

model = load_model()

# Map YOLO class names to actual TND values
CLASS_VALUE = {
    "5": 5,
    "10": 10,
    "20": 20,
    "50": 50
}

# ------------------------------
# UI
# ------------------------------

st.title("💸 Tunisian Banknote Detector")
st.write("Upload a photo and the app will detect the banknotes and calculate the total amount.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png","webp"])

if uploaded_file:
    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    
    # Convert RGB to BGR for YOLO (OpenCV format)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Run YOLO inference
    results = model(img_bgr)[0]

    total_amount = 0
    detections = []

    # Loop through detected objects
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        if cls_name in CLASS_VALUE:
            value = CLASS_VALUE[cls_name]
            total_amount += value
            detections.append((cls_name, value))

    # Draw YOLO annotations
    annotated = results.plot()  # numpy array (BGR)
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # ------------------------------
    # RESULTS
    # ------------------------------

    st.subheader("📸 Detected Notes")
    st.image(annotated, caption="Detected banknotes", use_column_width=True)

    if detections:
        st.subheader("💵 Notes Found:")
        for cls_name, value in detections:
            st.write(f"- **{cls_name} TND** note detected")

        st.subheader("💰 Total Amount:")
        st.markdown(f"## 👉 **{total_amount} TND**")
    else:
        st.warning("No banknotes detected. Try another image.")
