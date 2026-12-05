from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Digit Classifier", page_icon="✍️", layout="wide")

MODEL_PATH = Path(__file__).parent / "mnist_digit_classifier.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def preprocess(img):
    """Convert an uploaded image to MNIST format (28x28, white digit on black)."""
    img = ImageOps.exif_transpose(img).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    a = np.array(Image.alpha_composite(white, img).convert("L"), dtype=float)

    if np.median(a) > 127:                      # light background -> invert
        a = 255 - a
    a = np.clip(a - np.median(a), 0, None)      # remove background
    if a.max() < 30:
        return None
    a = a / a.max()
    a[a < 0.2] = 0

    digit = Image.fromarray((a * 255).astype(np.uint8))
    digit = digit.crop(digit.getbbox())
    scale = 20 / max(digit.size)
    digit = digit.resize((max(1, round(digit.width * scale)),
                          max(1, round(digit.height * scale))), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return canvas


# Sidebar
with st.sidebar:
    st.header("About")
    st.write("Classifies handwritten digits (0-9) using Machine Learning.")
    st.markdown("**Dataset:** MNIST  \n**Model:** SGDClassifier  \n**Test accuracy:** 91.55%")
    st.header("Tips")
    st.markdown("- One digit per image\n- Thick, dark strokes\n- Plain white background")

# Main page
st.title("✍️ Handwritten Digit Classifier")
st.caption("Upload an image of a handwritten digit to get a prediction.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Keep mnist_digit_classifier.pkl next to app.py.")
    st.stop()

file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])

if file is None:
    st.info("👆 Upload a PNG or JPG image to begin.")
    st.stop()

image = Image.open(file)
processed = preprocess(image)

if processed is None:
    st.error("No digit found. Please upload a clearer image.")
    st.stop()

features = np.array(processed, dtype="float32").reshape(1, -1) / 255.0
probs = load_model().predict_proba(features)[0]
best = int(probs.argmax())

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Uploaded")
    st.image(image, width=220)
with col2:
    st.subheader("Processed (28×28)")
    st.image(processed.resize((220, 220), Image.NEAREST))
with col3:
    st.subheader("Result")
    st.metric("Predicted digit", best)
    st.metric("Confidence", f"{probs[best]:.1%}")
    st.progress(float(probs[best]))

st.divider()
st.subheader("Probability for each digit")
chart = pd.DataFrame({"Digit": [str(i) for i in range(10)], "Probability": probs})
st.bar_chart(chart, x="Digit", y="Probability")

st.subheader("Top 3 predictions")
for i in probs.argsort()[::-1][:3]:
    st.write(f"Digit **{i}**: {probs[i]:.2%}")