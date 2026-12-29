"""Web demo: streamlit run app.py"""
import cv2
import numpy as np
import streamlit as st
import torch

from common import SiameseNet, preprocess, to_tensor


@st.cache_resource
def load():
    ckpt = torch.load("outputs/model.pt", map_location="cpu")
    model = SiameseNet(pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt["threshold"]


def read(label):
    source = st.radio(f"{label} source", ["Upload", "Webcam"], horizontal=True)
    if source == "Upload":
        f = st.file_uploader(label, type=["jpg", "jpeg", "png"])
    else:
        f = st.camera_input(label)
    if f is None:
        return None
    img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    face = preprocess(img, require_face=True) if img is not None else None
    if face is None:
        st.error("No face detected. Try a clearer, front-facing photo.")
    else:
        st.image(face, width=200)
    return face


st.title("Deep Facial Verification System")
try:
    model, threshold = load()
except FileNotFoundError:
    st.error("Model not found. Run train.py first.")
    st.stop()

a, b = read("First image"), read("Second image")
if a is not None and b is not None:
    with torch.no_grad():
        ea, eb = model(torch.stack([to_tensor(a), to_tensor(b)]))
    dist = torch.norm(ea - eb).item()
    st.write(f"Cosine similarity: {torch.dot(ea, eb).item():.3f}")
    st.write(f"Distance: {dist:.3f} (threshold {threshold:.3f})")
    if dist <= threshold:
        st.success("Verified")
    else:
        st.error("Not Verified")
