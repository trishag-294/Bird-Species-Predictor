"""Bird Species Predictor - Streamlit web interface.

Run locally with:
    pip install -r requirements.txt
    streamlit run app.py
"""
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Bird Species Predictor",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, responsive styling. The app remains usable if custom CSS is unavailable.
st.markdown("""
<style>
    .stApp { background: #f5f8f6; }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    .hero {
        padding: 2rem 2.2rem; border-radius: 22px;
        background: linear-gradient(115deg, #123c35 0%, #1d6655 60%, #72a88a 100%);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.1rem); margin: 0; }
    .hero p { color: #e4f3eb; font-size: 1.05rem; margin: .55rem 0 0; }
    .small-label { text-transform: uppercase; letter-spacing: .13em;
        color: #bfe1ce; font-size: .75rem; font-weight: 700; }
    .result-card {
        background: white; padding: 1rem 1.2rem; border-radius: 14px;
        border: 1px solid #e2ebe5; margin: .5rem 0;
    }
    .muted { color: #60736a; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# Import the existing prediction service. Supports both common project layouts.
try:
    from src.predict import BirdPredictor
    from src.validate import ValidationError
except ModuleNotFoundError:
    try:
        from predict import BirdPredictor
        from validate import ValidationError
    except ModuleNotFoundError:
        BirdPredictor = None
        ValidationError = Exception

@st.cache_resource(show_spinner="Loading the bird recognition model...")
def load_predictor():
    if BirdPredictor is None:
        raise ImportError(
            "Could not import the prediction modules. Check that src/predict.py "
            "and src/validate.py (or predict.py and validate.py) are in the repository."
        )
    return BirdPredictor()

with st.sidebar:
    st.markdown("## 🐦 BirdScope")
    st.caption("AI-powered bird image classification")
    st.divider()
    st.markdown("**How to use**")
    st.markdown(
        "1. Upload a clear bird photograph.\\n"
        "2. Select **Identify bird**.\\n"
        "3. Explore the model's top three predictions."
    )
    st.divider()
    st.markdown("**Supported files**")
    st.write("JPG · JPEG · PNG")
    st.caption("Maximum upload size: 5 MB (configurable)")
    st.divider()
    st.caption("Academic project · BMS College of Engineering")

st.markdown("""
<div class="hero">
  <div class="small-label">Discover the world of birds</div>
  <h1>Bird Species Predictor 🪶</h1>
  <p>Upload a bird photo and let our image-classification model suggest its species.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("📷 Upload a photograph")
    uploaded = st.file_uploader(
        "Choose a bird image",
        type=["jpg", "jpeg", "png"],
        help="Use a clear image where the bird is visible. JPG and PNG are supported.",
        label_visibility="collapsed",
    )
    if uploaded:
        st.image(uploaded, caption=uploaded.name, use_container_width=True)
    else:
        st.info("Your image preview will appear here after you upload a file.")

with right:
    st.subheader("🔎 Identification")
    st.markdown(
        '<p class="muted">The model evaluates the uploaded image and returns '
        'the three most likely species from its trained classes.</p>',
        unsafe_allow_html=True,
    )
    identify = st.button(
        "✨ Identify bird",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None,
    )
    if st.button("↻ Clear image", use_container_width=True):
        st.rerun()

    if identify and uploaded is not None:
        st.write("DEBUG: Identify button clicked!")
        st.write("DEBUG: Predictor class:", BirdPredictor)
        try:
            with st.spinner("Analysing image... Please wait."):
                predictor = load_predictor()
                results = predictor.predict_upload(uploaded.name, uploaded.getvalue())

            st.success("Analysis complete")
            st.markdown("### Top 3 predictions")
            for rank, item in enumerate(results, start=1):
                species = item["species"]
                confidence = float(item["confidence"])
                st.markdown(
                    f'<div class="result-card"><b>#{rank} &nbsp; {species}</b>'
                    f'<br><span class="muted">Confidence: {confidence:.1%}</span></div>',
                    unsafe_allow_html=True,
                )
                st.progress(max(0.0, min(1.0, confidence)))
            st.caption(
                "Predictions are model estimates, not guaranteed identification. "
                "The model is limited to the species represented in its training data."
            )
        except FileNotFoundError:
            st.error(
                "The trained model file is missing. Add "
                "`models/resnet50_cub.pt` to the project before deployment."
            )
        except ValidationError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unable to run prediction: {exc}")

st.divider()
st.markdown(
    '<p class="muted" style="text-align:center;">Built with Python · Streamlit · '
    'ResNet-50 image classification</p>',
    unsafe_allow_html=True,
)

