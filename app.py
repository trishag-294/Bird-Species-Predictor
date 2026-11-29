
"""Bird Species Predictor - Streamlit web app.

Run from the project folder:   streamlit run app.py
Needs the trained model at models/resnet50_cub.pt (see README).
"""
from pathlib import Path

import streamlit as st

try:
    from src.predict import BirdPredictor
    from src.validate import ValidationError
except ImportError:  # if app.py is placed inside src/
    from predict import BirdPredictor
    from validate import ValidationError


# ---------------------------------------------------------------------------
# Page setup (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bird Species Predictor",
    page_icon="🪶",
    layout="wide",
)

st.markdown(
    """
    <style>
      .hero {
        background: linear-gradient(135deg, #16352a 0%, #24543f 100%);
        border-radius: 18px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.6rem;
        color: #f5f3ec;
      }
      .hero h1 { color: #f5f3ec; margin: .35rem 0 .4rem 0; font-size: 2.3rem; }
      .hero p  { color: #d4e6dc; margin: 0; font-size: 1.05rem; }
      .muted   { color: #8a948e; font-size: .95rem; }
      .result-card {
        border: 1px solid rgba(128,128,128,.35);
        border-left: 5px solid #e07a3f;
        border-radius: 12px;
        padding: .8rem 1rem;
        margin: .7rem 0 .35rem 0;
      }
      .result-card.top { border-left-color: #2f9e6e; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR / "models" / "resnet50_cub.pt"


def find_model_file():
    """Return the trained model path. Looks in models/ first, then anywhere in the
    project folder and in Downloads, so a renamed copy like 'resnet50_cub (1).pt' still works."""
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL
    search_dirs = [APP_DIR, APP_DIR.parent, Path.home() / "Downloads"]
    for folder in search_dirs:
        if folder.exists():
            matches = sorted(folder.rglob("resnet50_cub*.pt*")) if folder != APP_DIR.parent \
                else sorted(folder.glob("*/models/resnet50_cub*.pt*"))
            if matches:
                return matches[0]
    return None


@st.cache_resource
def load_predictor(model_path):
    """Create the predictor once; the model inside it is loaded once and reused."""
    return BirdPredictor(config_path=str(APP_DIR / "config.json"), model_path=str(model_path))


def call_prediction(predictor, filename, image_bytes):
    """Validate the upload and run the model. Returns the top-k results."""
    return predictor.predict_upload(filename, image_bytes)


def normalize_predictions(raw_results):
    """Turn the model output into [{'species': str, 'confidence': float 0..1}, ...].

    Accepts a list of dicts ({'species', 'confidence'}) or (species, confidence) pairs.
    Confidences given as percentages (e.g. 87.5) are converted to 0..1.
    """
    predictions = []
    for item in raw_results or []:
        if isinstance(item, dict):
            species = item.get("species") or item.get("label") or item.get("name")
            confidence = item.get("confidence", item.get("score", item.get("probability", 0)))
        else:
            species, confidence = item[0], item[1]
        confidence = float(confidence)
        if confidence > 1:
            confidence /= 100.0
        confidence = min(max(confidence, 0.0), 1.0)
        predictions.append({"species": str(species), "confidence": confidence})
    predictions.sort(key=lambda p: p["confidence"], reverse=True)
    return predictions


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div style="text-transform:uppercase;letter-spacing:.13em;
                  color:#bfe1ce;font-size:.75rem;font-weight:700;">
        Discover the world of birds
      </div>
      <h1>Bird Species Predictor 🪶</h1>
      <p>Upload a bird photograph and let the model suggest its species.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Clear uploader state before the widget is created.
if st.session_state.pop("clear_bird_upload", False):
    st.session_state.pop("bird_upload", None)
    st.session_state.pop("bird_predictions", None)

left, right = st.columns([1.05, 0.95], gap="large")

# ---------------------------------------------------------------------------
# Left: upload
# ---------------------------------------------------------------------------
with left:
    st.subheader("📷 Upload a photograph")
    uploaded_file = st.file_uploader(
        "Choose a bird image",
        type=["jpg", "jpeg", "png"],
        key="bird_upload",
        help="JPG or PNG, up to 5 MB. Choose a clear image in which the bird is visible.",
    )
    if uploaded_file is not None:
        st.image(uploaded_file, caption=uploaded_file.name, use_container_width=True)
    else:
        st.info("Your bird photograph will appear here.")

# ---------------------------------------------------------------------------
# Right: identification
# ---------------------------------------------------------------------------
with right:
    st.subheader("🔎 Identification")
    st.markdown(
        '<p class="muted">The model returns the three most likely species '
        "out of the 200 species it was trained on.</p>",
        unsafe_allow_html=True,
    )

    identify_clicked = st.button(
        "✨ Identify bird",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    )
    clear_clicked = st.button("↻ Clear image", use_container_width=True)

    if clear_clicked:
        st.session_state["clear_bird_upload"] = True
        st.rerun()

    # A new upload makes old results invalid
    if uploaded_file is not None and st.session_state.get("bird_predictions_for") != uploaded_file.name:
        st.session_state.pop("bird_predictions", None)

    if identify_clicked and uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        try:
            model_path = find_model_file()
            if model_path is None:
                raise FileNotFoundError(str(DEFAULT_MODEL))
            with st.spinner("Loading model and analysing image..."):
                predictor = load_predictor(str(model_path))
                raw_results = call_prediction(predictor, uploaded_file.name, image_bytes)
                predictions = normalize_predictions(raw_results)
            st.session_state["bird_predictions"] = predictions
            st.session_state["bird_predictions_for"] = uploaded_file.name
        except ValidationError as exc:
            # Bad upload: wrong type, too big, too small, not really an image
            st.error(f"⚠️ {exc}")
        except FileNotFoundError:
            st.error("The trained model file was not found.")
            st.info(
                "Put **resnet50_cub.pt** in this exact folder, then click Identify again:\n\n"
                f"`{DEFAULT_MODEL.parent}`"
            )
        except Exception as exc:  # anything unexpected
            st.error("Prediction failed. The detailed error is shown below.")
            st.exception(exc)

    predictions = st.session_state.get("bird_predictions")
    if predictions:
        st.success("Analysis complete!")
        st.markdown("### Top predictions")
        for rank, item in enumerate(predictions, start=1):
            card_class = "result-card top" if rank == 1 else "result-card"
            st.markdown(
                f'<div class="{card_class}"><b>#{rank} · {item["species"]}</b><br>'
                f'<span class="muted">Confidence: {item["confidence"]:.1%}</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(item["confidence"])

        if predictions[0]["confidence"] < 0.30:
            st.warning(
                "Low confidence: this bird may not be one of the 200 species the model "
                "knows, or the photo may be unclear."
            )
        st.caption(
            "These are model estimates, not guaranteed identifications. "
            "The model only recognises the 200 species in the CUB-200-2011 dataset."
        )

st.divider()
st.markdown(
    '<p class="muted" style="text-align:center;">Built with Python · '
    "Streamlit · ResNet-50 image classification · BMS College of Engineering</p>",
    unsafe_allow_html=True,
)
