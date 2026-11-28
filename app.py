"""Streamlit demo.  Run:  streamlit run app.py"""
import streamlit as st

from src.predict import BirdPredictor
from src.validate import ValidationError


@st.cache_resource  # one predictor (and one loaded model) for the whole app
def get_predictor():
    return BirdPredictor()


st.set_page_config(page_title="Bird Species Predictor", page_icon="🐦")
st.title("Bird Species Predictor")
st.caption("Upload a bird photo (JPG or PNG). The model returns its top 3 guesses "
           "from the 200 CUB-200-2011 species.")

predictor = get_predictor()
cfg = predictor.cfg
upload = st.file_uploader(
    f"Bird photo (max {cfg['max_upload_mb']} MB)", type=cfg["allowed_types"]
)

if upload is not None:
    data = upload.getvalue()
    try:
        results = predictor.predict_upload(upload.name, data)
    except ValidationError as e:
        st.error(str(e))
    except FileNotFoundError as e:
        st.warning(str(e))
    else:
        st.image(data, use_container_width=True)
        st.subheader("Top predictions")
        for rank, r in enumerate(results, 1):
            st.write(f"**{rank}. {r['species']}** — {r['confidence']:.1%}")
            st.progress(r["confidence"])
