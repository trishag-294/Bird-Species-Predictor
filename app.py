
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

with left:
    st.subheader("📷 Upload a photograph")
    uploaded_file = st.file_uploader(
        "Choose a bird image",
        type=["jpg", "jpeg", "png"],
        key="bird_upload",
        help="Choose a clear image in which the bird is visible.",
    )
    if uploaded_file is not None:
        st.image(
            uploaded_file,
            caption=uploaded_file.name,
            use_container_width=True,
        )
    else:
        st.info("Your bird photograph will appear here.")

with right:
    st.subheader("🔎 Identification")
    st.markdown(
        '<p class="muted">The model will return up to three likely species '
        'from its trained classes.</p>',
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

    if identify_clicked and uploaded_file is not None:
        try:
            image_bytes = uploaded_file.getvalue()
            if not image_bytes:
                st.error("The uploaded file is empty. Please choose another image.")
            else:
                with st.spinner("Loading model and analysing image..."):
                    predictor = load_predictor()
                    raw_results = call_prediction(
                        predictor,
                        uploaded_file.name,
                        image_bytes,
                    )
                    predictions = normalize_predictions(raw_results)

                st.success("Analysis complete!")
                st.markdown("### Top predictions")
                for rank, item in enumerate(predictions, start=1):
                    st.markdown(
                        f'<div class="result-card"><b>#{rank} · '
                        f'{item["species"]}</b><br>'
                        f'<span class="muted">Confidence: '
                        f'{item["confidence"]:.1%}</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.progress(item["confidence"])

                st.caption(
                    "These are model estimates, not guaranteed identifications. "
                    "The model can only recognize classes represented in its training data."
                )

        except Exception as exc:
            st.error("Prediction failed. The detailed error is shown below.")
            st.exception(exc)
            st.info(
                "If the error mentions a missing model file, check that the trained "
                "weights are present at the model path configured in config.json."
            )

st.divider()
st.markdown(
    '<p class="muted" style="text-align:center;">Built with Python · '
    'Streamlit · ResNet-50 image classification</p>',
    unsafe_allow_html=True,
)

