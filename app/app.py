"""
AvionVision - AI-Powered Biodiversity Monitoring Dashboard
Main Streamlit Application
"""

import sys
import json
import io
import zipfile
from pathlib import Path
from datetime import datetime, date
from collections import defaultdict

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

# Ensure app/ directory is on sys.path for local module imports
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import database as db
import visualizations as vz

# -----------------------------------------------------------------------------
# 1. STREAMLIT CONFIGURATION & THEMING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AvionVision | AI Biodiversity Dashboard",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_css():
    """Inject custom CSS stylesheet."""
    css_path = APP_DIR / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# -----------------------------------------------------------------------------
# 2. MODEL SPECIFICATIONS & ASSET PATHS
# -----------------------------------------------------------------------------
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "efficientnet_finetuned_best.keras"
FALLBACK_MODEL_PATH = MODEL_DIR / "efficientnet_best.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
if not CLASS_NAMES_PATH.exists():
    CLASS_NAMES_PATH = PROJECT_ROOT / "class_names.json"

IMG_SIZE = 224
NUM_CLASSES = 20

def clean_species_name(raw_name: str) -> str:
    """Format raw CUB label e.g. '001.Black_footed_Albatross' -> 'Black-footed Albatross'."""
    if not isinstance(raw_name, str):
        return str(raw_name)
    if "." in raw_name and raw_name.split(".")[0].isdigit():
        raw_name = raw_name.split(".", 1)[1]
    name = raw_name.replace("_", " ").strip()
    hyphenated = ["Black-footed", "Groove-billed", "Red-winged", "Black-billed", "Olive-sided"]
    for h in hyphenated:
        name = name.replace(h.replace("-", " "), h)
    return name

@st.cache_data
def load_class_mapping():
    """Load JSON mapping of class index (0-19) to species names."""
    if not CLASS_NAMES_PATH.exists():
        st.error(f"Class names mapping not found at {CLASS_NAMES_PATH}")
        return {}
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Ensure keys are integers
    return {int(k): v for k, v in data.items()}

# -----------------------------------------------------------------------------
# 3. EFFICIENTNET CACHED MODEL LOADER
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading fine-tuned EfficientNetB0 model...")
def load_classification_model():
    """
    Load the trained EfficientNetB0 model once using Streamlit resource caching.
    Uses robust architecture reconstruction with trained weight extraction to ensure
    seamless compatibility across TensorFlow and Keras versions.
    """
    target_path = MODEL_PATH if MODEL_PATH.exists() else FALLBACK_MODEL_PATH
    if not target_path.exists():
        return None

    try:
        import tensorflow as tf

        # Reconstruct the exact EfficientNetB0 architecture from train_effecientnet.py
        base_model = tf.keras.applications.EfficientNetB0(
            weights=None,
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
        x = base_model(inputs, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
        x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
        outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="dense")(x)
        model = tf.keras.Model(inputs, outputs, name="avionvision_efficientnetb0")

        # Extract weights from the .keras zip archive
        with zipfile.ZipFile(target_path, "r") as z:
            import h5py
            weight_bytes = io.BytesIO(z.read("model.weights.h5"))
            with h5py.File(weight_bytes, "r") as f:
                # 1. Base model weights (Conv2D, DepthwiseConv2D, BatchNormalization, Normalization)
                sub_h5 = f["layers"]["functional"]["layers"]
                type_counters = defaultdict(int)
                type_mapping = {
                    "Conv2D": "conv2d",
                    "DepthwiseConv2D": "depthwise_conv2d",
                    "BatchNormalization": "batch_normalization",
                    "Normalization": "normalization"
                }

                for layer in base_model.layers:
                    cname = layer.__class__.__name__
                    if cname in type_mapping:
                        prefix = type_mapping[cname]
                        idx = type_counters[prefix]
                        h5_key = prefix if idx == 0 else f"{prefix}_{idx}"
                        type_counters[prefix] += 1

                        if h5_key in sub_h5 and "vars" in sub_h5[h5_key]:
                            h5_vars = sub_h5[h5_key]["vars"]
                            # Handle both tensor arrays and scalar datasets safely
                            weights = [np.array(h5_vars[str(k)]) for k in range(len(h5_vars))]
                            if weights:
                                layer.set_weights(weights)

                # 2. Dense head weights
                dense_kernel = np.array(f["layers"]["dense"]["vars"]["0"])
                dense_bias = np.array(f["layers"]["dense"]["vars"]["1"])
                model.get_layer("dense").set_weights([dense_kernel, dense_bias])

        return model

    except Exception as e:
        st.session_state["_model_load_error"] = str(e)
        return None

def predict_species(model, image: Image.Image, class_map: dict):
    """
    Run inference on uploaded PIL Image:
    - Resize to 224 x 224
    - Convert to RGB
    - Use float32 pixel values in range 0 - 255
    - Return top 5 predictions with confidence percentages
    """
    if model is None:
        raise RuntimeError("Trained EfficientNetB0 model is not loaded.")

    # Preprocessing
    rgb_image = image.convert("RGB")
    resized_image = rgb_image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    img_array = np.array(resized_image, dtype=np.float32)
    # Shape: (1, 224, 224, 3) with float32 values 0-255
    input_tensor = np.expand_dims(img_array, axis=0)

    preds = model.predict(input_tensor, verbose=0)[0]

    # Get top 5 indices sorted by highest probability
    top5_indices = np.argsort(preds)[::-1][:5]
    
    results = []
    for rank, idx in enumerate(top5_indices, start=1):
        raw_name = class_map.get(idx, f"Class_{idx}")
        cleaned = clean_species_name(raw_name)
        confidence = float(preds[idx]) * 100.0
        results.append({
            "rank": rank,
            "class_idx": idx,
            "raw_name": raw_name,
            "species": cleaned,
            "confidence": round(confidence, 2)
        })

    return pd.DataFrame(results)

# -----------------------------------------------------------------------------
# 4. INITIALIZE APP STATE & DATABASE
# -----------------------------------------------------------------------------
db.init_db()
class_map = load_class_mapping()
model = load_classification_model()

# -----------------------------------------------------------------------------
# 5. SIDEBAR NAVIGATION & SYSTEM STATUS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.5rem 0 1rem 0;">
            <div style="display: flex; align-items: center; gap: 0.65rem;">
                <span style="font-size: 2rem;">🦅</span>
                <div>
                    <h2 style="margin: 0; font-size: 1.4rem; color: #FFFFFF; font-weight: 700; letter-spacing: -0.5px;">AvionVision</h2>
                    <p style="margin: 0; font-size: 0.78rem; color: #35B779; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">Biodiversity AI</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("---")

    nav_options = [
        "📊 Dashboard",
        "🔍 Species Identification",
        "📈 Biodiversity Analytics",
        "📜 Observation History",
        "ℹ️ About Project"
    ]
    if "nav_selection" not in st.session_state:
        st.session_state["nav_selection"] = nav_options[0]

    nav_choice = st.radio(
        "Navigation",
        nav_options,
        key="nav_selection",
        label_visibility="collapsed"
    )

    st.markdown("---")
    
    # Model Status Card in Sidebar
    model_status_label = "Online (Fine-tuned B0)" if model is not None else "Demo / Offline"
    model_status_color = "#35B779" if model is not None else "#E6A23C"
    
    st.markdown(
        f"""
        <div style="background: #191F25; border: 1px solid #26303A; border-radius: 10px; padding: 0.85rem; margin-bottom: 1rem;">
            <div style="font-size: 0.75rem; color: #9EABB8; text-transform: uppercase; font-weight: 600;">Engine Architecture</div>
            <div style="font-size: 0.92rem; color: #FFFFFF; font-weight: 600; margin: 0.2rem 0;">EfficientNetB0 (224×224)</div>
            <div style="display: flex; align-items: center; gap: 0.4rem; font-size: 0.78rem; color: {model_status_color}; font-weight: 600;">
                <span style="width: 7px; height: 7px; border-radius: 50%; background: {model_status_color};"></span>
                {model_status_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Demo Data Toggle when DB is empty
    actual_db_df = db.get_all_observations()
    has_actual_data = not actual_db_df.empty

    st.markdown(
        """
        <div style="font-size: 0.75rem; color: #9EABB8; text-transform: uppercase; font-weight: 600; margin-bottom: 0.4rem;">
            Data Source Mode
        </div>
        """,
        unsafe_allow_html=True
    )
    
    if not has_actual_data:
        use_demo_data = st.toggle("Use Demo Observations", value=True, help="Enable synthetic demo observations when local database is empty.")
    else:
        use_demo_data = False
        st.markdown(
            f"""
            <div style="background: rgba(53, 183, 121, 0.1); border: 1px solid rgba(53, 183, 121, 0.3); border-radius: 6px; padding: 0.5rem 0.7rem; font-size: 0.8rem; color: #35B779;">
                ✓ Using Live SQLite DB ({len(actual_db_df)} records)
            </div>
            """,
            unsafe_allow_html=True
        )

# Determine working dataset
if has_actual_data:
    active_df = actual_db_df
    is_demo_mode = False
elif use_demo_data:
    active_df = db.generate_demo_observations()
    is_demo_mode = True
else:
    active_df = pd.DataFrame()
    is_demo_mode = False

kpis = db.get_kpi_metrics(active_df)

# -----------------------------------------------------------------------------
# 6. HEADER COMPONENT
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="avion-header">
        <div class="avion-title-area">
            <h1>🦅 AvionVision</h1>
            <p>AI-Powered Bird Species Identification & Biodiversity Monitoring</p>
        </div>
        <div style="text-align: right;">
            <div class="avion-status-badge">
                <span class="avion-status-dot"></span>
                System Ready • {NUM_CLASSES} Species Active
            </div>
            <div style="font-size: 0.8rem; color: #9EABB8; margin-top: 0.4rem;">
                📅 {datetime.now().strftime("%A, %B %d, %Y")}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

if is_demo_mode:
    st.markdown(
        """
        <div class="demo-banner">
            <span>ℹ️</span>
            <div>
                <b>Demo Mode Active:</b> Showing 75 pre-populated synthetic observations across 20 bird species because the local database is currently empty.
                Upload an image in <b>Species Identification</b> to automatically record real field observations!
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# 7. PAGE ROUTING & LOGIC
# -----------------------------------------------------------------------------

# =============================================================================
# VIEW 1: DASHBOARD
# =============================================================================
if nav_choice == "📊 Dashboard":
    st.markdown("### Monitoring Overview")
    
    # KPI Metric Cards
    demo_badge = '<span class="kpi-badge">Demo</span>' if is_demo_mode else '<span class="kpi-badge">Live DB</span>'
    avg_conf_display = f"{kpis['average_confidence']:.1f}%" if kpis['total_observations'] > 0 else "N/A"
    most_common_display = kpis['most_common_species'] if kpis['total_observations'] > 0 else "None"
    most_common_sub = f"{kpis['most_common_count']} observations" if kpis['total_observations'] > 0 else "No data"

    st.markdown(
        f"""
        <div class="kpi-container">
            <div class="kpi-card">
                {demo_badge}
                <div class="kpi-label">📊 Total Observations</div>
                <div class="kpi-value">{kpis['total_observations']}</div>
                <div class="kpi-subtext">Recorded biodiversity samples</div>
            </div>
            <div class="kpi-card">
                {demo_badge}
                <div class="kpi-label">🕊️ Species Identified</div>
                <div class="kpi-value">{kpis['unique_species']} <span style="font-size: 1rem; color: #9EABB8;">/ {NUM_CLASSES}</span></div>
                <div class="kpi-subtext">Supported CUB-200 categories</div>
            </div>
            <div class="kpi-card">
                {demo_badge}
                <div class="kpi-label">👑 Most Detected Species</div>
                <div class="kpi-value" style="font-size: 1.25rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="{most_common_display}">
                    {most_common_display}
                </div>
                <div class="kpi-subtext">{most_common_sub}</div>
            </div>
            <div class="kpi-card">
                {demo_badge}
                <div class="kpi-label">🎯 Average Confidence</div>
                <div class="kpi-value">{avg_conf_display}</div>
                <div class="kpi-subtext">Mean model certainty score</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Grid of Dashboard Visualizations
    col_chart_left, col_chart_right = st.columns([3, 2])

    with col_chart_left:
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">📈 Daily Observation Activity</div>', unsafe_allow_html=True)
            st.plotly_chart(vz.plot_observation_trends(active_df), width="stretch")

    with col_chart_right:
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">🥧 Species Share Ratio</div>', unsafe_allow_html=True)
            st.plotly_chart(vz.plot_species_share_donut(active_df), width="stretch")

    # Recent Observations Table & Quick Upload Callout
    col_recent, col_cta = st.columns([3, 2])

    with col_recent:
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">🕒 Recent Field Observations</div>', unsafe_allow_html=True)
            if not active_df.empty:
                recent_display = active_df.head(6)[["timestamp", "species", "confidence", "image_filename"]].copy()
                recent_display["confidence"] = recent_display["confidence"].apply(lambda c: f"{c:.1f}%")
                recent_display["timestamp"] = recent_display["timestamp"].astype(str).str[:19]
                st.dataframe(
                    recent_display,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "timestamp": st.column_config.TextColumn("Timestamp"),
                        "species": st.column_config.TextColumn("Species Identified"),
                        "confidence": st.column_config.TextColumn("Confidence"),
                        "image_filename": st.column_config.TextColumn("Image Source")
                    }
                )
            else:
                st.info("No observation history recorded yet. Use the Species Identification module to run predictions.")

    with col_cta:
        with st.container(border=True):
            st.markdown(
                """
                <div class="avion-card-title">🚀 Quick Identification</div>
                <p style="color: #9EABB8; font-size: 0.92rem; line-height: 1.5; margin-bottom: 1.2rem;">
                    Deploy our fine-tuned <b>EfficientNetB0</b> deep learning pipeline on field imagery.
                    Predict bird species, inspect top-5 probability rankings, and automatically sync to your SQLite observation registry.
                </p>
                """,
                unsafe_allow_html=True
            )
            def _go_to_identification():
                st.session_state["nav_selection"] = "🔍 Species Identification"

            st.button(
                "Open Species Identification →",
                on_click=_go_to_identification,
                width="stretch"
            )


# =============================================================================
# VIEW 2: SPECIES IDENTIFICATION
# =============================================================================
elif nav_choice == "🔍 Species Identification":
    st.markdown("### AI Species Identification")
    st.markdown(
        """
        <p style="color: #9EABB8; font-size: 0.95rem; margin-top: -0.5rem; margin-bottom: 1.5rem;">
            Upload a bird image to perform fine-grained species classification with our trained EfficientNet model.
        </p>
        """,
        unsafe_allow_html=True
    )

    if model is None:
        err_detail = st.session_state.get("_model_load_error", f"Model checkpoint not found at {MODEL_PATH}.")
        st.error(f"EfficientNetB0 model could not be loaded: {err_detail}")

    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">📷 Upload Bird Image</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Choose a bird photograph (JPG, JPEG, or PNG)",
                type=["jpg", "jpeg", "png"],
                help="High-resolution, centered photographs provide optimal classification accuracy."
            )

            pil_image = None
            predict_button = False
            if uploaded_file is not None:
                try:
                    pil_image = Image.open(uploaded_file)
                    pil_image.load()
                    st.image(
                        pil_image,
                        caption=f"Uploaded: {uploaded_file.name} ({pil_image.width}×{pil_image.height})",
                        width="stretch"
                    )
                    predict_button = st.button(
                        "🔮 Predict Bird Species",
                        width="stretch",
                        type="primary",
                        disabled=(model is None)
                    )
                except Exception as e:
                    pil_image = None
                    st.error(f"Invalid or corrupted image file: {str(e)}")
            else:
                st.info("Please upload a JPG, JPEG, or PNG image to start prediction.")

    with col_result:
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">📊 Classification Results</div>', unsafe_allow_html=True)

            if pil_image is not None and predict_button:
                try:
                    with st.spinner("Analyzing image features using EfficientNetB0..."):
                        top5_df = predict_species(model, pil_image, class_map)

                        top_pred = top5_df.iloc[0]
                        top_species = top_pred["species"]
                        top_confidence = top_pred["confidence"]

                        # Automatically save successful observation to SQLite database
                        new_id = db.add_observation(
                            species=top_species,
                            confidence=top_confidence,
                            image_filename=uploaded_file.name
                        )

                        # Display Top Prediction Box
                        st.markdown(
                            f"""
                            <div class="prediction-box">
                                <div style="font-size: 0.8rem; color: #35B779; font-weight: 600; text-transform: uppercase;">
                                    Top Predicted Species (Rank #1)
                                </div>
                                <h2 class="prediction-species-title">{top_species}</h2>
                                <div class="prediction-confidence-pill">
                                    Confidence: {top_confidence:.1f}%
                                </div>
                                <div style="font-size: 0.78rem; color: #9EABB8; margin-top: 0.6rem;">
                                    ✓ Successfully recorded to SQLite observation history (Record ID: #{new_id})
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.markdown("#### Top 5 Confidence Distribution")
                        st.plotly_chart(vz.plot_top5_confidence(top5_df), width="stretch")

                        # Top 5 Breakdown Table
                        table_display = top5_df[["rank", "species", "confidence"]].copy()
                        table_display["confidence"] = table_display["confidence"].apply(lambda x: f"{x:.2f}%")
                        st.dataframe(
                            table_display,
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "rank": st.column_config.NumberColumn("Rank", format="#%d"),
                                "species": st.column_config.TextColumn("Bird Species"),
                                "confidence": st.column_config.TextColumn("Confidence Score")
                            }
                        )
                except Exception as e:
                    st.error(f"Prediction failed: {str(e)}")

            elif pil_image is not None:
                st.markdown(
                    """
                    <div style="text-align: center; padding: 3rem 1rem; color: #9EABB8;">
                        <span style="font-size: 2.5rem;">👆</span>
                        <p style="margin-top: 0.8rem;">Click <b>'Predict Bird Species'</b> on the left to run EfficientNet inference.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    """
                    <div style="text-align: center; padding: 4rem 1rem; color: #9EABB8;">
                        <span style="font-size: 2.8rem;">🕊️</span>
                        <p style="margin-top: 1rem; font-size: 0.95rem;">Awaiting image upload...</p>
                        <p style="font-size: 0.82rem; color: #6D7B89;">
                            The model takes 224×224 RGB inputs and maps features against 20 fine-grained CUB species categories.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


# =============================================================================
# VIEW 3: BIODIVERSITY ANALYTICS
# =============================================================================
elif nav_choice == "📈 Biodiversity Analytics":
    st.markdown("### Biodiversity Analytics & Ecological Insights")
    st.markdown(
        """
        <p style="color: #9EABB8; font-size: 0.95rem; margin-top: -0.5rem; margin-bottom: 1.5rem;">
            Explore population distributions, observation trends over time, and prediction confidence metrics.
        </p>
        """,
        unsafe_allow_html=True
    )

    if active_df.empty:
        st.warning("No observation data currently available to generate analytics. Add observations or enable Demo mode.")
    else:
        # Distribution Chart
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">📊 Species Population Frequency Distribution</div>', unsafe_allow_html=True)
            st.plotly_chart(vz.plot_species_distribution(active_df), width="stretch")

        col_trend, col_conf = st.columns([1, 1], gap="medium")

        with col_trend:
            with st.container(border=True):
                st.markdown('<div class="avion-card-title">📅 Observation Activity Trends Over Time</div>', unsafe_allow_html=True)
                st.plotly_chart(vz.plot_observation_trends(active_df), width="stretch")

        with col_conf:
            with st.container(border=True):
                st.markdown('<div class="avion-card-title">🎯 Model Prediction Confidence Spread</div>', unsafe_allow_html=True)
                st.plotly_chart(vz.plot_confidence_distribution(active_df), width="stretch")

        # Summary Metrics Table
        with st.container(border=True):
            st.markdown('<div class="avion-card-title">📋 Summary Statistics by Species</div>', unsafe_allow_html=True)
            species_summary = active_df.groupby("species").agg(
                observations=("id", "count"),
                avg_confidence=("confidence", "mean"),
                min_confidence=("confidence", "min"),
                max_confidence=("confidence", "max")
            ).reset_index().sort_values("observations", ascending=False)

            species_summary["avg_confidence"] = species_summary["avg_confidence"].apply(lambda x: f"{x:.1f}%")
            species_summary["min_confidence"] = species_summary["min_confidence"].apply(lambda x: f"{x:.1f}%")
            species_summary["max_confidence"] = species_summary["max_confidence"].apply(lambda x: f"{x:.1f}%")

            st.dataframe(
                species_summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "species": st.column_config.TextColumn("Species"),
                    "observations": st.column_config.NumberColumn("Total Sightings"),
                    "avg_confidence": st.column_config.TextColumn("Avg Confidence"),
                    "min_confidence": st.column_config.TextColumn("Min Confidence"),
                    "max_confidence": st.column_config.TextColumn("Max Confidence")
                }
            )


# =============================================================================
# VIEW 4: OBSERVATION HISTORY
# =============================================================================
elif nav_choice == "📜 Observation History":
    st.markdown("### Observation History Registry")
    st.markdown(
        """
        <p style="color: #9EABB8; font-size: 0.95rem; margin-top: -0.5rem; margin-bottom: 1.5rem;">
            Inspect, filter, and audit all recorded bird species predictions stored in the local SQLite database.
        </p>
        """,
        unsafe_allow_html=True
    )

    # Filtering Controls
    with st.expander("🔍 Filter Observations", expanded=True):
        col_f1, col_f2 = st.columns([2, 2])
        
        all_species_list = sorted(active_df["species"].unique()) if not active_df.empty else []
        
        with col_f1:
            selected_species = st.multiselect(
                "Filter by Species",
                options=all_species_list,
                default=[],
                help="Select one or multiple species to filter the table."
            )
            
        with col_f2:
            min_date = active_df["timestamp"].min().date() if not active_df.empty else date.today()
            max_date = max(date.today(), active_df["timestamp"].max().date()) if not active_df.empty else date.today()
            date_filter = st.date_input(
                "Filter by Date Range",
                value=(min_date, max_date),
                help="Specify start and end dates."
            )

    # Apply filters
    filtered_df = active_df.copy()
    if not filtered_df.empty and selected_species:
        filtered_df = filtered_df[filtered_df["species"].isin(selected_species)]
    
    if not filtered_df.empty and isinstance(date_filter, (tuple, list)) and len(date_filter) == 2:
        s_date, e_date = date_filter
        if s_date and e_date:
            filtered_df = filtered_df[
                (filtered_df["timestamp"].dt.date >= s_date) &
                (filtered_df["timestamp"].dt.date <= e_date)
            ]

    # Data Display Panel
    with st.container(border=True):
        st.markdown(
            f'<div class="avion-card-title">📜 Stored Observation Records ({len(filtered_df)} items)</div>',
            unsafe_allow_html=True
        )

        if not filtered_df.empty:
            display_table = filtered_df[["id", "timestamp", "species", "confidence", "image_filename"]].copy()
            display_table["confidence"] = display_table["confidence"].apply(lambda c: f"{c:.2f}%")
            display_table["timestamp"] = display_table["timestamp"].astype(str).str[:19]

            st.dataframe(
                display_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "id": st.column_config.NumberColumn("Record ID", format="#%d"),
                    "timestamp": st.column_config.TextColumn("Timestamp"),
                    "species": st.column_config.TextColumn("Species Identified"),
                    "confidence": st.column_config.TextColumn("Confidence"),
                    "image_filename": st.column_config.TextColumn("Image Source File")
                }
            )

            col_export, col_clear = st.columns([3, 1])
            with col_export:
                csv_data = filtered_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Export Observation History (CSV)",
                    data=csv_data,
                    file_name=f"avionvision_observations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

            with col_clear:
                if not is_demo_mode:
                    if st.button("🗑️ Clear Database", help="Deletes all recorded observations permanently."):
                        db.clear_all_observations()
                        st.success("All observation records cleared successfully.")
                        st.rerun()

        else:
            st.info("No observation records matching the selected filters.")


# =============================================================================
# VIEW 5: ABOUT PROJECT
# =============================================================================
elif nav_choice == "ℹ️ About Project":
    st.markdown("### About AvionVision")
    st.markdown(
        """
        <p style="color: #9EABB8; font-size: 0.95rem; margin-top: -0.5rem; margin-bottom: 1.5rem;">
            Deep learning transfer learning framework for fine-grained avian species classification and biodiversity monitoring.
        </p>
        """,
        unsafe_allow_html=True
    )

    col_about_l, col_about_r = st.columns([3, 2], gap="large")

    with col_about_l:
        st.markdown(
            """
            <div class="avion-card">
                <div class="avion-card-title">🌿 Project Mission & Ecological Scope</div>
                <p style="color: #E1E7EC; line-height: 1.6; font-size: 0.95rem;">
                    Bird species identification plays a critical role in biodiversity monitoring, ecological impact assessment, and wildlife conservation. 
                    Manual bird identification in the field requires specialized ornithological domain expertise and can be labor-intensive.
                </p>
                <p style="color: #E1E7EC; line-height: 1.6; font-size: 0.95rem;">
                    <b>AvionVision</b> addresses this challenge by deploying automated computer vision and deep convolutional neural networks. 
                    Trained on fine-grained image benchmarks, our model accurately classifies species from field photographs and maintains a structured SQLite observation registry for longitudinal ecological analytics.
                </p>
                <div class="avion-card-title" style="margin-top: 1.8rem;">🧠 Neural Network Architecture</div>
                <p style="color: #E1E7EC; line-height: 1.6; font-size: 0.95rem;">
                    The core classification engine uses <b>EfficientNetB0</b>, an advanced compound-scaled convolutional neural network optimized for accuracy and computational efficiency.
                </p>
                <ul style="color: #9EABB8; line-height: 1.8; font-size: 0.92rem;">
                    <li><b>Input Dimensions:</b> 224 × 224 × 3 (RGB channels)</li>
                    <li><b>Pixel Range:</b> Float32 pixel inputs (0 to 255) with internal model normalization</li>
                    <li><b>Transfer Learning Backbone:</b> Pretrained ImageNet feature extraction with fine-tuned top layers</li>
                    <li><b>Classification Head:</b> GlobalAveragePooling2D → Dropout(0.3) → Dense(20, activation='softmax')</li>
                    <li><b>Loss Function:</b> Sparse Categorical Crossentropy optimized with Adam</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_about_r:
        st.markdown(
            """
            <div class="avion-card">
                <div class="avion-card-title">📚 Dataset & Benchmark</div>
                <p style="color: #E1E7EC; font-size: 0.92rem; line-height: 1.6;">
                    The model is evaluated on the standard <b>CUB-200-2011 (Caltech-UCSD Birds-200-2011)</b> benchmark across 20 selected avian species categories:
                </p>
                <div style="max-height: 240px; overflow-y: auto; background: #13181D; border-radius: 8px; padding: 0.8rem; border: 1px solid #222B34;">
                    <ol style="margin: 0; padding-left: 1.2rem; color: #9EABB8; font-size: 0.82rem; line-height: 1.7;">
                        <li>Black-footed Albatross</li>
                        <li>Laysan Albatross</li>
                        <li>Groove-billed Ani</li>
                        <li>Red-winged Blackbird</li>
                        <li>Rusty Blackbird</li>
                        <li>Bobolink</li>
                        <li>Indigo Bunting</li>
                        <li>Eastern Towhee</li>
                        <li>Shiny Cowbird</li>
                        <li>Fish Crow</li>
                        <li>Black-billed Cuckoo</li>
                        <li>Purple Finch</li>
                        <li>Northern Flicker</li>
                        <li>Great Crested Flycatcher</li>
                        <li>Olive-sided Flycatcher</li>
                        <li>California Gull</li>
                        <li>Heermann Gull</li>
                        <li>Herring Gull</li>
                        <li>Ivory Gull</li>
                        <li>Pomarine Jaeger</li>
                    </ol>
                </div>
                <div class="avion-card-title" style="margin-top: 1.5rem;">👥 Team & Integration</div>
                <p style="color: #9EABB8; font-size: 0.88rem; line-height: 1.6;">
                    <b>Team Member 2:</b> Frontend, Dashboard & Visualizations Development.<br>
                    Fully integrated with Team Member 1's preprocessing, training pipelines, and trained model checkpoints without modifying core training scripts.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
