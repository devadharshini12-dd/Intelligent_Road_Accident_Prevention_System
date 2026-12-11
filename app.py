import streamlit as st
from src.detector import RoadSafetyDetector
from src.video_utils import process_video

st.set_page_config(page_title="RoadGuard AI", page_icon="🚦", layout="wide")
st.title("🚦 RoadGuard AI")
st.caption("AI-assisted road-scene detection and collision-risk alerts")

st.warning(
    "Prototype only: this application is for demonstrations and research. "
    "It is not a certified driver-assistance or safety system. Never use it "
    "as a substitute for attentive driving or validated vehicle safety equipment."
)

@st.cache_resource
def load_detector():
    return RoadSafetyDetector(
        model_name=st.session_state.get("model_name", "yolo11n.pt"),
        confidence=float(st.session_state.get("confidence", 0.35)),
    )

with st.sidebar:
    st.header("Detection settings")
    st.selectbox("YOLO model", ["yolo11n.pt", "yolo11s.pt"], key="model_name",
                 help="The small model is faster; the nano model is a good starting point.")
    st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05, key="confidence")
    st.markdown("---")
    st.write("**Risk heuristic**")
    st.caption("Uses object position, apparent size and change across sampled frames. It is an approximate visual warning, not a physical time-to-collision measurement.")

tab_image, tab_video = st.tabs(["Image analysis", "Video analysis"])

with tab_image:
    uploaded_image = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"], key="image")
    if uploaded_image:
        from PIL import Image
        import numpy as np
        image = Image.open(uploaded_image).convert("RGB")
        detector = load_detector()
        result_image, detections, risks = detector.analyze_frame(np.array(image))
        left, right = st.columns([1.5, 1])
        with left:
            st.image(result_image, caption="Detected road users and risk overlays", use_container_width=True)
        with right:
            st.subheader("Detection summary")
            st.metric("Objects detected", len(detections))
            if risks:
                for risk in risks:
                    color = "🔴" if risk["level"] == "HIGH" else "🟠" if risk["level"] == "MEDIUM" else "🟢"
                    st.write(f"{color} **{risk['level']}** — {risk['label']}: {risk['reason']}")
            else:
                st.success("No close-proximity warning generated for this image.")
            if detections:
                st.dataframe(
                    [{"Object": d["label"], "Confidence": round(d["confidence"], 2),
                      "Box": str(d["box"])} for d in detections],
                    use_container_width=True, hide_index=True
                )

with tab_video:
    uploaded_video = st.file_uploader("Upload a road video", type=["mp4", "avi", "mov", "mkv"], key="video")
    st.caption("Video processing is performed locally by the Streamlit app. Longer videos take more time.")
    if uploaded_video and st.button("Analyze video", type="primary"):
        with st.spinner("Analyzing video…"):
            detector = load_detector()
            summary = process_video(uploaded_video, detector)
        st.success("Video analysis completed.")
        st.video(summary["output_path"])
        st.metric("Frames analyzed", summary["frames"])
        st.metric("Frames with high-risk heuristic alerts", summary["high_risk_frames"])
        st.info(summary["note"])
        with open(summary["csv_path"], "rb") as f:
            st.download_button("Download detection report (CSV)", f, file_name="roadguard_report.csv", mime="text/csv")
