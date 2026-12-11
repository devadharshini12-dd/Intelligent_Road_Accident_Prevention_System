import cv2
import csv
import tempfile
from pathlib import Path

def process_video(uploaded_file, detector, sample_every=3, max_width=960):
    workdir = Path(tempfile.mkdtemp(prefix="roadguard_"))
    input_path = workdir / uploaded_file.name
    input_path.write_bytes(uploaded_file.getbuffer())

    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Could not read this video. Try an MP4 encoded with H.264.")

    scale = min(1.0, max_width / width)
    out_w, out_h = int(width * scale), int(height * scale)
    output_path = workdir / "roadguard_annotated.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (out_w, out_h))
    csv_path = workdir / "roadguard_report.csv"
    frame_idx = 0
    analyzed = 0
    high_frames = 0
    rows = []
    last_annotated = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % sample_every == 0:
            if scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated, detections, risks = detector.analyze_frame(rgb)
            last_annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            analyzed += 1
            if any(r["level"] == "HIGH" for r in risks):
                high_frames += 1
            for r in risks:
                rows.append({"frame": frame_idx, "object": r["label"],
                             "risk_level": r["level"], "reason": r["reason"]})
        if last_annotated is not None:
            writer.write(last_annotated)
        else:
            if scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h))
            writer.write(frame)

    cap.release()
    writer.release()
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=["frame", "object", "risk_level", "reason"])
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    return {
        "output_path": str(output_path), "csv_path": str(csv_path),
        "frames": analyzed, "high_risk_frames": high_frames,
        "note": "Alerts are approximate image-space heuristics, not measured collision probabilities or time-to-collision."
    }
