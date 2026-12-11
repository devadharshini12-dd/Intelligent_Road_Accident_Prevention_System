from ultralytics import YOLO
import cv2
import numpy as np
from .risk import RiskEstimator

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}
VULNERABLE_CLASSES = {"person", "bicycle", "motorcycle"}
RELEVANT_CLASSES = VEHICLE_CLASSES | {"person"}

class RoadSafetyDetector:
    def __init__(self, model_name="yolo11n.pt", confidence=0.35):
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.risk_estimator = RiskEstimator()

    def analyze_frame(self, frame_rgb):
        frame = cv2.cvtColor(frame_rgb.copy(), cv2.COLOR_RGB2BGR)
        result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = self.model.names.get(cls_id, str(cls_id))
            if label not in RELEVANT_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            detections.append({
                "label": label, "confidence": conf,
                "box": [x1, y1, x2, y2],
                "center": [(x1+x2)//2, (y1+y2)//2],
                "area": max(0, x2-x1) * max(0, y2-y1)
            })

        risks = self.risk_estimator.evaluate(detections, frame.shape[1], frame.shape[0])
        for d in detections:
            x1, y1, x2, y2 = d["box"]
            risk = next((r for r in risks if r["object_index"] == detections.index(d)), None)
            color = (0, 0, 255) if risk and risk["level"] == "HIGH" else (0, 165, 255) if risk and risk["level"] == "MEDIUM" else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f'{d["label"]} {d["confidence"]:.2f}', (x1, max(20, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for risk in risks:
            if risk["level"] in {"HIGH", "MEDIUM"}:
                cv2.putText(frame, f'{risk["level"]} RISK: {risk["label"]}',
                            (15, 35 + 30 * risks.index(risk)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255) if risk["level"] == "HIGH" else (0, 165, 255), 2)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), detections, risks
