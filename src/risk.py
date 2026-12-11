class RiskEstimator:
    """
    Transparent image-space proximity heuristic.
    It does NOT calculate true TTC because monocular video lacks reliable
    distance, camera calibration, ego-motion and object tracking.
    """
    def evaluate(self, detections, frame_width, frame_height):
        risks = []
        frame_area = max(1, frame_width * frame_height)
        for index, item in enumerate(detections):
            x, y = item["center"]
            area_ratio = item["area"] / frame_area
            # Objects near the lower/central image region and occupying more
            # pixels are treated as visually closer for a rough demo warning.
            central = 0.22 * frame_width < x < 0.78 * frame_width
            lower = y > 0.48 * frame_height
            large = area_ratio > 0.055
            medium = area_ratio > 0.022
            if central and lower and large:
                level, reason = "HIGH", "large object near the central lower viewing area"
            elif (central and lower and medium) or (lower and large):
                level, reason = "MEDIUM", "object appears relatively close in the image"
            else:
                level, reason = "LOW", "no strong image-space proximity indicator"
            risks.append({
                "object_index": index, "label": item["label"],
                "level": level, "reason": reason
            })
        return risks
