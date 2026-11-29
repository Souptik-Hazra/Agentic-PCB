import cv2
import numpy as np

# High-contrast RGB colors designed to stand out clearly on green/dark PCB backgrounds
COLORS_RGB = [
    (255, 56, 56),    # 1: Missing_hole - Bright Red
    (255, 215, 0),    # 2: Mouse_bite - Bright Gold/Yellow (avoids green-on-green)
    (0, 229, 255),    # 3: Open_circuit - Electric Cyan
    (255, 140, 0),    # 4: Short - Vivid Orange
    (255, 64, 255),   # 5: Spur - Bright Magenta
    (255, 105, 180),  # 6: Spurious_copper - Hot Pink
]


def _text_color_for_bg(rgb):
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (15, 15, 15) if luminance > 150 else (255, 255, 255)


def draw_predictions(image_rgb, detections):
    if image_rgb is None or image_rgb.ndim != 3:
        raise ValueError("Invalid RGB image.")

    canvas = np.array(image_rgb, dtype=np.uint8, copy=True)
    if not detections:
        return canvas

    height, width = canvas.shape[:2]
    scale = max(width, height) / 1000.0
    box_thickness = max(2, int(round(1.5 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, 0.48 * scale)
    font_thickness = max(1, int(round(1.0 * scale)))
    pad = max(4, int(round(4.0 * scale)))
    border_thickness = max(1, int(round(0.6 * scale)))

    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        color = COLORS_RGB[(int(d["class_id"]) - 1) % len(COLORS_RGB)]
        label = f"{d['class_name']} {d['confidence'] * 100:.0f}%"

        # Draw bounding box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

        # Measure label text and draw high-contrast filled pill
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        pill_w = text_w + 2 * pad
        pill_h = text_h + baseline + 2 * pad

        # Place above the box if space permits; otherwise place below
        pill_y1 = y1 - pill_h
        if pill_y1 < 0:
            pill_y1 = min(height - pill_h, y2)
        pill_y2 = pill_y1 + pill_h

        pill_x1 = max(0, min(width - pill_w, x1))
        pill_x2 = min(width, pill_x1 + pill_w)

        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, thickness=-1)
        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (0, 0, 0), thickness=border_thickness)
        text_color = _text_color_for_bg(color)
        text_org = (pill_x1 + pad, pill_y2 - pad - baseline // 2)
        cv2.putText(canvas, label, text_org, font, font_scale, text_color, font_thickness, cv2.LINE_AA)

    return canvas
