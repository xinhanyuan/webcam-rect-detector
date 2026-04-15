import argparse
import math
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    default_proto = repo_root / "models" / "hed_deploy.prototxt"
    default_weights = repo_root / "models" / "hed_pretrained_bsds.caffemodel"

    parser = argparse.ArgumentParser(description="Run real-time rectangle detection on a webcam feed.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index. Laptop front cameras are usually 0.")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height.")
    parser.add_argument("--min-area", type=float, default=3200.0, help="Minimum contour area in pixels.")
    parser.add_argument("--max-det", type=int, default=8, help="Maximum number of rectangles shown on screen.")
    parser.add_argument("--canny-low", type=int, default=60, help="Lower Canny threshold.")
    parser.add_argument("--canny-high", type=int, default=180, help="Upper Canny threshold.")
    parser.add_argument(
        "--rectangularity",
        type=float,
        default=0.80,
        help="Minimum contour area divided by fitted rectangle area. Higher is stricter.",
    )
    parser.add_argument("--solidity", type=float, default=0.90, help="Minimum contour solidity. Higher is stricter.")
    parser.add_argument("--approx-eps", type=float, default=0.03, help="Polygon approximation epsilon ratio.")
    parser.add_argument("--edge-backend", choices=("auto", "hed", "classic"), default="auto", help="Edge extractor backend.")
    parser.add_argument("--hed-prototxt", default=str(default_proto), help="Path to the HED deploy prototxt.")
    parser.add_argument("--hed-model", default=str(default_weights), help="Path to the HED caffemodel weights.")
    parser.add_argument("--hed-size", type=int, default=448, help="Longest side used for HED inference. Lower is faster.")
    parser.add_argument(
        "--hed-threshold",
        type=float,
        default=0.60,
        help="Binary threshold for the HED edge map in [0, 1]. Higher is stricter.",
    )
    parser.add_argument("--mirror", dest="mirror", action="store_true", help="Mirror the webcam preview horizontally.")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false", help="Disable horizontal mirroring.")
    parser.add_argument("--debug-mask", action="store_true", help="Show the binary mask instead of the annotated frame.")
    parser.set_defaults(mirror=True)
    return parser.parse_args()


def open_camera(index: int, width: int, height: int):
    import cv2

    api_preferences = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    for api in api_preferences:
        capture = cv2.VideoCapture(index, api)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return capture
        capture.release()

    raise RuntimeError(f"Could not open camera index {index}. Try --camera 1 if your front camera is mapped differently.")


def normalize_rect(rect) -> tuple[tuple[float, float], tuple[float, float], float]:
    (cx, cy), (w, h), angle = rect
    if w < h:
        w, h = h, w
        angle += 90.0
    angle = angle % 180.0
    return (cx, cy), (w, h), angle


class CropLayer:
    def __init__(self, params, blobs) -> None:
        self.x_start = 0
        self.x_end = 0
        self.y_start = 0
        self.y_end = 0

    def getMemoryShapes(self, inputs):
        input_shape, target_shape = inputs[0], inputs[1]
        batch_size, num_channels = input_shape[0], input_shape[1]
        height, width = target_shape[2], target_shape[3]
        self.y_start = (input_shape[2] - target_shape[2]) // 2
        self.x_start = (input_shape[3] - target_shape[3]) // 2
        self.y_end = self.y_start + height
        self.x_end = self.x_start + width
        return [[batch_size, num_channels, height, width]]

    def forward(self, inputs):
        return [inputs[0][:, :, self.y_start : self.y_end, self.x_start : self.x_end]]


class HedEdgeDetector:
    def __init__(self, prototxt: Path, weights: Path, input_size: int) -> None:
        import cv2

        try:
            cv2.dnn_registerLayer("Crop", CropLayer)
        except cv2.error:
            pass

        self.cv2 = cv2
        self.net = cv2.dnn.readNetFromCaffe(str(prototxt), str(weights))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.input_size = max(128, input_size)

    def detect(self, frame):
        cv2 = self.cv2
        height, width = frame.shape[:2]
        scale = min(1.0, self.input_size / max(height, width))
        resized_w = max(32, int(round(width * scale)))
        resized_h = max(32, int(round(height * scale)))
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)

        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0,
            size=(resized_w, resized_h),
            mean=(104.00698793, 116.66876762, 122.67891434),
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        edge_map = self.net.forward()[0, 0]
        edge_map = cv2.resize(edge_map, (width, height), interpolation=cv2.INTER_LINEAR)
        return (edge_map * 255.0).clip(0, 255).astype("uint8")


def build_edge_detector(args):
    prototxt = Path(args.hed_prototxt)
    weights = Path(args.hed_model)

    if args.edge_backend == "classic":
        return None, "classic"

    if prototxt.exists() and weights.exists():
        return HedEdgeDetector(prototxt, weights, args.hed_size), "hed"

    if args.edge_backend == "hed":
        raise FileNotFoundError(f"HED files not found: {prototxt} | {weights}")

    return None, "classic"


def preprocess_frame(frame, args, edge_detector=None):
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )

    if edge_detector is not None:
        learned_edges = edge_detector.detect(frame)
        learned_edges = cv2.GaussianBlur(learned_edges, (5, 5), 0)
        threshold_value = int(max(0.0, min(1.0, args.hed_threshold)) * 255.0)
        _, learned_edges = cv2.threshold(learned_edges, threshold_value, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(learned_edges, adaptive)
    else:
        edges = cv2.Canny(gray, args.canny_low, args.canny_high)
        mask = cv2.bitwise_or(edges, adaptive)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def detect_rectangles(frame, args, edge_detector=None) -> tuple[list[dict], object]:
    import cv2

    mask = preprocess_frame(frame, args, edge_detector=edge_detector)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < args.min_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        approx = cv2.approxPolyDP(contour, args.approx_eps * perimeter, True)
        if len(approx) < 4 or len(approx) > 6:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue

        rect = cv2.minAreaRect(contour)
        (cx, cy), (w, h), angle = normalize_rect(rect)
        if w <= 1 or h <= 1:
            continue

        rect_area = w * h
        if rect_area <= 0:
            continue

        rectangularity = area / rect_area
        solidity = area / hull_area
        aspect_ratio = w / max(h, 1e-6)

        if rectangularity < args.rectangularity or solidity < args.solidity:
            continue

        box = cv2.boxPoints(((cx, cy), (w, h), angle))
        detections.append(
            {
                "center": (cx, cy),
                "size": (w, h),
                "angle": angle,
                "area": area,
                "rectangularity": rectangularity,
                "solidity": solidity,
                "aspect_ratio": aspect_ratio,
                "box": box.astype(int),
            }
        )

    detections.sort(key=lambda item: item["area"], reverse=True)
    return detections[: args.max_det], mask


def draw_overlay(frame, detections: list[dict], fps: float, backend_name: str) -> None:
    import cv2

    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | rectangles: {len(detections)} | edge={backend_name}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    for index, det in enumerate(detections, start=1):
        box = det["box"]
        cx, cy = det["center"]
        w, h = det["size"]
        angle = det["angle"]

        cv2.drawContours(frame, [box], -1, (0, 255, 0), 2)
        cv2.circle(frame, (int(cx), int(cy)), 4, (0, 0, 255), -1)

        rad = math.radians(angle)
        end_point = (int(cx + math.cos(rad) * w * 0.35), int(cy + math.sin(rad) * w * 0.35))
        cv2.line(frame, (int(cx), int(cy)), end_point, (255, 0, 0), 2, cv2.LINE_AA)

        line1 = f"{index}: xy=({cx:.0f},{cy:.0f}) wh=({w:.0f},{h:.0f}) a={angle:.1f}"
        line2 = f"rect={det['rectangularity']:.2f} sol={det['solidity']:.2f}"
        text_origin = (int(cx) + 8, int(cy) - 8)

        for offset, text in enumerate((line1, line2)):
            position = (text_origin[0], text_origin[1] + offset * 20)
            cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)


def main() -> None:
    args = parse_args()

    import cv2

    edge_detector, backend_name = build_edge_detector(args)
    camera = open_camera(args.camera, args.width, args.height)
    window_name = "Rectangle Webcam Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Failed to read a frame from the webcam.")

            if args.mirror:
                frame = cv2.flip(frame, 1)

            detections, mask = detect_rectangles(frame, args, edge_detector=edge_detector)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if args.debug_mask else frame.copy()
            if not args.debug_mask:
                draw_overlay(display, detections, fps, backend_name)
            else:
                cv2.putText(
                    display,
                    f"FPS: {fps:.1f} | mask view | rectangles: {len(detections)} | edge={backend_name}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
