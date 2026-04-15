# Webcam Rectangle Detector

OpenCV-based webcam rectangle detector that combines classical contour filtering with an optional HED edge model.

## Included Files

- `webcam_rect_detect.py`: main entrypoint
- `models/hed_deploy.prototxt`: HED network definition
- `models/hed_pretrained_bsds.caffemodel`: HED pretrained weights

## Setup

```powershell
cd D:\Repositories\webcam-rect-detector
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python .\webcam_rect_detect.py --camera 0
```

Useful options:

```powershell
.\.venv\Scripts\python .\webcam_rect_detect.py --camera 0 --debug-mask
.\.venv\Scripts\python .\webcam_rect_detect.py --camera 0 --edge-backend classic
.\.venv\Scripts\python .\webcam_rect_detect.py --camera 0 --min-area 4500 --rectangularity 0.86 --solidity 0.94 --hed-threshold 0.68
```

## Notes

- Output is a rotated rectangle, not a quadrilateral.
- `width` and `height` are pixel-space sizes.
- HED is CPU-only in this script.
- The HED model files were downloaded from OpenCV/HED public sources and copied into this repo for standalone use.
