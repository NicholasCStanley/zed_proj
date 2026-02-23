#!/bin/bash
set -e

echo "======================================"
echo "  Projection Mapping System Setup"
echo "======================================"

# Fix NumPy/OpenCV incompatibility
echo "[1/4] Fixing NumPy compatibility..."
pip3 uninstall -y numpy 2>/dev/null || true
pip3 install "numpy==1.26.4"

# Verify OpenCV works
python3 -c "import cv2; print('OpenCV:', cv2.__version__)" || {
    echo "Error: OpenCV still broken after NumPy fix"
    exit 1
}

echo "[2/4] Installing Python dependencies..."
pip3 install glfw Pillow imageio

echo "[3/4] Verifying installations..."
python3 -c "import glfw; print('GLFW OK')"
python3 -c "import pyzed.sl as sl; print('ZED SDK:', sl.Camera.get_sdk_version())"
python3 -c "import OpenGL; print('PyOpenGL:', OpenGL.__version__)"
python3 -c "import cv2; print('OpenCV:', cv2.__version__)"
python3 -c "import numpy; print('NumPy:', numpy.__version__)"

echo "[4/4] Checking hardware..."
python3 -c "
import pyzed.sl as sl
cam = sl.Camera()
init = sl.InitParameters()
status = cam.open(init)
if status == sl.ERROR_CODE.SUCCESS:
    print('ZED camera: Connected')
    cam.close()
else:
    print('ZED camera: NOT DETECTED (status:', status, ')')
" || echo "Warning: Could not verify ZED camera"

xrandr --query 2>/dev/null | grep -E "connected" || echo "Warning: Could not query displays"

echo ""
echo "======================================"
echo "  Setup Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Connect projector to secondary display port"
echo "2. Run calibration: python3 -m calibration.graycode_capture"
echo "3. Generate LUT:    python3 -m calibration.lut_generator"
echo "4. Run system:      python3 main.py"
