# Model Conversion and AIPU Compilation Guide

This document describes how to compile the ONNX models used in the Restaurant CCTV Table Monitoring pipeline into compiled artifacts (`model.json` / `.axm`) for execution on the Axelera Metis AIPU.

---

## 1. Pipeline Models

The pipeline uses three distinct models configured in [restaurant_full_pipeline.yaml](file:///c:/Users/desiy/Downloads/coe-intern-main%20%281%29/restaurant_monitoring/pipelines/restaurant_full_pipeline.yaml):
1. **YOLOv8 Detection (`yolov8n-coco-onnx`)**: Object detection model.
2. **OSNet Re-ID (`osnet-x1-0-msmt17-onnx`)**: Visual feature extraction model.
3. **YOLOv8 Pose (`yolov8npose-coco-onnx`)**: Waiter pose keypoint estimation model.

---

## 2. Compilation Flow

To run these models on the Metis AIPU hardware, they must be compiled using the **Axelera Compiler CLI (axcomp)**.

### Standard Compilation Command
Run the compiler by passing the model ONNX file, input shape, target configuration, and batch size:
```bash
axcomp -m weights/yolov8n_ultralytics_v8.1.0.onnx -s "[1, 3, 640, 640]" -c Metis -b 1 -o build/yolov8n
```

### Batch Compilation
You can compile all three models:
```bash
# Compile YOLOv8 Object Detector
axcomp -m weights/yolov8n_ultralytics_v8.1.0.onnx -s "[1,3,640,640]" -c Metis -o build/yolov8n

# Compile OSNet Re-ID
axcomp -m weights/osnet_x1_0_msmt17.onnx -s "[1,3,256,128]" -c Metis -o build/osnet

# Compile YOLOv8 Pose Estimator
axcomp -m weights/yolov8n-pose-v8.1.onnx -s "[1,3,640,640]" -c Metis -o build/yolov8pose
```

---

## 3. Quantization Requirements

The Metis AIPU executes high-performance integer math (INT8). Consequently:
- Input ONNX models must be quantized to INT8 format.
- Axelera Compiler (`axcomp`) provides a post-training quantization tool (PTQ) that requires a calibration dataset representing typical frames from the CCTV environment.

### Run Post-Training Quantization
Run quantization by providing a calibration dataset folder:
```bash
axcomp -m weights/yolov8n_ultralytics_v8.1.0.onnx \
       -s "[1,3,640,640]" \
       --quantize \
       --calib-dataset path/to/calibration_images/ \
       -c Metis \
       -o build/yolov8n_quantized
```
This process generates a optimized `model.json` file inside the build directory containing quantization scaling parameters and zero-points mapped for Metis hardware.
