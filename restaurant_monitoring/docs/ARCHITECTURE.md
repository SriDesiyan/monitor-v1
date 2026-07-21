# System Architecture and Data Flow

This document details the architecture and data processing pipeline of the Restaurant CCTV Table Monitoring application using the Axelera Voyager SDK.

---

## Processing Data Flow Diagram

The diagram below details the chronological processing stages for each video frame:

```mermaid
graph TD
    A[CCTV Video Input] --> B[Voyager Dataset Loader]
    B --> C[Transforms / Preprocessing]
    C --> D[Voyager Runtime Inference]
    D --> E[YOLO Object Decoder]
    E --> F[Person Tracker Node]
    
    F --> G[Re-ID Cascade Task]
    F --> H[YOLO Pose Cascade Task]
    
    G --> I[Stitched Visual Embeddings]
    H --> J[COCO Body Keypoint Skeletons]
    
    I & J --> K[Restaurant Business Layer]
    K --> L[Occupancy Engine]
    L --> M[Cleanliness Engine]
    M --> N[Table Finite State Machine]
    
    N --> O[Serving & Order-Taking Detector]
    O --> P[SQL Analytics Database]
    P --> Q[Daily Turnover summary.json]
    P --> R[CSV Reports Export]
    
    K --> S[Overlay HUD Renderer]
    S --> T[Annotated Output Video]
```

---

## Detailed Block Descriptions

### 1. Data Ingestion & Preprocessing
- **Voyager Dataset Loader**: Handles GStreamer video sources or files asynchronously, feeding raw frame buffers into the preprocessing queue.
- **Transforms**: Performs target frame letterboxing (640x640) for YOLO, transposes dimensions to NCHW layouts, and converts BGR channels to RGB.

### 2. Multi-Task Cascading Inference (Voyager Runtime)
- **Object Decoder (`detections`)**: Runs YOLOv8 object detection to locate people and dining accessories (glasses, bowls, cups, plates) in the full frame.
- **Person Tracker (`pedestrian_tracker`)**: Filters out person classes and tracks them over frames using the native classical CV tracking (`oc-sort`) block.
- **Re-ID Cascade (`reid`)**: Extracts person crops and forwards them to the Re-ID network (`osnet-x1-0-msmt17-onnx`) to compute a visual feature representation vector.
- **Pose Cascade (`pose`)**: Crops waiter bboxes and performs skeleton/joint estimation using `yolov8npose-coco-onnx`, returning COCO body landmarks.

### 3. Isolated Business Logic Layer
- **Occupancy Engine**: Uses bottom-center bounding box points and table polygon geometry to verify presence. Implements temporal voting to prevent count flickers.
- **Cleanliness Engine**: Runs a tableware classification model (ResNet50) on table ROI bounds to check if plates/dishware are left behind.
- **Table Finite State Machine**: Enforces a strict linear table lifecycle. Tracks customer sitting time, food waiting time, and dining duration.
- **Serving & Order-Taking Detector**: Computes distances between waiter wrist joint coordinates and table centroids, and checks proximity to food boxes to trigger servings and order confirmations.

### 4. Persistence and HUD Output
- **SQL Database Logging**: Logs FSM states, service metrics, and occupancy details to independent SQLAlchemy engines.
- **HUD Renderer**: Blends visual transparency overlays, draw skeletons, FSM table status cards, and frame metrics on BGR images.
- **Reporting Engine**: Exports active tables data to daily summary JSON reports and CSV files at video completion.
