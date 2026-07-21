# Migration Document: Transition to Axelera Voyager SDK

This document describes the design steps, code updates, and architectural changes implemented during the migration of the Restaurant CCTV Table Monitoring project to the native Voyager SDK.

---

## 1. Unified Inference Orchestration

### Legacy Implementation
The old pipeline manually ran individual models in Python:
- YOLOv8 (using Ultralytics wrapper) for person and tableware detection.
- ByteTrack / BoT-SORT trackers via the Ultralytics tracker module.
- OSNet for Re-ID using a custom PyTorch class implementation (`osnet.py`).
- MediaPipe Vision library tasks (separate Python runtimes) for hand landmarking and pose landmarking on waiter crops.

### Voyager Implementation
All inference layers are consolidated into a single configuration file: [restaurant_full_pipeline.yaml](file:///c:/Users/desiy/Downloads/coe-intern-main%20%281%29/restaurant_monitoring/pipelines/restaurant_full_pipeline.yaml).
- Uses `create_inference_stream` to compile the pipeline.
- Preprocessing (letterbox, transpositions, scaling) is handled via YAML transforms.
- Postprocessing (YOLO boxes, keypoints, Re-ID embedding vectors) uses native Voyager decoders: `DecodeYolo`, `DecodeYoloPose`, `DecodeEmbeddings`.
- Person tracking is done natively in GStreamer/Torch via Voyager's `oc_sort` operator.

---

## 2. Re-ID and Waiter Pose Cascade

### Legacy Implementation
The old pipeline did manual crop-based image slicing for Re-ID visual similarity extraction and waiter pose estimation:
1. Cropped the bounding box of a tracked person out of the frame in NumPy.
2. Formatted it as a PIL image.
3. Preprocessed it using torchvision transforms on a device (CPU/CUDA).
4. Ran PyTorch forward passes manually.

### Voyager Implementation
Voyager uses native cascade subtasks:
- Crop inputs are configured in the YAML pipeline by setting `source: roi` and pointing to the parent node `where: pedestrian_tracker`.
- Voyager runtime extracts the regions of interest, resizes them, runs inference, and links the subtask outputs to the parent object's metadata.
- Visually, Re-ID embeddings are queryable directly: `reid_meta = tracked_obj.get_object_meta("reid")`.
- Skeletons and wrist coordinates are queryable via: `pose_meta = tracked_obj.get_object_meta("pose")`.

---

## 3. Separation of Business Logic

### Legacy Implementation
The old orchestrator was a monolithic script mixing hardware backends, PyTorch device definitions, MediaPipe thread handlers, and SQL transactions in a single frame processing loop.

### Voyager Implementation
The business logic modules are decoupled and structured under `runtime/business/`:
- **`roi`**: Controls static coordinates (`tables.json`) and dynamic table learning (`dwell_cluster.py`, `auto_roi.py`).
- **`occupancy`**: Matches centroids against table bounds (`occupancy_engine.py`).
- **`cleanliness`**: Updates dirty tables cycles using CPU-isolated ResNet50 classification (`cleanliness_engine.py`, `plate_detector.py`).
- **`fsm`**: Regulates table lifecycles and business timers (`table_fsm.py`).
- **`database`**: Logs analytics metrics (`db.py`, `database_manager.py`, `serving_event_logger.py`).
- **`visualization`**: Draws statistics overlays (`renderer.py`).

These modules only consume post-processed detection data, rendering them hardware-independent.

---

## 4. Configuration Management

### Legacy Implementation
Hyperparameters, state machine timeouts, database paths, and output folder structures were hardcoded inside Python script headers and the `fsm_config.py` file.

### Voyager Implementation
Configurations are unified inside [app_config.yaml](file:///c:/Users/desiy/Downloads/coe-intern-main%20%281%29/restaurant_monitoring/configs/app_config.yaml) and loaded at runtime by a centralized config loader helper [config_loader.py](file:///c:/Users/desiy/Downloads/coe-intern-main%20%281%29/restaurant_monitoring/runtime/config_loader.py). This allows changing confidence levels, time constraints, and outputs without touching code.
