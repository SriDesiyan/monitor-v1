# Restaurant CCTV Table Monitoring (Voyager SDK Edition)

This is the fully migrated Restaurant Table Monitoring project, redesigned from the ground up to follow the official Axelera Voyager SDK software architecture and conventions. 

By replacing the legacy, hardware-bound PyTorch and MediaPipe pipelines with Voyager SDK's cascading runtime pipeline, this project achieves optimal CPU/AIPU resource utilization while keeping the business logic layer isolated, modular, and 100% feature-complete.

---

## Key Highlights

- **Voyager SDK Native**: Designed from scratch using Voyager conventions with clear separation of `pipelines`, `configs`, `runtime/business`, and `apps`.
- **Pure YAML-Driven Pipeline**: Replaces custom model loading, preprocessing, and trackers with a unified `pipelines/restaurant_full_pipeline.yaml` that orchestrates:
  1. `yolov8n-coco-onnx` (Detections)
  2. `oc-sort` (Person Tracking)
  3. `osnet-x1-0-msmt17-onnx` (Re-ID visual embeddings)
  4. `yolov8npose-coco-onnx` (Waiter wrist and skeleton pose estimation)
- **Zero-Hardcoding**: Moved all configurations, confidence thresholds, FSM time parameters, table coordinates, database names, and output directories into a central `configs/app_config.yaml`.
- **Decoupled Business Logic**: Kept the core FSM lifecycle, Occupancy Engines, SQLite database logging, visual HUD renderers, and daily turnover stats 100% isolated from inference operations.
- **Hardware-Agnostic Runtime**: Supports running on pure CPU (using PyTorch/ONNX CPU backend via `pipe_type: torch`) or accelerated on Axelera Metis hardware (via `pipe_type: gst`).

---

## Folder Structure

```
restaurant_monitoring/
├── configs/                        # YAML Configurations and pre-configured table ROIs
│   ├── app_config.yaml             # Main configuration file
│   └── tables.json                 # Pre-configured table coordinates
├── pipelines/                      # Voyager pipeline configurations
│   └── restaurant_full_pipeline.yaml # Full unified pipeline definition
├── runtime/                        # Core runtime and business logic
│   ├── config_loader.py            # Global YAML configuration parser
│   └── business/                   # Modular business logic
│       ├── roi/                    # ROI coordinates and auto-clustering
│       ├── occupancy/              # Customer presence matching
│       ├── cleanliness/            # Tableware checking (ResNet50)
│       ├── fsm/                    # Table state machine
│       ├── database/               # SQL logging managers
│       └── visualization/          # HUD renderer
├── apps/                           # Application entry points
│   └── main.py                     # Main orchestrator script
├── docs/                           # Comprehensive documentation guides
└── tests/                          # Automated validation testing
```

---

## Quick Start

### 1. Run Automated Tests
Run the unit test suite to verify configuration parsing, FSM transitions, and serving gesture calculations:
```bash
python -m unittest restaurant_monitoring/tests/test_pipeline.py
```

### 2. Run the Pipeline on CPU
Execute the main application on CPU (runs ONNX model weights in PyTorch ONNX mode):
```bash
python restaurant_monitoring/apps/main.py --config restaurant_monitoring/configs/app_config.yaml
```

### 3. Run with Metis AIPU Acceleration
Deploy and run on the Axelera Metis AIPU card using GStreamer hardware acceleration:
```bash
python restaurant_monitoring/apps/main.py --config restaurant_monitoring/configs/app_config.yaml --hardware
```

---

## Reports and Outputs
Output databases, daily summaries, and annotated MP4 video feeds are automatically generated inside `restaurant_monitoring/outputs/`:
- `demo_videos/output_validation.mp4`: Annotated video feed containing polygons, FSM cards, customer timers, and waiter indicators.
- `databases/restaurant_analytics.db`: Main occupancy and FSM history logs.
- `databases/waiter_logs.db`: Order-taking event visits.
- `databases/serving_logs.db`: Confirmed food service logs.
- `reports/summary.json`: High-level summary containing total customers, waiter response times, table turnovers, and peak times.
