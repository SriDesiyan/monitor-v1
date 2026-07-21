# Deployment and Execution Guide

This document describes how to deploy, configure, and execute the Restaurant CCTV Table Monitoring application in a production environment.

---

## 1. System Requirements

### Software
- **Operating System**: Linux (Ubuntu 20.04/22.04 LTS recommended) or Windows.
- **Python Version**: Python 3.10 or higher.
- **Voyager SDK**: Installed and activated.
- **GStreamer**: 1.18 or higher (required for Metis AIPU acceleration).

### Hardware
- **CPU Mode**: Standard x86 or ARM CPU (ONNX runs via PyTorch ONNX Runtime).
- **AIPU Mode**: Axelera Metis AIPU PCIe card or M.2 module (for hardware acceleration).

---

## 2. Environment Setup

Activate your Voyager virtual environment and install the required dependencies:
```bash
# Activate virtual environment
source venv/bin/activate

# Install required packages (from requirements.application.txt)
pip install -r requirements.application.txt
```

---

## 3. Configuration Setup

The application settings are fully customized inside [app_config.yaml](file:///c:/Users/desiy/Downloads/coe-intern-main%20%281%29/restaurant_monitoring/configs/app_config.yaml).

Important configurations to review:
- **`video.path`**: Path to input video stream or file.
- **`tables.config_path`**: Path to ROI table definitions (`tables.json`).
- **`database.analytics_db`**: Target path to write SQLite database.

---

## 4. Run Modes

### CPU Mode (Development / Testing)
To execute on CPU using ONNX models running via PyTorch ONNX runtime:
```bash
python restaurant_monitoring/apps/main.py --config restaurant_monitoring/configs/app_config.yaml
```

### Metis AIPU Mode (Accelerated Production)
To deploy and execute on the Metis AIPU card using GStreamer pipeline hardware acceleration:
```bash
python restaurant_monitoring/apps/main.py --config restaurant_monitoring/configs/app_config.yaml --hardware
```

---

## 5. Post-Process Reporting
At pipeline completion, databases and metrics are exported:
- **Daily JSON Summary**: Located at `restaurant_monitoring/outputs/reports/summary.json`.
- **Database CSV Logs**: Located at `restaurant_monitoring/outputs/reports/` (e.g. `occupancy_log.csv`, `serving_events.csv`, `waiter_metrics.csv`).
- **Annotated HUD Video Feed**: Saved to `restaurant_monitoring/outputs/demo_videos/output_validation.mp4`.
