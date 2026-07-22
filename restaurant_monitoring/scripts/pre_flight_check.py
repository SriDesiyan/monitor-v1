#!/usr/bin/env python3
"""
pre_flight_check.py — Restaurant Table Monitoring Pre-Flight Validation

Runs BEFORE the full application to validate every module, import, config,
model, and runtime dependency WITHOUT launching the Voyager InferenceStream.

Run this first, fix any errors, then run the full validation.

Usage:
    cd ~/monitor-v1/restaurant_monitoring
    python3 scripts/pre_flight_check.py
"""
import sys
import os
import traceback
from pathlib import Path

# ── Path Setup ──────────────────────────────────────────────────────────────
project_root = Path(__file__).parent.parent.resolve()
repo_root = project_root.parent
sys.path.insert(0, str(project_root))

# Add Voyager SDK paths
voyager_sdk = Path(os.environ.get("AXELERA_FRAMEWORK", "/home/ubuntu/voyager-sdk"))
if voyager_sdk.exists():
    sys.path.insert(0, str(voyager_sdk))

# ── Reporting Helpers ────────────────────────────────────────────────────────
PASS_COUNT = 0
FAIL_COUNT = 0
FAILURES = []

def PASS(msg):
    global PASS_COUNT
    PASS_COUNT += 1
    print(f"  ✓  {msg}")

def FAIL(msg, detail=""):
    global FAIL_COUNT
    FAIL_COUNT += 1
    FAILURES.append(msg)
    print(f"  ✗  {msg}")
    if detail:
        for line in detail.strip().split("\n"):
            print(f"       {line}")

def SECTION(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")

# ============================================================================
# 1. Directory Structure
# ============================================================================
SECTION("1. Repository Structure Check")

REQUIRED_DIRS = [
    project_root / "apps",
    project_root / "pipelines",
    project_root / "configs",
    project_root / "database",
    project_root / "runtime",
    project_root / "restaurant",
    project_root / "analytics",
    project_root / "renderer",
    project_root / "models",
]
for d in REQUIRED_DIRS:
    if d.exists():
        PASS(f"Directory: {d.name}/")
    else:
        FAIL(f"Missing directory: {d}")

REQUIRED_FILES = [
    project_root / "apps" / "main.py",
    project_root / "pipelines" / "restaurant_full_pipeline.yaml",
    project_root / "configs" / "app_config.yaml",
    project_root / "configs" / "tables.json",
    project_root / "models" / "yolov8s.toml",
]
for f in REQUIRED_FILES:
    if f.exists():
        size = f.stat().st_size
        PASS(f"File: {f.name} ({size:,} bytes)")
    else:
        FAIL(f"Missing file: {f}")

# ============================================================================
# 2. Video File
# ============================================================================
SECTION("2. Input Video File")

# Try to locate Hotet_Test_A.mp4
video_candidates = list(repo_root.rglob("Hotet_Test_A.mp4"))
if video_candidates:
    video_path = video_candidates[0]
    size_mb = video_path.stat().st_size / (1024 * 1024)
    PASS(f"Video: {video_path} ({size_mb:.1f} MB)")
else:
    FAIL("Hotet_Test_A.mp4 not found anywhere under repository root")

# ============================================================================
# 3. Python Packages
# ============================================================================
SECTION("3. Python Package Imports")

PACKAGES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "torch": "torch",
    "yaml": "PyYAML",
    "sqlalchemy": "sqlalchemy",
    "psutil": "psutil",
    "sklearn": "scikit-learn",
    "PIL": "Pillow",
    "onnxruntime": "onnxruntime",
}

for module, pkg_name in PACKAGES.items():
    try:
        mod = __import__(module)
        version = getattr(mod, "__version__", "?")
        PASS(f"import {module}  ({pkg_name} {version})")
    except ImportError as e:
        FAIL(f"import {module}  FAILED — install with: pip install {pkg_name}", str(e))

# ============================================================================
# 4. Voyager SDK
# ============================================================================
SECTION("4. Voyager SDK")

try:
    from axelera.app import create_inference_stream
    PASS("from axelera.app import create_inference_stream")
except ImportError as e:
    FAIL("axelera.app not importable", str(e))
    FAIL("Cannot continue SDK validation", "Add SDK to PYTHONPATH or activate the SDK venv")

try:
    from axelera.app import stream as ax_stream
    PASS("axelera.app.stream accessible")
except ImportError as e:
    FAIL("axelera.app.stream not accessible", str(e))

# ============================================================================
# 5. Project Module Imports
# ============================================================================
SECTION("5. Project Module Imports")

MODULES = [
    ("runtime.config_loader", "CONFIG"),
    ("analytics.roi_config", "assign_to_table"),
    ("analytics.table_manager", "TableManager"),
    ("restaurant.session_manager", "SessionManager"),
    ("restaurant.occupancy_engine", "OccupancyEngine"),
    ("restaurant.cleanliness_engine", "CleanlinessEngine"),
    ("restaurant.table_fsm", "TableFSMManager"),
    ("renderer.renderer", "Renderer"),
    ("database.database_manager", "DatabaseManager"),
    ("restaurant.serving_detector", "detect_waiter_serving"),
]

for module_path, attr in MODULES:
    try:
        mod = __import__(module_path, fromlist=[attr])
        obj = getattr(mod, attr, None)
        if obj is not None:
            PASS(f"from {module_path} import {attr}")
        else:
            FAIL(f"from {module_path} import {attr} — attribute not found!")
    except Exception as e:
        FAIL(f"from {module_path} import {attr}", traceback.format_exc()[-300:])

# ============================================================================
# 6. Config Loading
# ============================================================================
SECTION("6. Configuration Loading")

try:
    from runtime.config_loader import load_config, CONFIG
    cfg = load_config(project_root / "configs" / "app_config.yaml")
    PASS("load_config() returned successfully")
    
    REQUIRED_KEYS = ["video", "tables", "database", "reports", "tracker", "reid"]
    for key in REQUIRED_KEYS:
        if key in cfg:
            PASS(f"Config key: {key}")
        else:
            FAIL(f"Missing config key: {key}")
    
    video_path = Path(cfg["video"]["path"]).resolve()
    if video_path.exists():
        PASS(f"video.path resolves: {video_path}")
    else:
        FAIL(f"video.path does not exist: {video_path}")
    
    tables_config = Path(cfg["tables"]["config_path"]).resolve()
    if tables_config.exists():
        PASS(f"tables.config_path resolves: {tables_config}")
    else:
        FAIL(f"tables.config_path does not exist: {tables_config}")

except Exception as e:
    FAIL("load_config() raised an exception", traceback.format_exc()[-500:])

# ============================================================================
# 7. YAML Pipeline Validation
# ============================================================================
SECTION("7. Pipeline YAML Validation")

try:
    import yaml
    
    pipeline_files = [
        project_root / "pipelines" / "restaurant_full_pipeline.yaml",
        project_root / "pipelines" / "restaurant_tracking.yaml",
        project_root / "pipelines" / "restaurant_pose.yaml",
        project_root / "pipelines" / "restaurant_detection.yaml",
    ]
    
    for pf in pipeline_files:
        if not pf.exists():
            FAIL(f"Pipeline file not found: {pf}")
            continue
        try:
            with open(pf) as f:
                data = yaml.safe_load(f)
            PASS(f"YAML valid: {pf.name}")
        except yaml.YAMLError as e:
            FAIL(f"YAML parse error: {pf.name}", str(e))
    
    # Validate full pipeline YAML for required content
    full_pipeline = project_root / "pipelines" / "restaurant_full_pipeline.yaml"
    if full_pipeline.exists():
        with open(full_pipeline) as f:
            pipeline_data = yaml.safe_load(f)
        
        models = pipeline_data.get("models", {})
        required_models = [
            "yolov8n-coco-onnx",
            "osnet-x1-0-msmt17-onnx",
            "yolov8npose-coco-onnx",
            "oc_sort",
        ]
        for model_name in required_models:
            if model_name in models:
                model_cfg = models[model_name]
                aipu_cores = model_cfg.get("aipu_cores")
                extra_kwargs = model_cfg.get("extra_kwargs", {})
                has_aipu = aipu_cores is not None or (extra_kwargs and extra_kwargs.get("aipu_cores") is not None)
                is_classical = model_cfg.get("model_type") == "CLASSICAL_CV"
                
                if is_classical or has_aipu:
                    PASS(f"Model '{model_name}' defined with proper aipu_cores")
                else:
                    FAIL(f"Model '{model_name}' missing aipu_cores allocation!")
            else:
                FAIL(f"Model '{model_name}' NOT defined in pipeline YAML")
        
        operators = pipeline_data.get("operators", {})
        required_ops = ["decodeyolo", "decodeyolopose", "decodeembeddings"]
        for op in required_ops:
            if op in operators:
                PASS(f"Operator defined: {op}")
            else:
                FAIL(f"Missing operator: {op} — add to the 'operators:' section in restaurant_full_pipeline.yaml")

except Exception as e:
    FAIL("YAML validation error", traceback.format_exc())

# ============================================================================
# 8. Database Setup
# ============================================================================
SECTION("8. Database Initialization Test")

try:
    from runtime.config_loader import CONFIG
    db_path = Path(CONFIG.get("database", {}).get("analytics_db", "test.db"))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    from database.database_manager import DatabaseManager
    db = DatabaseManager()
    db.initialize_db()
    PASS("DatabaseManager.initialize_db() — tables created successfully")
    
    # Verify tables exist
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    c.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in c.fetchall()]
    conn.close()
    PASS(f"DB tables: {', '.join(tables)}")
    
except Exception as e:
    FAIL("Database initialization failed", traceback.format_exc()[-500:])

# ============================================================================
# 9. Table Manager
# ============================================================================
SECTION("9. Table Manager Initialization")

try:
    from analytics.table_manager import TableManager
    tables_cfg_path = Path(CONFIG["tables"]["config_path"])
    video_path = Path(CONFIG["video"]["path"])
    
    tmgr = TableManager(
        config_path=tables_cfg_path,
        video_path=video_path,
        calibrate_frame=0,
        enable_auto_detect=False,
        enable_dwell_learning=False,
        refresh_interval_sec=300.0,
    )
    tables = tmgr.get_tables()
    table_ids = tmgr.get_table_ids()
    
    if tables:
        PASS(f"TableManager loaded {len(tables)} table ROIs: {table_ids}")
    else:
        FAIL("TableManager returned 0 tables — check configs/tables.json")

except Exception as e:
    FAIL("TableManager initialization failed", traceback.format_exc()[-500:])

# ============================================================================
# 10. SDK Network Registration
# ============================================================================
SECTION("10. SDK Network Registration (deploy.py compatibility)")

try:
    import shutil
    sdk_root = voyager_sdk
    sdk_models_dir = sdk_root / "ax_models" / "restaurant"
    sdk_models_dir.mkdir(parents=True, exist_ok=True)
    
    src_yaml = project_root / "pipelines" / "restaurant_full_pipeline.yaml"
    dst_yaml = sdk_models_dir / "restaurant_full_pipeline.yaml"
    
    if src_yaml.exists():
        shutil.copy(src_yaml, dst_yaml)
        PASS(f"Pipeline YAML registered at: {dst_yaml}")
    else:
        FAIL("Source pipeline YAML not found")
    
    src_toml = project_root / "models" / "yolov8s.toml"
    if src_toml.exists():
        shutil.copy(src_toml, sdk_models_dir / "yolov8s.toml")
        shutil.copy(src_toml, project_root / "pipelines" / "yolov8s.toml")
        PASS("yolov8s.toml registered in SDK and pipelines/")
    else:
        FAIL("yolov8s.toml not found in models/")

except Exception as e:
    FAIL("SDK network registration failed", traceback.format_exc()[-500:])

# ============================================================================
# FINAL REPORT
# ============================================================================
print("\n" + "═"*60)
print("  PRE-FLIGHT VALIDATION REPORT")
print("═"*60)
print(f"  PASSED : {PASS_COUNT}")
print(f"  FAILED : {FAIL_COUNT}")

if FAIL_COUNT == 0:
    print("\n  ✓ ALL CHECKS PASSED — System is ready to launch")
    print("\n  Run the application now:")
    print("    cd ~/monitor-v1/restaurant_monitoring")
    print("    python3 apps/main.py --config configs/app_config.yaml")
    print("")
    sys.exit(0)
else:
    print(f"\n  ✗ {FAIL_COUNT} FAILURES — Fix the issues above before running the application")
    print("\n  Failed checks:")
    for f in FAILURES:
        print(f"    - {f}")
    print("")
    sys.exit(1)
