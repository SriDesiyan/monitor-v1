#!/bin/bash
# =============================================================================
# Restaurant Table Monitoring — Full Production Validation Script
# Target: Rockchip RK3588 + Axelera Metis / CPU Fallback
# =============================================================================
# Usage:
#   CPU mode:      bash validate_deployment.sh
#   Hardware mode: bash validate_deployment.sh --hardware
# =============================================================================

set -euo pipefail

# ── Colours ──────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

PASS() { echo -e "${GREEN}✓ $1${NC}"; }
FAIL() { echo -e "${RED}✗ $1${NC}"; }
INFO() { echo -e "${YELLOW}► $1${NC}"; }

# ── Configuration ─────────────────────────────────────────────────────────────
HARDWARE_MODE=false
if [[ "${1:-}" == "--hardware" ]]; then
    HARDWARE_MODE=true
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"

VOYAGER_SDK_ROOT="${AXELERA_FRAMEWORK:-/home/ubuntu/voyager-sdk}"
VENV_PATH="${VOYAGER_SDK_ROOT}/venv"
VIDEO_PATH="${REPO_ROOT}/coe-intern-main/Hotet_Test_A.mp4"
OUTPUT_VIDEO="${PROJECT_ROOT}/outputs/demo_videos/output_validation.mp4"
SUMMARY_JSON="${PROJECT_ROOT}/outputs/reports/summary.json"
DB_ANALYTICS="${PROJECT_ROOT}/outputs/databases/restaurant_analytics.db"
DB_WAITER="${PROJECT_ROOT}/outputs/databases/waiter_logs.db"
DB_SERVING="${PROJECT_ROOT}/outputs/databases/serving_logs.db"

echo ""
echo "================================================================"
echo "  RESTAURANT TABLE MONITORING — PRODUCTION VALIDATION SUITE"
echo "================================================================"
INFO "Project Root   : $PROJECT_ROOT"
INFO "SDK Root       : $VOYAGER_SDK_ROOT"
INFO "Video Source   : $VIDEO_PATH"
INFO "Hardware Mode  : $HARDWARE_MODE"
echo ""

# =============================================================================
# STEP 1: Check repository structure
# =============================================================================
echo "─── Step 1: Repository Structure ────────────────────────────────"
REQUIRED_DIRS=(
    "$PROJECT_ROOT/apps"
    "$PROJECT_ROOT/pipelines"
    "$PROJECT_ROOT/configs"
    "$PROJECT_ROOT/database"
    "$PROJECT_ROOT/runtime"
    "$PROJECT_ROOT/restaurant"
    "$PROJECT_ROOT/analytics"
    "$PROJECT_ROOT/renderer"
    "$PROJECT_ROOT/models"
)
for d in "${REQUIRED_DIRS[@]}"; do
    if [ -d "$d" ]; then PASS "Directory exists: $(basename $d)/"; else FAIL "Missing directory: $d"; exit 1; fi
done

REQUIRED_FILES=(
    "$PROJECT_ROOT/apps/main.py"
    "$PROJECT_ROOT/pipelines/restaurant_full_pipeline.yaml"
    "$PROJECT_ROOT/configs/app_config.yaml"
    "$PROJECT_ROOT/configs/tables.json"
    "$PROJECT_ROOT/models/yolov8s.toml"
    "$PROJECT_ROOT/requirements.application.txt"
)
for f in "${REQUIRED_FILES[@]}"; do
    if [ -f "$f" ]; then PASS "File exists: $(basename $f)"; else FAIL "Missing file: $f"; exit 1; fi
done

# =============================================================================
# STEP 2: Check video file
# =============================================================================
echo ""
echo "─── Step 2: Input Video ─────────────────────────────────────────"
if [ -f "$VIDEO_PATH" ]; then
    SIZE_MB=$(du -m "$VIDEO_PATH" | awk '{print $1}')
    PASS "Video found: $VIDEO_PATH ($SIZE_MB MB)"
else
    FAIL "Video not found: $VIDEO_PATH"
    # Try to find it
    ALT_VIDEO=$(find "$REPO_ROOT" -name "Hotet_Test_A.mp4" 2>/dev/null | head -1)
    if [ -n "$ALT_VIDEO" ]; then
        INFO "Found video at alternate path: $ALT_VIDEO"
        INFO "Updating app_config.yaml video path..."
        sed -i "s|path:.*Hotet_Test_A.mp4|path: \"$ALT_VIDEO\"|g" "$PROJECT_ROOT/configs/app_config.yaml"
        PASS "Updated video path in app_config.yaml to: $ALT_VIDEO"
    else
        FAIL "Cannot locate Hotet_Test_A.mp4. Make sure the coe-intern-main folder is present."
        exit 1
    fi
fi

# =============================================================================
# STEP 3: Python & Virtual Environment
# =============================================================================
echo ""
echo "─── Step 3: Python & Virtual Environment ────────────────────────"
if [ -f "${VENV_PATH}/bin/python3" ]; then
    PYTHON="${VENV_PATH}/bin/python3"
    PASS "Voyager SDK venv found: $VENV_PATH"
else
    PYTHON="$(which python3)"
    INFO "SDK venv not found. Using system python3: $PYTHON"
fi

PY_VERSION=$("$PYTHON" --version 2>&1)
PASS "Python: $PY_VERSION"

# =============================================================================
# STEP 4: Install Requirements
# =============================================================================
echo ""
echo "─── Step 4: Installing Dependencies ────────────────────────────"
INFO "Installing from requirements.application.txt..."
"$PYTHON" -m pip install -q -r "$PROJECT_ROOT/requirements.application.txt" || {
    FAIL "pip install failed. Trying with --no-deps as fallback..."
    "$PYTHON" -m pip install -q --no-deps -r "$PROJECT_ROOT/requirements.application.txt"
}
PASS "Dependencies installed"

# =============================================================================
# STEP 5: Verify required packages
# =============================================================================
echo ""
echo "─── Step 5: Package Verification ───────────────────────────────"
REQUIRED_PACKAGES=("cv2" "numpy" "torch" "yaml" "sqlalchemy" "psutil" "sklearn")
for pkg in "${REQUIRED_PACKAGES[@]}"; do
    if "$PYTHON" -c "import $pkg" 2>/dev/null; then
        VER=$("$PYTHON" -c "import $pkg; print(getattr($pkg, '__version__', 'OK'))" 2>/dev/null || echo "OK")
        PASS "Package: $pkg ($VER)"
    else
        FAIL "Package missing: $pkg"
        exit 1
    fi
done

# =============================================================================
# STEP 6: Verify Voyager SDK
# =============================================================================
echo ""
echo "─── Step 6: Voyager SDK ─────────────────────────────────────────"
if "$PYTHON" -c "from axelera.app import create_inference_stream; print('SDK OK')" 2>/dev/null; then
    PASS "Voyager SDK: axelera.app accessible"
else
    FAIL "Voyager SDK: axelera.app not importable. Ensure $VOYAGER_SDK_ROOT is in PYTHONPATH"
    INFO "Adding $VOYAGER_SDK_ROOT to PYTHONPATH"
    export PYTHONPATH="${VOYAGER_SDK_ROOT}:${PYTHONPATH:-}"
    if "$PYTHON" -c "from axelera.app import create_inference_stream" 2>/dev/null; then
        PASS "Voyager SDK: accessible after PYTHONPATH fix"
    else
        FAIL "Voyager SDK: still not importable. Cannot continue."
        exit 1
    fi
fi

# =============================================================================
# STEP 7: Verify YAML Files
# =============================================================================
echo ""
echo "─── Step 7: YAML Validation ─────────────────────────────────────"
YAML_FILES=(
    "$PROJECT_ROOT/pipelines/restaurant_full_pipeline.yaml"
    "$PROJECT_ROOT/pipelines/restaurant_tracking.yaml"
    "$PROJECT_ROOT/pipelines/restaurant_pose.yaml"
    "$PROJECT_ROOT/pipelines/restaurant_detection.yaml"
    "$PROJECT_ROOT/configs/app_config.yaml"
)
for yaml_file in "${YAML_FILES[@]}"; do
    if "$PYTHON" -c "import yaml; yaml.safe_load(open('$yaml_file'))" 2>/dev/null; then
        PASS "YAML valid: $(basename $yaml_file)"
    else
        FAIL "YAML parse error: $yaml_file"
        "$PYTHON" -c "import yaml; yaml.safe_load(open('$yaml_file'))"
        exit 1
    fi
done

# Verify aipu_cores present in full pipeline
AIPU_COUNT=$(grep -c "aipu_cores:" "$PROJECT_ROOT/pipelines/restaurant_full_pipeline.yaml" || true)
if [ "$AIPU_COUNT" -ge 3 ]; then
    PASS "aipu_cores defined for all models in restaurant_full_pipeline.yaml ($AIPU_COUNT entries)"
else
    FAIL "aipu_cores missing or incomplete in restaurant_full_pipeline.yaml (found $AIPU_COUNT, need >= 3)"
    exit 1
fi

# Verify decodeembeddings operator defined
if grep -q "decodeembeddings" "$PROJECT_ROOT/pipelines/restaurant_full_pipeline.yaml"; then
    PASS "decodeembeddings operator defined in restaurant_full_pipeline.yaml"
else
    FAIL "decodeembeddings operator missing in restaurant_full_pipeline.yaml"
    exit 1
fi

# =============================================================================
# STEP 8: Create Output Directories
# =============================================================================
echo ""
echo "─── Step 8: Output Directory Setup ─────────────────────────────"
mkdir -p "$PROJECT_ROOT/outputs/databases"
mkdir -p "$PROJECT_ROOT/outputs/demo_videos"
mkdir -p "$PROJECT_ROOT/outputs/reports"
PASS "Output directories ready"

# =============================================================================
# STEP 9: Register Pipeline into SDK (deploy.py compliance)
# =============================================================================
echo ""
echo "─── Step 9: SDK Network Registration ───────────────────────────"
SDK_MODELS_DIR="${VOYAGER_SDK_ROOT}/ax_models/restaurant"
mkdir -p "$SDK_MODELS_DIR"
cp "$PROJECT_ROOT/pipelines/restaurant_full_pipeline.yaml" "$SDK_MODELS_DIR/restaurant_full_pipeline.yaml"
cp "$PROJECT_ROOT/models/yolov8s.toml" "$SDK_MODELS_DIR/yolov8s.toml"
cp "$PROJECT_ROOT/models/yolov8s.toml" "$PROJECT_ROOT/pipelines/yolov8s.toml"
PASS "Pipeline YAML registered: $SDK_MODELS_DIR/restaurant_full_pipeline.yaml"
PASS "Compiler TOML registered: $SDK_MODELS_DIR/yolov8s.toml"

# =============================================================================
# STEP 10: Verify tables.json has valid table ROIs
# =============================================================================
echo ""
echo "─── Step 10: Table ROI Configuration ───────────────────────────"
TABLE_COUNT=$("$PYTHON" -c "
import json
tables = json.load(open('$PROJECT_ROOT/configs/tables.json'))
if isinstance(tables, list):
    print(len(tables))
elif isinstance(tables, dict):
    print(len(tables.get('tables', tables)))
else:
    print(0)
")
if [ "$TABLE_COUNT" -gt 0 ]; then
    PASS "tables.json: $TABLE_COUNT table ROIs defined"
else
    FAIL "tables.json: No tables found"
    exit 1
fi

# =============================================================================
# STEP 11: Launch Application (Full Run)
# =============================================================================
echo ""
echo "─── Step 11: Launching Application ─────────────────────────────"
INFO "This may take several minutes depending on model deployment and video length."

LOG_FILE="/tmp/restaurant_monitor_$(date +%Y%m%d_%H%M%S).log"

if [ "$HARDWARE_MODE" = true ]; then
    CMD="$PYTHON $PROJECT_ROOT/apps/main.py --config $PROJECT_ROOT/configs/app_config.yaml --hardware"
    INFO "Hardware (Metis AIPU) mode"
else
    CMD="$PYTHON $PROJECT_ROOT/apps/main.py --config $PROJECT_ROOT/configs/app_config.yaml"
    INFO "CPU/torch mode"
fi

INFO "Running: $CMD"
INFO "Log file: $LOG_FILE"
echo ""

# Run and capture output
set +e
$CMD 2>&1 | tee "$LOG_FILE"
EXIT_CODE=${PIPESTATUS[0]}
set -e

echo ""
echo "─── Step 12: Validating Application Exit ────────────────────────"
if [ "$EXIT_CODE" -eq 0 ]; then
    PASS "Application exited normally (exit code 0)"
else
    FAIL "Application exited with code $EXIT_CODE"
    INFO "Log tail:"
    tail -30 "$LOG_FILE"
    echo ""
    echo "ERROR: Application failed. Check $LOG_FILE for details."
    exit 1
fi

# =============================================================================
# POST-RUN VALIDATION
# =============================================================================
echo ""
echo "================================================================"
echo "  POST-RUN VALIDATION"
echo "================================================================"

# Step 13: Verify output video
echo ""
echo "─── Step 13: Output Video ───────────────────────────────────────"
if [ -f "$OUTPUT_VIDEO" ]; then
    SIZE_KB=$(du -k "$OUTPUT_VIDEO" | awk '{print $1}')
    PASS "Output video generated: $OUTPUT_VIDEO ($SIZE_KB KB)"
    if [ "$SIZE_KB" -lt 100 ]; then
        FAIL "Output video suspiciously small ($SIZE_KB KB). Check renderer."
    fi
else
    FAIL "Output video NOT generated: $OUTPUT_VIDEO"
fi

# Step 14: Verify analytics database
echo ""
echo "─── Step 14: Analytics Database ────────────────────────────────"
if [ -f "$DB_ANALYTICS" ]; then
    TABLES=$("$PYTHON" -c "
import sqlite3
conn = sqlite3.connect('$DB_ANALYTICS')
c = conn.cursor()
c.execute(\"SELECT name FROM sqlite_master WHERE type='table'\")
tables = [row[0] for row in c.fetchall()]
conn.close()
print(','.join(tables))
")
    PASS "analytics.db exists — tables: $TABLES"
    
    SESSIONS=$("$PYTHON" -c "
import sqlite3
conn = sqlite3.connect('$DB_ANALYTICS')
c = conn.cursor()
c.execute('SELECT COUNT(*) FROM customer_sessions')
n = c.fetchone()[0]
conn.close()
print(n)
" 2>/dev/null || echo "0")
    OCCUPANCY_ROWS=$("$PYTHON" -c "
import sqlite3
conn = sqlite3.connect('$DB_ANALYTICS')
c = conn.cursor()
c.execute('SELECT COUNT(*) FROM occupancy_log')
n = c.fetchone()[0]
conn.close()
print(n)
" 2>/dev/null || echo "0")
    INFO "  Customer sessions logged: $SESSIONS"
    INFO "  Occupancy log rows: $OCCUPANCY_ROWS"
    
    if [ "$OCCUPANCY_ROWS" -gt 0 ]; then
        PASS "Occupancy data written to database"
    else
        FAIL "No occupancy data written — pipeline may not have processed frames properly"
    fi
else
    FAIL "Analytics database NOT created: $DB_ANALYTICS"
fi

# Step 15: Verify waiter database
echo ""
echo "─── Step 15: Waiter Database ────────────────────────────────────"
if [ -f "$DB_WAITER" ]; then
    VISITS=$("$PYTHON" -c "
import sqlite3
conn = sqlite3.connect('$DB_WAITER')
c = conn.cursor()
try:
    c.execute('SELECT COUNT(*) FROM waiter_visits')
    n = c.fetchone()[0]
except:
    n = 0
conn.close()
print(n)
" 2>/dev/null || echo "0")
    PASS "waiter_logs.db exists — waiter_visits: $VISITS"
else
    FAIL "Waiter database NOT created: $DB_WAITER"
fi

# Step 16: Verify summary.json
echo ""
echo "─── Step 16: Summary Report ─────────────────────────────────────"
if [ -f "$SUMMARY_JSON" ]; then
    PASS "summary.json exists: $SUMMARY_JSON"
    echo ""
    cat "$SUMMARY_JSON"
    echo ""
    
    TOTAL_CUSTOMERS=$("$PYTHON" -c "import json; d=json.load(open('$SUMMARY_JSON')); print(d.get('total_customers',0))")
    TOTAL_FRAMES=$("$PYTHON" -c "import json; d=json.load(open('$SUMMARY_JSON')); print(d.get('total_frames_processed',0))" 2>/dev/null || echo "?")
    
    if [ "$TOTAL_FRAMES" != "0" ] && [ "$TOTAL_FRAMES" != "?" ]; then
        PASS "Frames processed: $TOTAL_FRAMES"
    else
        INFO "Frames processed count not in summary (may be logged only to terminal)"
    fi
    
    INFO "Total Customers Tracked : $TOTAL_CUSTOMERS"
else
    FAIL "summary.json NOT generated: $SUMMARY_JSON"
fi

# Step 17: Verify reports
echo ""
echo "─── Step 17: CSV Reports ────────────────────────────────────────"
CSV_FILES=(
    "$PROJECT_ROOT/outputs/reports/occupancy_log.csv"
    "$PROJECT_ROOT/outputs/reports/waiter_metrics.csv"
    "$PROJECT_ROOT/outputs/reports/serving_events.csv"
)
for csv_file in "${CSV_FILES[@]}"; do
    if [ -f "$csv_file" ]; then
        LINES=$(wc -l < "$csv_file")
        PASS "$(basename $csv_file): $LINES lines"
    else
        INFO "$(basename $csv_file) not found (may be written only on events)"
    fi
done

# Step 18: Log analysis for errors
echo ""
echo "─── Step 18: Log Error Analysis ─────────────────────────────────"
if grep -qi "traceback\|error\|exception" "$LOG_FILE" 2>/dev/null; then
    FAIL "Errors detected in application log. Review:"
    grep -i "traceback\|Error\|Exception" "$LOG_FILE" | head -20
else
    PASS "No Python exceptions detected in application log"
fi

if grep -q "Processed Frames" "$LOG_FILE" 2>/dev/null; then
    FRAME_LINE=$(grep "Processed Frames" "$LOG_FILE" | tail -1)
    PASS "$FRAME_LINE"
fi

if grep -q "Average FPS" "$LOG_FILE" 2>/dev/null; then
    FPS_LINE=$(grep "Average FPS" "$LOG_FILE" | tail -1)
    PASS "$FPS_LINE"
fi

# =============================================================================
# FINAL RESULT
# =============================================================================
echo ""
echo "================================================================"
echo "  VALIDATION COMPLETE"
echo "================================================================"
echo ""
echo "Validation log saved to: $LOG_FILE"
echo ""

if [ -f "$OUTPUT_VIDEO" ] && [ -f "$SUMMARY_JSON" ]; then
    PASS "✓ Deployment validation PASSED"
    echo ""
    echo "Next steps:"
    echo "  Watch output video:  ffplay $OUTPUT_VIDEO"
    echo "  View summary:        cat $SUMMARY_JSON"
    echo "  View analytics DB:   sqlite3 $DB_ANALYTICS"
else
    FAIL "✗ Deployment validation FAILED — check log at $LOG_FILE"
    exit 1
fi
