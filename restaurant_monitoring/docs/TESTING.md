# Testing and Verification Guide

This document describes how to execute automated verification testing for the Restaurant CCTV Table Monitoring application.

---

## 1. Automated Unit Tests

The test suite is located in [test_pipeline.py](file:///c:/Users/desiy/Downloads/coe-intern-main%20%281%29/restaurant_monitoring/tests/test_pipeline.py) and uses Python's standard `unittest` framework.

### Run Unit Tests
To run all tests:
```bash
python -m unittest restaurant_monitoring/tests/test_pipeline.py
```

### Covered Test Cases

1. **`test_config_loader`**:
   - Assures that all dynamic settings (FSM validation windows, confidence scores, DB targets, video parameters) are correctly read and absolute paths resolved from the YAML file.
2. **`test_table_fsm_transitions`**:
   - Tests and verifies that the FSM strictly enforces the linear table lifecycle transitions: `EMPTY` ➔ `OCCUPIED` ➔ `ORDER_TAKEN` ➔ `WAITING_FOR_FOOD` ➔ `FOOD_SERVED` ➔ `DINING` ➔ `CUSTOMER_LEFT`.
3. **`test_serving_detector_logic`**:
   - Mocks skeleton joint positions and checks that waiter activities (such as order taken or plates serving) are accurately classified.

---

## 2. Manual End-to-End Verification

After running the main script, manually check the integrity of output data:

### 1. Database Inspections
Verify that logs are written to SQLite databases:
```bash
# Check Occupancy logs
sqlite3 restaurant_monitoring/outputs/databases/restaurant_analytics.db "SELECT * FROM occupancy_logs LIMIT 5;"

# Check Waiter order logs
sqlite3 restaurant_monitoring/outputs/databases/waiter_logs.db "SELECT * FROM waiter_visits LIMIT 5;"

# Check Food serving logs
sqlite3 restaurant_monitoring/outputs/databases/serving_logs.db "SELECT * FROM serving_events LIMIT 5;"
```

### 2. CSV Report Verification
Open and inspect output CSV rows:
- `restaurant_monitoring/outputs/reports/occupancy_log.csv`
- `restaurant_monitoring/outputs/reports/waiter_metrics.csv`
- `restaurant_monitoring/outputs/reports/serving_events.csv`
- `restaurant_monitoring/outputs/reports/cleanliness_log.csv`

### 3. Summary JSON Validation
Confirm that `restaurant_monitoring/outputs/reports/summary.json` is populated:
```json
{
    "total_customers": 4,
    "total_waiters": 2,
    "occupied_tables_count": 3,
    "average_occupancy_duration_seconds": 180.4,
    "average_waiter_response_time_seconds": 15.2,
    "average_dirty_table_duration_seconds": 25.6
}
```
Ensure all metrics match the business expectations.
