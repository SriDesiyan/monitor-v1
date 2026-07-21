from pathlib import Path
import runpy
import sys


outer_root = Path(__file__).resolve().parent.parent
inner_root = outer_root / "coe-intern-main"
inner_script = inner_root / "analytics" / "pipeline.py"

if not inner_script.exists():
    raise FileNotFoundError(f"Expected pipeline at {inner_script}")

sys.path.insert(0, str(inner_root))
sys.argv[0] = str(inner_script)
runpy.run_path(str(inner_script), run_name="__main__")