# restaurant_monitoring/runtime/config_loader.py
import yaml
import os
from pathlib import Path

# Locate the config file relative to the project root
_project_root = Path(__file__).parent.parent.resolve()
_default_config_path = _project_root / "configs" / "app_config.yaml"

CONFIG = {}

def load_config(config_path=None):
    global CONFIG
    if config_path is None:
        config_path = _default_config_path
    
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")
        
    with open(config_path, "r") as f:
        CONFIG = yaml.safe_load(f)
    
    # Resolve all relative paths within configs to be relative to project root
    _resolve_paths(CONFIG, _project_root)
    return CONFIG

def _resolve_paths(cfg_dict, root_path):
    """Recursively search for string paths and prefix with project root if relative."""
    for key, val in cfg_dict.items():
        if isinstance(val, dict):
            _resolve_paths(val, root_path)
        elif isinstance(val, str):
            if not os.path.isabs(val):
                if val.startswith("restaurant_monitoring/") or val.startswith("coe-intern-main/"):
                    cfg_dict[key] = str((root_path.parent / val).resolve())
                elif any(folder in val for folder in ["outputs/", "configs/"]):
                    cfg_dict[key] = str((root_path / val).resolve())

# Initialize config automatically
load_config()
