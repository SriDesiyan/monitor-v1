import sys
from pathlib import Path
import torch

# Add original project to path
workspace_dir = Path(__file__).parent.parent.resolve()
sys.path.append(str(workspace_dir / "coe-intern-main"))

from analytics.tracking.osnet import osnet_x1_0

def main():
    # Instantiate model with 4101 classes matching checkpoint
    model = osnet_x1_0(num_classes=4101, pretrained=False)
    
    # Load weights
    weight_path = workspace_dir / "coe-intern-main" / "embedding" / "osnet_x1_0_msmt17.pth"
    print(f"Loading weights from {weight_path}")
    state_dict = torch.load(weight_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    
    # Dummy input matching the expected [1, 3, 256, 128] shape
    dummy_input = torch.randn(1, 3, 256, 128)
    
    # Export path
    output_dir = workspace_dir / "${HOME}" / ".cache" / "axelera" / "weights" / "osnet-x1-0-msmt17-onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "osnet_x1_0_msmt17.onnx"
    
    print(f"Exporting to ONNX at {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print("Export successful!")

    # Calculate MD5
    import hashlib
    with open(output_path, "rb") as f:
        md5_hash = hashlib.md5(f.read()).hexdigest()
    print(f"ONNX File MD5: {md5_hash}")

if __name__ == "__main__":
    main()
