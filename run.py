import os
import sys
import glob
import torch
import numpy as np
import argparse

# Inject the models directory into the python path so imports work perfectly
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'models'))

from src.model.edsr import MultiTaskEDSR
from src.config import Config

def main():
    parser = argparse.ArgumentParser(description="KLA Hackathon - Team ThinkFusion Inference Script")
    parser.add_argument("input_dir", type=str, help="Input directory containing noisy .npy files")
    parser.add_argument("output_dir", type=str, help="Output directory to save restored clean .npy files")
    args = parser.parse_args()

    # 1. Create output directory if it does not exist
    os.makedirs(args.output_dir, exist_ok=True)

    # 2. Hardware configuration (Offline)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Initializing EDSR50 model on {device}...")

    # 3. Load Model Architecture
    model = MultiTaskEDSR(
        scale=Config.SCALE,
        num_filters=Config.NUM_FILTERS,
        num_res_blocks=Config.NUM_RES_BLOCKS,
        channels=Config.CHANNELS
    ).to(device)

    # 4. Load Offline Model Weights
    checkpoint_path = os.path.join(current_dir, "models", "checkpoints", "best_model.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model weights missing at {checkpoint_path}")
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    print("[*] Weights loaded successfully.")

    # 5. Discover .npy files
    input_files = sorted(glob.glob(os.path.join(args.input_dir, "*.npy")))
    if not input_files:
        print(f"[!] No .npy files found in {args.input_dir}")
        return
        
    print(f"[*] Found {len(input_files)} images. Beginning inference...")

    # 6. Inference Loop
    with torch.no_grad():
        for i, fpath in enumerate(input_files):
            fname = os.path.basename(fpath)
            
            # Load input array
            img_arr = np.load(fpath).astype(np.float32)
            
            # Format shape to (B, C, H, W) for PyTorch
            # Input is (256, 256), we need (1, 1, 256, 256)
            if img_arr.ndim == 2:
                img_t = torch.from_numpy(img_arr).unsqueeze(0).unsqueeze(0)
            elif img_arr.ndim == 3:
                # Handle edge cases where shape might be (256, 256, 1) or (1, 256, 256)
                if img_arr.shape[-1] == 1:
                    img_t = torch.from_numpy(img_arr).permute(2, 0, 1).unsqueeze(0)
                else:
                    img_t = torch.from_numpy(img_arr).unsqueeze(0)
            
            img_t = img_t.to(device)
            
            # Run model
            pred_t = model(img_t)
            
            # Extract to (H, W) Grayscale NumPy array
            pred_arr = pred_t.squeeze().cpu().numpy()
            
            # Enforce strict mathematical bounds [0.0, 1.0] and remove NaN/Inf
            pred_arr = np.nan_to_num(pred_arr, nan=0.0, posinf=1.0, neginf=0.0)
            pred_arr = np.clip(pred_arr, 0.0, 1.0)
            
            # Save output array
            out_path = os.path.join(args.output_dir, fname)
            np.save(out_path, pred_arr)
            
            if (i + 1) % 100 == 0:
                print(f"    - Processed {i + 1}/{len(input_files)} files")

    print("[*] Inference complete! Restored files saved to:", args.output_dir)

if __name__ == "__main__":
    main()
