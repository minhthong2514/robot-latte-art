import os
import sys
import time
import cv2
import numpy as np
import torch
import mediapipe as mp
from torchvision import transforms

# Add parent directory (robot-latte-art) to Python path to import model.py
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from model import Generator

# --- Configuration ---
MP_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models_mp", "selfie_segmenter_landscape.tflite")
CHECKPOINTS_DIR = os.path.join(ROOT_DIR, "checkpoints")

STYLES = ["contour_style", "opensketch_style", "anime_style"]
INPUT_SIZES = [512, 384, 256]  # Higher = sharper eyes/nose/mouth; Lower = faster FPS on CPU
CROP_RATIO = 0.85              # Ratio of the shorter frame side to crop around the center face
ENABLE_CLAHE = True            # Enhance local contrast for clearer facial features


def build_transform(size):
    """Create preprocessing transform for a specific square input size."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])


def load_generator(style_name):
    """Load Informative Drawings Generator on CPU for a given style."""
    weights_path = os.path.join(CHECKPOINTS_DIR, style_name, "netG_A_latest.pth")
    if not os.path.exists(weights_path):
        print(f"[WARN] Weights not found: {weights_path}")
        return None

    net_G = Generator(input_nc=3, output_nc=1, n_residual_blocks=3)
    state_dict = torch.load(weights_path, map_location="cpu")
    net_G.load_state_dict(state_dict)
    net_G.eval()
    print(f"[INFO] Loaded style: {style_name}")
    return net_G


def crop_center_square(image_bgr, ratio=0.85):
    """Crop a square region centered on the frame so the face fills more pixels."""
    h, w = image_bgr.shape[:2]
    side = int(min(h, w) * ratio)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    return image_bgr[y1:y1 + side, x1:x1 + side]


def enhance_contrast(image_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE on the L-channel (LAB) to accentuate eyes, nose, and mouth."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def run_art_model(net_G, image_bgr, art_transform):
    """Run Informative Drawings inference on an OpenCV BGR image."""
    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor_in = art_transform(image_rgb).unsqueeze(0)

    with torch.no_grad():
        tensor_out = net_G(tensor_in)

    line_map = tensor_out.squeeze().cpu().numpy()
    line_map = (np.clip(line_map, 0.0, 1.0) * 255).astype(np.uint8)
    line_map = cv2.resize(line_map, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(line_map, cv2.COLOR_GRAY2BGR)


def main():
    available_styles = [
        s for s in STYLES
        if os.path.exists(os.path.join(CHECKPOINTS_DIR, s, "netG_A_latest.pth"))
    ]
    if not available_styles:
        raise FileNotFoundError(f"No valid style checkpoints found in {CHECKPOINTS_DIR}")

    style_idx = 0
    size_idx = 0
    clahe_on = ENABLE_CLAHE

    current_style = available_styles[style_idx]
    current_size = INPUT_SIZES[size_idx]
    art_transform = build_transform(current_size)
    net_G = load_generator(current_style)

    # Configure MediaPipe ImageSegmenter
    BaseOptions = mp.tasks.BaseOptions
    ImageSegmenter = mp.tasks.vision.ImageSegmenter
    ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=MP_MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        output_category_mask=False,
        output_confidence_masks=True,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    prev_time = time.monotonic()

    print("[INFO] Controls: [s] switch style | [r] change size | [c] toggle CLAHE | [q] quit")

    with ImageSegmenter.create_from_options(options) as segmenter:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_bgr = cv2.flip(frame_bgr, 1)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int(time.monotonic() * 1000)

            # 1. MediaPipe foreground segmentation onto pure white background
            result = segmenter.segment_for_video(mp_image, timestamp_ms)
            conf_mask = result.confidence_masks[0].numpy_view()
            mask_clean = cv2.morphologyEx(conf_mask, cv2.MORPH_OPEN, kernel)
            mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)
            mask_smooth = cv2.GaussianBlur(mask_clean, (5, 5), 0)

            white_bg = np.full(frame_bgr.shape, 255, dtype=np.uint8)
            mask_3d = np.expand_dims(mask_smooth, axis=-1)
            segmented_bgr = (frame_bgr * mask_3d + white_bg * (1.0 - mask_3d)).astype(np.uint8)

            # 2. Crop square around the face
            face_crop = crop_center_square(segmented_bgr, ratio=CROP_RATIO)

            # 3. Optional local contrast boost before feeding to the model
            model_input = enhance_contrast(face_crop) if clahe_on else face_crop

            # 4. Run Informative Drawings model
            art_bgr = run_art_model(net_G, model_input, art_transform)

            # 5. Calculate FPS
            now = time.monotonic()
            fps = 1.0 / max(1e-6, now - prev_time)
            prev_time = now

            # 6. Show side-by-side comparison: [Face Crop | Art Output]
            combined = np.hstack([face_crop, art_bgr])
            label = (
                f"{current_style} | Size:{current_size} | CLAHE:{'ON' if clahe_on else 'OFF'} "
                f"| FPS:{fps:.1f} | [s][r][c][q]"
            )
            cv2.putText(combined, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 0), 2)

            cv2.imshow("Realtime MP + Art Model Test", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s") and len(available_styles) > 1:
                style_idx = (style_idx + 1) % len(available_styles)
                current_style = available_styles[style_idx]
                net_G = load_generator(current_style)
            elif key == ord("r"):
                size_idx = (size_idx + 1) % len(INPUT_SIZES)
                current_size = INPUT_SIZES[size_idx]
                art_transform = build_transform(current_size)
                print(f"[INFO] Input size changed to: {current_size}")
            elif key == ord("c"):
                clahe_on = not clahe_on
                print(f"[INFO] CLAHE set to: {clahe_on}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()