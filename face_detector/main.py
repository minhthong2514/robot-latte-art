import os
import sys
import time
import cv2
import numpy as np
import torch
import mediapipe as mp
from torchvision import transforms

# Add parent directory (robot-latte-art) to Python path so model.py can be imported
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from model import Generator

# --- Configuration ---
MP_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models_mp", "selfie_segmenter.tflite")
WEIGHTS_PATH = os.path.join(ROOT_DIR, "checkpoints", "contour_style", "netG_A_latest.pth")
LOGO_PATH = os.path.join(os.path.dirname(__file__), "logo.png")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "results")

COUNTDOWN_SECONDS = 3
COOLDOWN_SECONDS = 4
CIRCLE_SCALE = 0.80
MIN_FOREGROUND_RATIO = 0.22
CHECK_INTERVAL_SEC = 0.15
MODEL_INPUT_SIZE = 256          # Fixed default input size
SAVE_TRANSPARENT_CIRCLE = False # Set True to export RGBA PNG with transparent outer corners
DRAW_CIRCLE_BORDER = True       # Draw a thin circular border matching the latte cup rim

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_contour_generator(weights_path):
    """Load the Informative Drawings Generator once on CPU."""
    net_G = Generator(input_nc=3, output_nc=1, n_residual_blocks=3)
    state_dict = torch.load(weights_path, map_location="cpu")
    net_G.load_state_dict(state_dict)
    net_G.eval()
    return net_G


contour_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
])


def enhance_contrast(image_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE and mild Unsharp Mask to accentuate eyes, nose, and mouth."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    clahe_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Mild sharpening so inner facial features survive 256x256 model inference
    blurred = cv2.GaussianBlur(clahe_bgr, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(clahe_bgr, 1.4, blurred, -0.4, 0)


def run_contour_model(net_G, image_bgr):
    """Run Informative Drawings (contour style) and binarize for crisp latte art lines."""
    orig_h, orig_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor_in = contour_transform(image_rgb).unsqueeze(0)

    with torch.no_grad():
        tensor_out = net_G(tensor_in)

    line_map = tensor_out.squeeze().cpu().numpy()
    line_map = (np.clip(line_map, 0.0, 1.0) * 255).astype(np.uint8)
    line_map = cv2.resize(line_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    # Slight smoothing + Otsu threshold to remove gray halos and keep crisp black/white strokes
    line_map = cv2.GaussianBlur(line_map, (3, 3), 0)
    _, binary_map = cv2.threshold(line_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary_map, cv2.COLOR_GRAY2BGR)


def crop_circle_white_bg(image_bgr, center, radius, portrait_scale=0.72, shift_x_ratio=0.0, shift_y_ratio=-0.06):
    """
    Crop circular latte art region with the face perfectly centered horizontally
    and shifted slightly upward to leave clean space at the bottom for the logo.
    """
    cx, cy = center
    x1, y1 = max(0, cx - radius), max(0, cy - radius)
    x2, y2 = min(image_bgr.shape[1], cx + radius), min(image_bgr.shape[0], cy + radius)

    raw_crop = image_bgr[y1:y2, x1:x2].copy()
    ch, cw = raw_crop.shape[:2]

    canvas = np.full((ch, cw, 3), 255, dtype=np.uint8)
    new_w = int(cw * portrait_scale)
    new_h = int(ch * portrait_scale)
    resized = cv2.resize(raw_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Fade the bottom 15% of the portrait into white to blend nicely above the logo
    fade_h = max(1, int(new_h * 0.15))
    alpha_grad = np.linspace(1.0, 0.0, fade_h, dtype=np.float32)[:, None, None]
    bottom_region = resized[-fade_h:, :, :].astype(np.float32)
    resized[-fade_h:, :, :] = (bottom_region * alpha_grad + 255.0 * (1.0 - alpha_grad)).astype(np.uint8)

    offset_x = max(0, min(cw - new_w, (cw - new_w) // 2 + int(cw * shift_x_ratio)))
    offset_y = max(0, min(ch - new_h, (ch - new_h) // 2 + int(ch * shift_y_ratio)))
    canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

    circle_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.circle(circle_mask, (cw // 2, ch // 2), min(cw, ch) // 2, 255, -1)
    white_bg = np.full_like(canvas, 255)
    return np.where(circle_mask[:, :, None] == 255, canvas, white_bg)


def overlay_logo_left_contour(circle_bgr, logo_path, net_G, scale=0.22, bottom_offset_ratio=0.07):
    """
    Convert the logo cleanly via grayscale thresholding (bypassing the AI model
    to keep small text crisp) and center it near the bottom inside the circle.
    """
    if not os.path.exists(logo_path):
        return circle_bgr

    logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if logo is None:
        return circle_bgr

    h, w = circle_bgr.shape[:2]
    target_w = int(w * scale)
    target_h = int(target_w * (logo.shape[0] / logo.shape[1]))
    logo = cv2.resize(logo, (target_w, target_h), interpolation=cv2.INTER_AREA)

    if logo.shape[2] == 4:
        alpha = logo[:, :, 3:4].astype(np.float32) / 255.0
        logo_on_white = (logo[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    else:
        alpha = None
        logo_on_white = logo[:, :, :3]

    # Direct high-contrast thresholding preserves fine text such as "GROUP"
    logo_gray = cv2.cvtColor(logo_on_white, cv2.COLOR_BGR2GRAY)
    _, logo_bin = cv2.threshold(logo_gray, 160, 255, cv2.THRESH_BINARY)
    logo_line = cv2.cvtColor(logo_bin, cv2.COLOR_GRAY2BGR)

    # Center horizontally, place cleanly near the bottom rim inside the circle
    x = (w - target_w) // 2
    y = h - target_h - int(h * bottom_offset_ratio)
    if x < 0 or y < 0 or x + target_w > w or y + target_h > h:
        return circle_bgr

    roi = circle_bgr[y:y + target_h, x:x + target_w]
    if alpha is not None:
        blended = logo_line.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        circle_bgr[y:y + target_h, x:x + target_w] = blended.astype(np.uint8)
    else:
        circle_bgr[y:y + target_h, x:x + target_w] = np.minimum(roi, logo_line)

    return circle_bgr


def get_clean_mask(segmenter, frame_bgr, kernel):
    """Run MediaPipe ImageSegmenter and return a smoothed foreground mask."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int(time.monotonic() * 1000)

    result = segmenter.segment_for_video(mp_image, timestamp_ms)
    confidence_mask = result.confidence_masks[0].numpy_view()

    mask_clean = cv2.morphologyEx(confidence_mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)
    return cv2.GaussianBlur(mask_clean, (5, 5), 0)


# --- Initialization ---
print("[INFO] Loading Informative Drawings (contour_style) on CPU...")
net_G = load_contour_generator(WEIGHTS_PATH)
print("[INFO] Model loaded successfully.")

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

state = "IDLE"
state_start = 0.0
last_check_time = 0.0
fg_in_circle = 0.0
latest_result_img = None

with ImageSegmenter.create_from_options(options) as segmenter:
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_bgr = cv2.flip(frame_bgr, 1)
        h, w = frame_bgr.shape[:2]
        cx, cy = w // 2, h // 2
        radius = int(min(h, w) * CIRCLE_SCALE / 2)

        guide_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(guide_mask, (cx, cy), radius, 255, -1)

        preview = frame_bgr.copy()
        preview = np.where(guide_mask[:, :, None] == 255, preview, (preview * 0.4).astype(np.uint8))

        now = time.monotonic()

        if state in ("IDLE", "COUNTDOWN") and (now - last_check_time >= CHECK_INTERVAL_SEC):
            last_check_time = now
            mask_smooth = get_clean_mask(segmenter, frame_bgr, kernel)
            fg_in_circle = float(np.mean(mask_smooth[guide_mask == 255] > 0.5))

            if state == "IDLE" and fg_in_circle >= MIN_FOREGROUND_RATIO:
                state = "COUNTDOWN"
                state_start = now
            elif state == "COUNTDOWN" and fg_in_circle < MIN_FOREGROUND_RATIO:
                state = "IDLE"

        if state == "IDLE":
            cv2.circle(preview, (cx, cy), radius, (255, 255, 255), 3)
            cv2.putText(preview, f"Step into the circle ({fg_in_circle:.0%})",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        elif state == "COUNTDOWN":
            cv2.circle(preview, (cx, cy), radius, (0, 255, 0), 4)
            remaining = COUNTDOWN_SECONDS - int(now - state_start)

            if remaining > 0:
                text = str(remaining)
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 3.0, 6)
                cv2.putText(preview, text, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 255), 6)
            else:
                # 1. Segment foreground onto pure white background
                mask_smooth = get_clean_mask(segmenter, frame_bgr, kernel)
                white_bg = np.full(frame_bgr.shape, 255, dtype=np.uint8)
                mask_3d = np.expand_dims(mask_smooth, axis=-1)
                segmented_bgr = (frame_bgr * mask_3d + white_bg * (1.0 - mask_3d)).astype(np.uint8)

                # 2. Crop circular area, shift portrait right, and feather bottom edge
                circle_color = crop_circle_white_bg(segmented_bgr, (cx, cy), radius)

                # 3. Apply CLAHE + mild sharpening to enhance eyes, nose, and mouth
                circle_enhanced = enhance_contrast(circle_color)

                # 4. Generate crisp binarized contour line art
                circle_contour = run_contour_model(net_G, circle_enhanced)

                # 5. Overlay crisp thresholded logo on the left inside the safe margin
                circle_contour = overlay_logo_left_contour(circle_contour, LOGO_PATH, net_G)

                # 6. Re-apply crisp circular mask so outer corners remain pure white
                ch, cw = circle_contour.shape[:2]
                circle_r = min(cw, ch) // 2 - 2
                cmask = np.zeros((ch, cw), dtype=np.uint8)
                cv2.circle(cmask, (cw // 2, ch // 2), circle_r, 255, -1)
                circle_contour = np.where(cmask[:, :, None] == 255, circle_contour, 255)

                if DRAW_CIRCLE_BORDER:
                    cv2.circle(circle_contour, (cw // 2, ch // 2), circle_r, (0, 0, 0), 2)

                ts_str = time.strftime("%Y%m%d_%H%M%S")
                out_path = os.path.join(OUTPUT_DIR, f"latte_contour_{ts_str}.png")

                if SAVE_TRANSPARENT_CIRCLE:
                    circle_rgba = cv2.cvtColor(circle_contour, cv2.COLOR_BGR2BGRA)
                    circle_rgba[:, :, 3] = cmask
                    cv2.imwrite(out_path, circle_rgba)
                else:
                    cv2.imwrite(out_path, circle_contour)

                print(f"[SAVED] -> {out_path}")

                latest_result_img = circle_contour
                state = "COOLDOWN"
                state_start = now

        elif state == "COOLDOWN":
            cv2.circle(preview, (cx, cy), radius, (0, 200, 255), 3)
            cv2.putText(preview, "Captured! Next guest soon...",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            if latest_result_img is not None:
                cv2.imshow("Latte Art Contour Output", latest_result_img)
            if now - state_start >= COOLDOWN_SECONDS:
                state = "IDLE"

        cv2.imshow("Latte Art Auto Kiosk", preview)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()