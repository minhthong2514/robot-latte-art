import os
import sys
import time
import cv2
import numpy as np
import torch
import mediapipe as mp
from torchvision import transforms

# Add parent directory so robot_latte_art_APD package can be imported
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PARENT_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))
for path in (PARENT_DIR, ROOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from robot_latte_art_APD.options.test_options import TestOptions
from robot_latte_art_APD.models import create_model

# --- Configuration ---
MP_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models_mp", "selfie_segmenter.tflite")
CHECKPOINTS_DIR = os.path.join(ROOT_DIR, "checkpoints")
MODEL_NAME = "formal_author"
WHICH_EPOCH = "300"
LOGO_PATH = os.path.join(os.path.dirname(__file__), "logo.png")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "results")

COUNTDOWN_SECONDS = 3
COOLDOWN_SECONDS = 4
CIRCLE_SCALE = 0.80
MIN_FOREGROUND_RATIO = 0.22
CHECK_INTERVAL_SEC = 0.15
MODEL_INPUT_SIZE = 512          # APDrawingGAN default input size
SAVE_TRANSPARENT_CIRCLE = False # Set True to export RGBA PNG with transparent outer corners
DRAW_CIRCLE_BORDER = True       # Draw a thin circular border matching the latte cup rim
BURST_FRAMES = 8                # Frames captured to pick the sharpest one
TARGET_FACE_LUMA = 170          # Desired median brightness of the face (0-255)
SAVE_DEBUG = True               # Saves intermediate images, turn off and delete them after testing
HAIR_CLASS = 1                  # Hair class id of selfie_multiclass_256x256
CLOTHES_CLASS = 4               # Clothes class id of the same model
HAIR_FILL_PERCENT = 85          # Share of the hair painted solid black
LINE_DARKEN = 1.4               # Higher value makes faint lines darker
USE_ENHANCE = False             # Light correction before APDrawingGAN
MIN_SPECK_AREA = 12             # Smaller dark blobs are removed as noise

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_contour_generator(weights_path=None):
    """Load the APDrawingGAN model once on CPU using TestOptions."""
    original_argv = sys.argv[:]
    try:
        # Build CLI-equivalent options for single-image CPU inference
        sys.argv = [
            sys.argv[0],
            "--dataroot", OUTPUT_DIR,
            "--name", MODEL_NAME,
            "--model", "test",
            "--dataset_mode", "single",
            "--norm", "batch",
            "--use_local",
            "--which_epoch", WHICH_EPOCH,
            "--checkpoints_dir", CHECKPOINTS_DIR,
            "--gpu_ids", "-1",
        ]
        opt = TestOptions().parse()
    finally:
        sys.argv = original_argv

    opt.num_threads = 1
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True
    opt.display_id = -1
    opt.loadSize = MODEL_INPUT_SIZE
    opt.fineSize = MODEL_INPUT_SIZE

    model = create_model(opt)
    model.setup(opt)
    return model


contour_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# --- Face alignment ---
FACE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models_mp", "face_landmarker.task")

# Template from preprocess/face_align_512.m: left eye, right eye, nose, left mouth, right mouth
FACE_TEMPLATE = np.float32([[201, 247], [311, 247], [256, 312], [207, 371], [305, 371]])


def align_face(landmarker, frame_bgr, fg_mask):
    """Warp the face and its foreground mask to the 512x512 APDrawingGAN template."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb))
    if not result.face_landmarks:
        return None

    h, w = frame_bgr.shape[:2]
    lm = result.face_landmarks[0]

    def point(index):
        return [lm[index].x * w, lm[index].y * h]

    # Sort by x so the order is always image-left first
    eyes = sorted([point(468), point(473)])
    mouth = sorted([point(61), point(291)])
    src = np.float32([eyes[0], eyes[1], point(1), mouth[0], mouth[1]])

    matrix, _ = cv2.estimateAffinePartial2D(src, FACE_TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        return None

    size = (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    aligned = cv2.warpAffine(frame_bgr, matrix, size, flags=cv2.INTER_CUBIC,
                             borderValue=(255, 255, 255))
    aligned_mask = cv2.warpAffine(fg_mask, matrix, size, borderValue=0)

    # Composite the person onto a white background
    alpha = aligned_mask[:, :, None]
    aligned = (aligned * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

    points = cv2.transform(src[None], matrix)[0]
    return aligned, aligned_mask, points

def enhance_contrast(image_bgr, clip_limit=1.3, tile_grid_size=(8, 8)):
    """Apply gentle CLAHE and mild sharpening suitable for APDrawingGAN."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    clahe_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(clahe_bgr, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(clahe_bgr, 1.2, blurred, -0.2, 0)


def _crop_part(tensor_a, cx, cy, part_h, part_w):
    """Crop a (1, 3, part_h, part_w) patch centered at (cx, cy) with white (+1.0) padding."""
    _, c, H, W = tensor_a.shape
    x1 = int(cx - part_w // 2)
    y1 = int(cy - part_h // 2)
    x2 = x1 + part_w
    y2 = y1 + part_h

    patch = torch.ones((1, c, part_h, part_w), dtype=tensor_a.dtype)
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(W, x2), min(H, y2)
    dx1, dy1 = sx1 - x1, sy1 - y1
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)

    if sx2 > sx1 and sy2 > sy1:
        patch[:, :, dy1:dy2, dx1:dx2] = tensor_a[:, :, sy1:sy2, sx1:sx2]
    return patch


def run_contour_model(net_G, image_bgr, fg_mask, points):
    """Run APDrawingGAN on an aligned 512x512 face."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor_in = contour_transform(image_rgb).unsqueeze(0)
    orig_h, orig_w = image_bgr.shape[:2]

    # Same center offsets as data/single_dataset.py
    pts = np.round(points).astype(int)
    mouth_center = (pts[3] + pts[4]) // 2
    centers = torch.tensor([[
        [pts[0][0], pts[0][1] - 8],
        [pts[1][0], pts[1][1] - 8],
        [pts[2][0], pts[2][1] - 16],
        [mouth_center[0], mouth_center[1]],
    ]], dtype=torch.int64)

    sizes = [(80, 112), (80, 112), (96, 96), (80, 128)]  # (height, width)
    parts = []
    mask = torch.ones((1, 1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))
    for (cx, cy), (ph, pw) in zip(centers[0].tolist(), sizes):
        parts.append(_crop_part(tensor_in, cx, cy, ph, pw))
        # Exclude eyes, nose and mouth from the hair branch
        mask[:, :, max(0, cy - ph // 2):cy + ph // 2, max(0, cx - pw // 2):cx + pw // 2] = 0

    mask2 = torch.from_numpy((fg_mask >= 0.5).astype(np.float32))[None, None]

    # Masked areas must be -1, matching the original dataset code
    tensor_01 = tensor_in / 2 + 0.5
    hair_A = tensor_01 * mask * mask2 * 2 - 1
    bg_A = tensor_01 * (1 - mask2) * 2 - 1

    data = {
        "A": tensor_in, "A_paths": ["webcam_frame.png"],
        "eyel_A": parts[0], "eyer_A": parts[1], "nose_A": parts[2], "mouth_A": parts[3],
        "center": centers, "hair_A": hair_A, "bg_A": bg_A,
        "mask": mask, "mask2": mask2,
    }

    net_G.set_input(data)
    with torch.no_grad():
        net_G.test()

    visuals = net_G.get_current_visuals()
    out_tensor = visuals.get("fake_B", next(iter(visuals.values())))

    # Convert tensor from [-1, 1] -> [0, 255] uint8 grayscale image
    out_np = out_tensor[0].detach().cpu().float().numpy()
    if out_np.ndim == 3 and out_np.shape[0] == 3:
        out_np = np.transpose(out_np, (1, 2, 0))
        line_map = cv2.cvtColor(out_np, cv2.COLOR_RGB2GRAY)
    else:
        line_map = np.squeeze(out_np)

    line_map = np.clip((line_map + 1.0) * 127.5, 0, 255).astype(np.uint8)
    line_map = cv2.resize(line_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    # Output of the global network, which has no rectangular local patches
    global_map = np.squeeze(net_G.fake_B0[0].detach().cpu().float().numpy())
    global_map = np.clip((global_map + 1.0) * 127.5, 0, 255).astype(np.uint8)
    global_map = cv2.resize(global_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    return line_map, global_map


def capture_sharpest(cap, first_frame, roi_mask, count=BURST_FRAMES):
    """Return the sharpest frame of a short burst, measured inside the guide circle."""
    def sharpness(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F)[roi_mask > 0].var()

    frames = [first_frame]
    for _ in range(count - 1):
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.flip(frame, 1))
    return max(frames, key=sharpness)


def normalize_face_light(image_bgr, fg_mask):
    """Gamma correction driven by the face brightness, followed by a gentle CLAHE."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    luma = lab[:, :, 0]

    # Central area of the aligned template (eyes to mouth)
    median = float(np.clip(np.median(luma[220:390, 180:332]), 1, 254))
    gamma = np.clip(np.log(TARGET_FACE_LUMA / 255.0) / np.log(median / 255.0), 0.7, 1.4)
    corrected = (np.power(luma / 255.0, gamma) * 255.0).astype(np.uint8)

    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(corrected)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Keep the background pure white
    alpha = fg_mask[:, :, None]
    return (result * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)


def finish_line_art(line_map, global_map, image_bgr, segmenter):
    """Strengthen faint lines and paint the hair as clean solid black."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    category = np.squeeze(result.category_mask.numpy_view())
    hair = category == HAIR_CLASS

    # Darken faint strokes, then thicken them to close small gaps
    lines = (np.power(line_map / 255.0, LINE_DARKEN) * 255.0).astype(np.uint8)
    lines = cv2.erode(lines, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    # Replace the noisy clothes texture by a clean outline
    clothes = cv2.morphologyEx((category == CLOTHES_CLASS).astype(np.uint8),
                               cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    lines[clothes > 0] = 255
    contours, _ = cv2.findContours(clothes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(lines, contours, -1, 0, 2, cv2.LINE_AA)

    # Remove everything outside the person, then the remaining small specks
    person = cv2.dilate((category != 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    lines[person == 0] = 255
    ink = (lines < 160).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    specks = np.isin(labels, np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < MIN_SPECK_AREA))
    lines[specks & (ink > 0)] = 255

    if not hair.any():
        return lines

    # Solid black where the real hair is dark, the brightest part stays as highlights
    gray = cv2.medianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), 7)
    dark = hair & (gray <= np.percentile(gray[hair], HAIR_FILL_PERCENT))

    # Median filter removes the checkerboard texture inside the highlights
    texture = cv2.medianBlur(np.minimum(line_map, global_map), 5)
    lines[hair] = np.where(texture[hair] < 110, 0, 255).astype(np.uint8)
    lines[dark] = 0
    return lines


def crop_circle_white_bg(image_bgr, center, radius, mask_smooth=None, portrait_scale=0.85, shift_y_ratio=-0.06):
    """
    Auto-center the portrait horizontally using the MediaPipe foreground mask
    so the face is always centered in the latte cup even if the user stands off-center.
    """
    img_h, img_w = image_bgr.shape[:2]
    cx, cy = center
    side = radius * 2

    if mask_smooth is not None:
        binary_mask = (mask_smooth > 0.5).astype(np.uint8)
        ys, xs = np.where(binary_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min = int(ys.min())
            y_max = int(ys.max())

            head_y_max = y_min + int((y_max - y_min) * 0.60)
            head_mask = binary_mask[y_min:head_y_max, :]
            h_ys, h_xs = np.where(head_mask > 0)

            if len(h_xs) > 0:
                cx = int(np.median(h_xs))
                cy = y_min + int((head_y_max - y_min) * 0.55)
            else:
                cx = (x_min + x_max) // 2
                cy = (y_min + y_max) // 2

    x1 = cx - radius
    y1 = cy - radius
    x2 = x1 + side
    y2 = y1 + side

    raw_crop = np.full((side, side, 3), 255, dtype=np.uint8)

    src_x1, src_y1 = max(0, x1), max(0, y1)
    src_x2, src_y2 = min(img_w, x2), min(img_h, y2)

    dst_x1, dst_y1 = src_x1 - x1, src_y1 - y1
    dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        raw_crop[dst_y1:dst_y2, dst_x1:dst_x2] = image_bgr[src_y1:src_y2, src_x1:src_x2]

    ch, cw = raw_crop.shape[:2]
    canvas = np.full((ch, cw, 3), 255, dtype=np.uint8)
    new_w = int(cw * portrait_scale)
    new_h = int(ch * portrait_scale)
    resized = cv2.resize(raw_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    fade_h = max(1, int(new_h * 0.15))
    alpha_grad = np.linspace(1.0, 0.0, fade_h, dtype=np.float32)[:, None, None]
    bottom_region = resized[-fade_h:, :, :].astype(np.float32)
    resized[-fade_h:, :, :] = (bottom_region * alpha_grad + 255.0 * (1.0 - alpha_grad)).astype(np.uint8)

    offset_x = (cw - new_w) // 2
    offset_y = max(0, min(ch - new_h, (ch - new_h) // 2 + int(ch * shift_y_ratio)))
    canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

    circle_mask = np.zeros((ch, cw), dtype=np.uint8)
    cv2.circle(circle_mask, (cw // 2, ch // 2), min(cw, ch) // 2, 255, -1)
    white_bg = np.full_like(canvas, 255)
    return np.where(circle_mask[:, :, None] == 255, canvas, white_bg)


def overlay_logo_left_contour(circle_bgr, logo_path, net_G, scale=0.30, bottom_offset_ratio=0.08):
    """
    Overlay the logo using soft alpha blending to preserve anti-aliased edges
    (eliminating jagged stair-stepping) and center it at the bottom of the circle.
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

    x = (w - target_w) // 2
    y = h - target_h - int(h * bottom_offset_ratio)
    if x < 0 or y < 0 or x + target_w > w or y + target_h > h:
        return circle_bgr

    roi = circle_bgr[y:y + target_h, x:x + target_w].astype(np.float32)

    if logo.ndim == 3 and logo.shape[2] == 4:
        alpha_mask = (logo[:, :, 3:4].astype(np.float32)) / 255.0
        logo_color = np.zeros_like(roi)
        blended = logo_color * alpha_mask + roi * (1.0 - alpha_mask)
        circle_bgr[y:y + target_h, x:x + target_w] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        logo_gray = cv2.cvtColor(logo[:, :, :3], cv2.COLOR_BGR2GRAY)
        _, logo_bin = cv2.threshold(logo_gray, 240, 255, cv2.THRESH_BINARY)
        logo_line = cv2.cvtColor(logo_bin, cv2.COLOR_GRAY2BGR)
        circle_bgr[y:y + target_h, x:x + target_w] = np.minimum(roi.astype(np.uint8), logo_line)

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
print("[INFO] Loading APDrawingGAN (formal_author) on CPU...")
net_G = load_contour_generator()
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

face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
    mp.tasks.vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1,
    )
)

hair_segmenter = ImageSegmenter.create_from_options(
    ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(
            os.path.dirname(__file__), "models_mp", "selfie_multiclass_256x256.tflite")),
        running_mode=VisionRunningMode.IMAGE,
        output_category_mask=True,
    )
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

state = "IDLE"
state_start = 0.0
last_check_time = 0.0
fg_in_circle = 0.0
latest_result_img = None
latest_cmask = None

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
                frame_bgr = capture_sharpest(cap, frame_bgr, guide_mask)
                mask_smooth = get_clean_mask(segmenter, frame_bgr, kernel)
                aligned_result = align_face(face_landmarker, frame_bgr, mask_smooth)
                if aligned_result is None:
                    print("[WARN] No face detected, please try again.")
                    state = "IDLE"
                    continue

                aligned, aligned_mask, points = aligned_result
                enhanced = normalize_face_light(aligned, aligned_mask) if USE_ENHANCE else aligned
                raw_map, global_map = run_contour_model(net_G, enhanced, aligned_mask, points)
                line_map = finish_line_art(raw_map, global_map, aligned, hair_segmenter)

                if SAVE_DEBUG:
                    for name, image in (("1_input", aligned), ("2_enhanced", enhanced),
                                        ("3_apd", raw_map), ("4_final", line_map)):
                        cv2.imwrite(os.path.join(OUTPUT_DIR, f"debug_{name}.png"), image)

                # Shrink the portrait and move it up to leave room for the logo
                small = cv2.resize(line_map, (410, 410), interpolation=cv2.INTER_AREA)
                canvas = np.full((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), 255, dtype=np.uint8)
                canvas[11:421, 51:461] = small
                circle_contour = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

                # 5. Overlay logo using soft alpha blending centered at the bottom
                circle_contour = overlay_logo_left_contour(circle_contour, LOGO_PATH, net_G)

                # 6. Re-apply crisp circular mask
                ch, cw = circle_contour.shape[:2]
                circle_r = min(cw, ch) // 2 - 2
                cmask = np.zeros((ch, cw), dtype=np.uint8)
                cv2.circle(cmask, (cw // 2, ch // 2), circle_r, 255, -1)
                circle_contour = np.where(cmask[:, :, None] == 255, circle_contour, 255)

                if DRAW_CIRCLE_BORDER:
                    cv2.circle(circle_contour, (cw // 2, ch // 2), circle_r, (0, 0, 0), 2)

                latest_result_img = circle_contour
                latest_cmask = cmask
                state = "CONFIRM"

        elif state == "CONFIRM":
            cv2.circle(preview, (cx, cy), radius, (0, 200, 255), 3)
            cv2.putText(preview, "[Y/Enter]: Accept & Save | [R]: Retake",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if latest_result_img is not None:
                cv2.imshow("Latte Art Contour Output", latest_result_img)

        cv2.imshow("Latte Art Auto Kiosk", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif state == "CONFIRM":
            if key in (ord("y"), ord("Y"), 13):  # 'y' or Enter to accept and finish
                ts_str = time.strftime("%Y%m%d_%H%M%S")
                out_path = os.path.join(OUTPUT_DIR, f"latte_apd_{ts_str}.png")

                if SAVE_TRANSPARENT_CIRCLE:
                    circle_rgba = cv2.cvtColor(latest_result_img, cv2.COLOR_BGR2BGRA)
                    circle_rgba[:, :, 3] = latest_cmask
                    cv2.imwrite(out_path, circle_rgba)
                else:
                    cv2.imwrite(out_path, latest_result_img)

                print(f"[SAVED] -> {out_path}")
                break
            elif key in (ord("r"), ord("R")):  # 'r' to retake
                latest_result_img = None
                if cv2.getWindowProperty("Latte Art Contour Output", cv2.WND_PROP_VISIBLE) >= 1:
                    cv2.destroyWindow("Latte Art Contour Output")
                state = "IDLE"

cap.release()
cv2.destroyAllWindows()