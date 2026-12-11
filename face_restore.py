"""Local face restoration with CodeFormer and UHDM."""

import argparse
import os
import runpy
import sys
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np


# Change the settings here. Select the mode in the terminal.
PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_PATH = "00000113.png"  # File beside this script or an absolute path
CODEFORMER_DIR = PROJECT_DIR / "modeller" / "CodeFormer"
UHDM_DIR = PROJECT_DIR / "modeller" / "UHDM"
UHDM_WEIGHTS = UHDM_DIR / "pretrain_model" / "uhdm_large_checkpoint.pth"

DEBLUR_FIDELITY = 0.5
DEBLUR_SCALE = 1
CENTER_FACE_ONLY = True

ENHANCE_FIDELITY = 0.8
ENABLE_UHDM = True
MASK_FEATHER = 18  # Feather width in pixels on the aligned 512 x 512 face
BLEND_STRENGTH = 1.0  # From 0 to 1
DEVICE = "auto"  # "auto", "cpu", or "cuda"


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return path


def read_image(path):
    image = cv2.imdecode(np.frombuffer(require_file(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def save_png(path, image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode PNG.")
    path.write_bytes(encoded.tobytes())


def find_local_weights(url, model_dir=None, progress=True, file_name=None):
    """Limit CodeFormer weight loading to local files."""
    name = file_name or Path(urlsplit(url).path).name
    path = Path(model_dir or "weights/facelib") / name
    if not path.is_file():
        path = CODEFORMER_DIR / "weights" / "facelib" / name
    return str(require_file(path).resolve())


def apply_esdnet(image, device):
    import torch
    from torch.nn.functional import pad

    weights_path = require_file(UHDM_WEIGHTS)
    model_file = require_file(UHDM_DIR / "model" / "nets.py")
    esdnet = runpy.run_path(str(model_file))["my_model"]
    model = esdnet(en_feature_num=48, en_inter_num=32, de_feature_num=64,
                   de_inter_num=32, sam_number=2).to(device).eval()

    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    model.load_state_dict({name.removeprefix("module."): value for name, value in state.items()})

    height, width = image.shape[:2]
    pad_width, pad_height = (-width) % 32, (-height) % 32
    left, top = pad_width // 2, pad_height // 2
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
    tensor = pad(tensor, (left, pad_width - left, top, pad_height - top), mode="replicate")

    with torch.no_grad():
        result = model(tensor)[0][0, :, top:top + height, left:left + width]
        result = result.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()

    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def restore_faces(image, fidelity, scale, center_only, device):
    import torch
    from basicsr.utils import download_util, img2tensor, tensor2img
    from basicsr.utils.registry import ARCH_REGISTRY
    from torchvision.transforms.functional import normalize

    download_util.load_file_from_url = find_local_weights
    from facelib.utils.face_restoration_helper import FaceRestoreHelper

    model = ARCH_REGISTRY.get("CodeFormer")(
        dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(device)
    weights_path = require_file(CODEFORMER_DIR / "weights" / "CodeFormer" / "codeformer.pth")
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True)["params_ema"])
    model.eval()

    helper = FaceRestoreHelper(scale, face_size=512, det_model="retinaface_resnet50",
                                 use_parse=True, device=device)
    helper.read_image(image)
    face_count = helper.get_face_landmarks_5(only_center_face=center_only, resize=640, eye_dist_threshold=5)
    if face_count == 0:
        raise ValueError("No face detected.")
    helper.align_warp_face()

    with torch.no_grad():
        for face in helper.cropped_faces:
            tensor = img2tensor(face.astype("float32") / 255.0, bgr2rgb=True, float32=True)
            normalize(tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            output = model(tensor.unsqueeze(0).to(device), w=fidelity, adain=True)[0]
            restored = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
            helper.add_restored_face(restored, face)

    return helper


def blend_pixels(original, face, mask):
    inside = mask > 0
    alpha = mask[inside, None]
    result = original.copy()
    result[inside] = np.rint(original[inside] * (1 - alpha) + face[inside] * alpha).astype(np.uint8)
    return result


def composite_face(original, helper, device):
    import torch

    face = helper.restored_faces[0]
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1
    with torch.no_grad():
        labels = helper.face_parse(tensor)[0].argmax(dim=1)[0].cpu().numpy()

    # Use ParseNet's facial classes to exclude hair, neck, and clothing.
    face_region = ((labels >= 1) & (labels <= 12)).astype(np.uint8)
    if not face_region.any():
        raise ValueError("Could not create a face mask.")

    distance = cv2.distanceTransform(face_region, cv2.DIST_L2, 5)
    feathered_mask = (distance / MASK_FEATHER).clip(0, 1) * BLEND_STRENGTH

    h, w = original.shape[:2]
    detection_height, detection_width = helper.input_img.shape[:2]
    inverse_transform = cv2.invertAffineTransform(helper.affine_matrices[0])
    inverse_transform[0] *= w / detection_width
    inverse_transform[1] *= h / detection_height

    mask = cv2.warpAffine(feathered_mask, inverse_transform, (w, h), flags=cv2.INTER_LINEAR)
    mask_boundary = cv2.warpAffine(face_region, inverse_transform, (w, h), flags=cv2.INTER_NEAREST)
    mask[mask_boundary == 0] = 0
    face = cv2.warpAffine(face, inverse_transform, (w, h), flags=cv2.INTER_LINEAR)
    return blend_pixels(original, face, mask)


def process_image(image, mode, device):
    if mode == "deblur":
        helper = restore_faces(image, DEBLUR_FIDELITY, DEBLUR_SCALE, CENTER_FACE_ONLY, device)
        helper.get_inverse_affine(None)
        result = helper.paste_faces_to_input_image()
        h, w = image.shape[:2]
        size = (w * DEBLUR_SCALE, h * DEBLUR_SCALE)
        return result if result.shape[:2] == size[::-1] else cv2.resize(result, size, interpolation=cv2.INTER_AREA)

    preprocessed = apply_esdnet(image, device) if ENABLE_UHDM else image
    helper = restore_faces(preprocessed, ENHANCE_FIDELITY, 1, True, device)
    return composite_face(image, helper, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("deblur", "enhance"))
    args = parser.parse_args()

    if not all(0 <= value <= 1 for value in (DEBLUR_FIDELITY, ENHANCE_FIDELITY, BLEND_STRENGTH)):
        raise ValueError("Fidelity weights and blend strength must be between 0 and 1.")
    if DEBLUR_SCALE < 1 or MASK_FEATHER <= 0:
        raise ValueError("Scale must be at least 1 and mask feathering must be positive.")

    source = (PROJECT_DIR / Path(IMAGE_PATH).expanduser()).resolve()
    png = source.with_name(f"{source.stem}_{args.mode}.png")
    image = read_image(source)
    require_file(CODEFORMER_DIR / "inference_codeformer.py")
    os.chdir(CODEFORMER_DIR)
    sys.path.insert(0, str(CODEFORMER_DIR))

    import torch

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE)
    print(f"Running {args.mode} ({device})", flush=True)
    result = process_image(image, args.mode, device)
    save_png(png, result)
    print(f"Saved PNG: {png}")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Error: {error}")
