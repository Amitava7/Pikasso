#!/usr/bin/env python3
"""Builds the donor bank: identity embeddings of people who do not exist.

The app makes a new identity by rotating a face's ArcFace embedding toward a
seeded direction. A random direction is a poor choice: it carries no gender,
age or ethnicity, so rotating 80 degrees toward it shrinks those parts of the
original embedding to cos(80) = 17 % and the swapper fills the gap with its own
average face (often a different gender, age or ethnicity, and no beard). The
app instead rotates toward the embeddings of synthetic people that are nearest
to the original in ArcFace space (the same gender, beard and roughly the same
age and ethnicity), which keeps those traits while replacing the identity.

  # 1. Render the portraits (Stable Diffusion 1.5, CPU is fine: ~30 s each).
  python3 tools/make_donor_bank.py generate --out donors/
  # 2. Detect, check and embed them, and write the bank the app ships.
  python3 tools/make_donor_bank.py build --out donors/ --models models/ \
      --bank core/src/main/resources/com/pikasso/core/identity/donors.bin

generate needs torch, diffusers, transformers, peft and safetensors, and uses
the Stable Diffusion 1.5 inpainting model with a full mask (it was trained to
generate whole images that way) plus LCM-LoRA, the same weights as
export_profile_models.py, so nothing new is downloaded. build needs
onnxruntime, numpy, opencv-python and insightface (for SCRFD detection and the
norm_crop alignment), and the app's own det_10g.onnx, w600k_r50.onnx,
genderage.onnx and bisenet_resnet_34.onnx in --models.

Every portrait is written next to the bank's metadata (donors.json) and a
contact sheet (donors_sheet.jpg) so the bank can be reviewed by eye; --drop
removes portraits by number before writing. The pictures themselves never
ship, only the 512-number embeddings.

Bank format (little-endian): "PKDN", u32 version 2, u32 count, u32 dim (512),
then per donor: u8 flags (bit 0 male, bit 1 beard), u8 age in years,
u16 reserved, 3 x f32 skin tone (CIE L*a*b* of the lit cheeks and forehead,
measured exactly as the app's SkinTone does), dim x f32 unit-length embedding.
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

SD_REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"
LCM_REPO = "latent-consistency/lcm-lora-sdv1-5"

ETHNICITIES = (
    "white European", "Black African", "East Asian", "South Asian Indian",
    "Middle Eastern Arab", "Hispanic Latino", "Southeast Asian",
)
BEARD_AGES = (25, 35, 45, 55, 65)
BEARDS_YOUNG = ("full beard", "short trimmed beard", "thick stubble and a moustache")
BEARDS_OLD = ("grey full beard", "salt-and-pepper trimmed beard", "grey stubble and a moustache")
CLEAN_AGES = (25, 35, 45, 55, 65)
CLEAN_HAIR_YOUNG = ("short hair", "neat short haircut")
CLEAN_HAIR_OLD = ("short grey hair", "receding grey hair")
WOMEN_AGES = (25, 40, 60)

STYLE = ("facing the camera, neutral expression, plain grey background, soft studio light, "
         "sharp focus, realistic skin texture, high quality photo")


def portraits():
    """(id, prompt, male, beard, age) for every portrait, in a fixed order (ids are file names)."""
    n = 0
    for eth in ETHNICITIES:
        for age in BEARD_AGES:
            styles = BEARDS_OLD if age >= 55 else BEARDS_YOUNG
            for beard in styles:
                yield n, f"close-up portrait photo of a {age}-year-old {eth} man with a {beard}, short hair, {STYLE}", True, True, age
                n += 1
    # Clean-shaven men are what every man is rotated toward: a bearded face gets its own
    # beard put back over the new face, so the donor's should not compete with it.
    for eth in ETHNICITIES:
        for age in CLEAN_AGES:
            for hair in (CLEAN_HAIR_OLD if age >= 55 else CLEAN_HAIR_YOUNG):
                yield n, f"close-up portrait photo of a {age}-year-old clean-shaven {eth} man, {hair}, {STYLE}", True, False, age
                n += 1
    for eth in ETHNICITIES:
        for age in WOMEN_AGES:
            yield n, f"close-up portrait photo of a {age}-year-old {eth} woman, shoulder-length hair, {STYLE}", False, False, age
            n += 1


def _priority(item):
    """
    Generation order: one clean-shaven man per ethnicity and age, then the
    women, then the second clean-shaven variants, then bearded men. A run cut
    short still covers every ethnicity and age.
    """
    n, prompt, male, beard, _ = item
    if male and not beard:
        second = any(h in prompt for h in (CLEAN_HAIR_YOUNG[1], CLEAN_HAIR_OLD[1]))
        return (2, n) if second else (0, n)
    return (1, n) if not male else (3, n)


# ---- generate -------------------------------------------------------------------------------


def generate(args):
    import torch
    from diffusers import AutoencoderKL, LCMScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    kw = dict(cache_dir=args.cache)
    # Component by component, exactly as export_profile_models.py loads them, so the
    # same cached files serve both tools.
    fp16 = dict(variant="fp16", use_safetensors=True, **kw)
    pipe = StableDiffusionInpaintPipeline(
        vae=AutoencoderKL.from_pretrained(SD_REPO, subfolder="vae", torch_dtype=torch.float32, **fp16),
        text_encoder=CLIPTextModel.from_pretrained(SD_REPO, subfolder="text_encoder", dtype=torch.float32, **fp16),
        tokenizer=CLIPTokenizer.from_pretrained(SD_REPO, subfolder="tokenizer", **kw),
        unet=UNet2DConditionModel.from_pretrained(SD_REPO, subfolder="unet", torch_dtype=torch.float32, **fp16),
        scheduler=LCMScheduler.from_pretrained(SD_REPO, subfolder="scheduler", **kw),
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False,
    )
    pipe.load_lora_weights(LCM_REPO, weight_name="pytorch_lora_weights.safetensors", adapter_name="lcm", **kw)
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    pipe.set_progress_bar_config(disable=True)
    black = Image.new("RGB", (512, 512), (0, 0, 0))
    full = Image.new("L", (512, 512), 255)
    items = list(portraits())
    meta = [dict(id=n, prompt=p, male=m, beard=b, age=a) for n, p, m, b, a in items]
    (out / "portraits.json").write_text(json.dumps(meta, indent=1))
    done = 0
    for n, prompt, male, beard, age in sorted(items, key=_priority):
        if args.limit and done >= args.limit:
            break
        if args.only_clean and (not male or beard):
            continue
        done += 1
        path = out / f"donor_{n:03d}.png"
        if path.exists():
            continue
        g = torch.Generator().manual_seed(args.seed + n)
        with torch.no_grad():
            img = pipe(prompt=prompt, image=black, mask_image=full, num_inference_steps=args.steps,
                       guidance_scale=1.0, strength=1.0, generator=g).images[0]
        img.save(path)
        print(f"{n:3d} {prompt[:90]}", flush=True)


# ---- build ----------------------------------------------------------------------------------

# Facial-hair regions in the 128 px ArcFace layout, the same ones the app's FacialHair uses.
_BEARD = ((50, 78, 76, 88), (52, 76, 104, 120), (26, 38, 92, 110), (90, 102, 92, 110))
_CHEEKS = ((32, 46, 58, 70), (82, 96, 58, 70))


def _hair_score(rgb128):
    import cv2
    import numpy as np

    y = rgb128.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    hp = y - cv2.GaussianBlur(y, (0, 0), 1.0)

    def stats(rects):
        v = np.concatenate([y[y0:y1, x0:x1].ravel() for x0, x1, y0, y1 in rects])
        h = np.concatenate([hp[y0:y1, x0:x1].ravel() for x0, x1, y0, y1 in rects])
        return v.mean(), h.std()

    bm, bt = stats(_BEARD)
    cm, ct = stats(_CHEEKS)
    dark = (cm - bm) / max(cm, 1.0)
    texture = float(np.log(max(bt, 0.3) / max(ct, 0.3)))
    return dark * 3 + texture


_FFHQ = ((0.37691676, 0.46864664), (0.62285697, 0.46912813), (0.50123859, 0.61331904),
         (0.39308822, 0.72541100), (0.61150205, 0.72490465))


def _lab(rgb):
    """sRGB 0..255 to CIE L*a*b* (D65), the same formulas as the app's ImageOps.rgbToLab."""
    import numpy as np

    x = rgb / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _skin_tone(img_bgr, kps, parser):
    """L*a*b* of the lit skin above the nose tip in the FFHQ 512 layout, exactly as the app's SkinTone."""
    import cv2
    import numpy as np

    ffhq = np.array(_FFHQ, np.float32) * 512
    m, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), ffhq, method=cv2.LMEDS)
    crop = cv2.warpAffine(img_bgr, m, (512, 512), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    rgb = crop[:, :, ::-1].astype(np.float64)
    blob = ((rgb / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    labels = parser.run(None, {parser.get_inputs()[0].name: blob})[0][0].argmax(0)
    eye_y = (ffhq[0][1] + ffhq[1][1]) / 2
    nose_y = ffhq[2][1]
    ys = np.arange(512)[:, None].repeat(512, 1)
    sel = (labels == 1) & (ys >= eye_y - 0.6 * abs(nose_y - eye_y)) & (ys <= nose_y)
    if sel.sum() < 150:
        return None
    lab = _lab(rgb)[sel]
    lightness = np.sort(lab[:, 0])[int((len(lab) - 1) * 0.7)]
    lit = lab[lab[:, 0] >= np.sort(lab[:, 0])[len(lab) // 2]]
    return np.array([lightness, np.median(lit[:, 1]), np.median(lit[:, 2])])


def build(args):
    import cv2
    import numpy as np
    import onnxruntime as ort

    sys.path[:0] = [args.insightface] if args.insightface else []
    from insightface.model_zoo.scrfd import SCRFD
    from insightface.utils import face_align

    out = Path(args.out)
    models = Path(args.models)
    providers = ["CPUExecutionProvider"]
    det = SCRFD(str(models / "det_10g.onnx"), session=ort.InferenceSession(str(models / "det_10g.onnx"), providers=providers))
    det.prepare(-1, input_size=(640, 640), det_thresh=0.5)
    rec = ort.InferenceSession(str(models / "w600k_r50.onnx"), providers=providers)
    ga = ort.InferenceSession(str(models / "genderage.onnx"), providers=providers)
    parser = ort.InferenceSession(str(models / "bisenet_resnet_34.onnx"), providers=providers)
    drop = {int(x) for x in args.drop.split(",") if x.strip()} if args.drop else set()

    meta = json.loads((out / "portraits.json").read_text())
    kept, tiles = [], []
    for m in meta:
        path = out / f"donor_{m['id']:03d}.png"
        if not path.exists():
            continue
        # Close-up portraits fill the frame, which the detector was not trained on: pad them.
        raw = cv2.imread(str(path))
        pad = raw.shape[0] // 2
        img = cv2.copyMakeBorder(raw, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        boxes, kpss = det.detect(img, max_num=0)
        reason = None
        if len(boxes) != 1:
            reason = f"{len(boxes)} faces"
        else:
            box, kps = boxes[0], kpss[0]
            size = max(box[2] - box[0], box[3] - box[1])
            # Frontal check from the keypoints: the nose sits between the eyes.
            eye_dx = kps[1][0] - kps[0][0]
            yaw_ratio = abs((kps[2][0] - (kps[0][0] + kps[1][0]) / 2) / max(eye_dx, 1.0))
            w, h = box[2] - box[0], box[3] - box[1]
            centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            crop, _ = face_align.transform(img, centre, 96, 96 / (max(w, h) * 1.5), 0)
            p = ga.run(None, {ga.get_inputs()[0].name: cv2.dnn.blobFromImage(crop, 1.0, (96, 96), (0, 0, 0), swapRB=True)})[0][0]
            e = np.exp(p[:2] - p[:2].max())
            p_male = float(e[1] / e.sum())
            aligned112 = face_align.norm_crop(img, kps, 112)
            blob = ((aligned112[:, :, ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
            emb = rec.run(None, {rec.get_inputs()[0].name: blob})[0][0]
            emb = emb / np.linalg.norm(emb)
            aligned128, _ = face_align.norm_crop2(img, kps, 128)
            hair = _hair_score(aligned128[:, :, ::-1])
            skin = _skin_tone(img, kps, parser)
            if size < 180:
                reason = f"face {size:.0f} px"
            elif yaw_ratio > 0.3:
                reason = "turned too far"
            elif m["male"] and p_male < 0.8 or not m["male"] and p_male > 0.2:
                reason = f"gender {p_male:.2f}"
            elif m["beard"] and hair < args.beard_min:
                # Grey and white beards are lighter than the skin, so the floor is low;
                # the contact sheet is the real check.
                reason = f"beard {hair:.2f}"
            elif not m["beard"] and m["male"] and hair > args.beard_max_clean:
                reason = f"not clean-shaven {hair:.2f}"
            elif skin is None:
                reason = "no skin visible"
            elif m["id"] in drop:
                reason = "dropped by review"
        label = f"{m['id']} " + (reason or "ok")
        tiles.append((cv2.resize(raw, (160, 160)), label, reason is None))
        if reason is None:
            kept.append(dict(m, p_male=round(p_male, 3), hair=round(float(hair), 3), skin=[round(float(v), 2) for v in skin], embedding=emb))
        else:
            print(f"skip {m['id']:3d}: {reason}")

    # Identical twins are useless as donors: drop near-duplicates.
    unique = []
    for d in kept:
        if all(float(np.dot(d["embedding"], u["embedding"])) < 0.6 for u in unique):
            unique.append(d)
    with open(args.bank, "wb") as f:
        f.write(b"PKDN")
        f.write(struct.pack("<III", 2, len(unique), 512))
        for d in unique:
            flags = (1 if d["male"] else 0) | (2 if d["beard"] else 0)
            f.write(struct.pack("<BBH", flags, int(d["age"]), 0))
            f.write(struct.pack("<3f", *d["skin"]))
            f.write(np.asarray(d["embedding"], "<f4").tobytes())
    (out / "donors.json").write_text(json.dumps([{k: v for k, v in d.items() if k != "embedding"} for d in unique], indent=1))
    cols = 12
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * 176, cols * 160, 3), 255, np.uint8)
    for i, (t, label, ok) in enumerate(tiles):
        y, x = (i // cols) * 176, (i % cols) * 160
        sheet[y + 16:y + 176, x:x + 160] = t
        cv2.putText(sheet, label[:26], (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 120, 0) if ok else (0, 0, 200), 1)
    cv2.imwrite(str(out / "donors_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    men = sum(1 for d in unique if d["male"])
    print(f"wrote {args.bank}: {len(unique)} donors ({men} men, {sum(1 for d in unique if d['beard'])} with beards)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="render the portraits")
    g.add_argument("--out", required=True)
    g.add_argument("--cache", default=None)
    g.add_argument("--steps", type=int, default=8)
    g.add_argument("--seed", type=int, default=20261211)
    g.add_argument("--limit", type=int, default=0, help="only the first N portraits")
    g.add_argument("--only-clean", action="store_true", help="only the clean-shaven men")
    b = sub.add_parser("build", help="check and embed the portraits, write the bank")
    b.add_argument("--out", required=True)
    b.add_argument("--models", required=True)
    b.add_argument("--bank", required=True)
    b.add_argument("--insightface", default=None, help="extra path to import insightface from")
    b.add_argument("--beard-min", type=float, default=-1.0)
    b.add_argument("--beard-max-clean", type=float, default=0.45)
    b.add_argument("--drop", default="", help="comma-separated portrait numbers to leave out after review")
    args = ap.parse_args()
    generate(args) if args.cmd == "generate" else build(args)


if __name__ == "__main__":
    main()
