#!/usr/bin/env python3
"""Checks the Kotlin pipeline's model stages against the reference InsightFace
implementation, photo by photo.

  ./gradlew :core:componentDump -Pmodels=models -Pdump="out/dump source.jpg a.jpg b.jpg"
  python3 tools/compare_reference.py out/dump models

For every face the Kotlin side found it reports the matching reference face's
box overlap, keypoint and landmark error, pose difference, ArcFace cosine
between the two embeddings, and gender/age agreement. For the largest face of
each photo it also compares the aligned 128 crop with InsightFace's
norm_crop2 and re-runs inswapper_128 on the Kotlin crop, which must reproduce
the Kotlin output.

Needs: insightface (0.7.x), onnxruntime, opencv-python, numpy. The models
folder must hold the buffalo_l files and inswapper_128.onnx.
"""

import json
import os
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_f32(path, shape=None):
    a = np.fromfile(path, dtype="<f4")
    return a.reshape(shape) if shape else a


def main():
    dump_dir, models = sys.argv[1], sys.argv[2]
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align

    root = os.path.join(dump_dir, "_insightface_root")
    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    link = os.path.join(root, "models", "buffalo_l")
    if not os.path.exists(link):
        os.makedirs(link)
        for f in ("det_10g.onnx", "w600k_r50.onnx", "genderage.onnx", "1k3d68.onnx"):
            os.symlink(os.path.abspath(os.path.join(models, f)), os.path.join(link, f))
    app = FaceAnalysis(name="buffalo_l", root=root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    swapper_path = os.path.join(models, "inswapper_128.onnx")
    emap = numpy_helper.to_array(onnx.load(swapper_path).graph.initializer[-1])
    swapper = ort.InferenceSession(swapper_path, providers=["CPUExecutionProvider"])
    source = load_f32(os.path.join(dump_dir, "source_embedding.f32"))
    latent = (source.reshape(1, -1) @ emap)
    latent /= np.linalg.norm(latent)

    dump = json.load(open(os.path.join(dump_dir, "dump.json")))
    worst = {"cos": 1.0, "kps": 0.0, "yaw": 0.0, "swap": 0.0}
    for entry in dump["images"]:
        path = entry["file"]
        img = cv2.imread(path)
        ref = app.get(img)
        name = os.path.basename(path)
        print(f"\n{name}: kotlin {len(entry['faces'])} faces, reference {len(ref)} faces")
        for k, f in enumerate(entry["faces"]):
            box = f["box"]
            best = max(ref, key=lambda r: iou(box, r.bbox), default=None)
            if best is None or iou(box, best.bbox) < 0.3:
                print(f"  face {k}: box {np.round(box).astype(int).tolist()} score {f['score']:.2f} pass {f['pass']} "
                      f"yaw {f['yaw']:.0f}: no reference match (reference missed it, or a Kotlin false positive)")
                continue
            size = max(box[2] - box[0], box[3] - box[1])
            kps_err = np.abs(np.array(f["kps"]).reshape(5, 2) - best.kps).mean() / size
            emb = np.array(f["embedding"], dtype=np.float32)
            cos = float(np.dot(emb, best.normed_embedding))
            pitch, yaw, roll = best.pose
            lm_err = ""
            if f["lm68"]:
                lm = np.array(f["lm68"]).reshape(68, 3)[:, :2]
                lm_err = f" lm68 {np.abs(lm - best.landmark_3d_68[:, :2]).mean() / size * 100:.1f}%"
            print(f"  face {k}: size {size:.0f} IoU {iou(box, best.bbox):.3f} kps {kps_err * 100:.1f}% "
                  f"score {f['score']:.2f}/{best.det_score:.2f}{lm_err} | pose kotlin y{f['yaw']:.0f} p{f['pitch']:.0f} r{f['roll']:.0f} "
                  f"ref y{yaw:.0f} p{pitch:.0f} r{roll:.0f} | embedding cos {cos:.3f} | "
                  f"male {f['male']:.2f}/{'M' if best.gender else 'F'} age {f['age']:.0f}/{best.age}")
            worst["cos"] = min(worst["cos"], cos)
            worst["kps"] = max(worst["kps"], kps_err)
            if abs(roll) < 20:
                worst["yaw"] = max(worst["yaw"], abs(f["yaw"] - yaw))

        stem = os.path.splitext(name)[0]
        crop_path = os.path.join(dump_dir, stem + ".crop.f32")
        if not os.path.exists(crop_path):
            continue
        crop = load_f32(crop_path, (3, 128, 128))
        kotlin_swap = load_f32(os.path.join(dump_dir, stem + ".swap.f32"), (3, 128, 128))
        main = max(entry["faces"], key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
        ref_crop, _ = face_align.norm_crop2(img, np.array(main["kps"], dtype=np.float32).reshape(5, 2), 128)
        ref_crop = ref_crop[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)  # BGR HWC -> RGB CHW
        crop_diff = np.abs(ref_crop - crop).mean()
        pred = swapper.run(None, {"target": (crop / 255.0)[None].astype(np.float32), "source": latent.astype(np.float32)})[0][0]
        swap_diff = np.abs(np.clip(pred * 255, 0, 255) - kotlin_swap).mean()
        worst["swap"] = max(worst["swap"], swap_diff)
        print(f"  128 crop vs norm_crop2: mean |diff| {crop_diff:.2f} (0..255; anti-aliasing makes small faces differ) | "
              f"inswapper on the same crop: mean |diff| {swap_diff:.4f}")

    print(f"\nworst embedding cosine {worst['cos']:.3f}, worst keypoint error {worst['kps'] * 100:.1f}% of face size, "
          f"worst yaw difference (roll < 20) {worst['yaw']:.0f} deg, worst swap difference {worst['swap']:.4f}")


if __name__ == "__main__":
    main()
