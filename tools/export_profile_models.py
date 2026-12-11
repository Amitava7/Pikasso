#!/usr/bin/env python3
"""Builds the optional profile renderer: diffusion inpainting for faces that
InSwapper cannot handle (full profiles, steep pitch).

  python3 tools/export_profile_models.py --out models/            # ~10 min, ~2.5 GB download
  python3 tools/export_profile_models.py --out models/ --check face.png

Writes into --out:

  profile_unet.onnx          Stable Diffusion 1.5 inpainting UNet (9 channels) with
                             IP-Adapter-FaceID attention and LCM-LoRA merged in.
                             Inputs: sample [B,9,64,64], timestep [1], text_embeds [B,77,768],
                             faceid_tokens [B,4,768]. Weights are stored as fp16 (one file
                             under the 2 GB protobuf limit) and cast to fp32 when the session
                             loads, so every execution provider computes in fp32.
  profile_vae_encoder.onnx   image [1,3,512,512] in -1..1 -> scaled latents [1,4,64,64]
  profile_vae_decoder.onnx   scaled latents -> image in -1..1
  profile_faceid_proj.onnx   ArcFace embedding [B,512] (L2-normalised, the same w600k_r50
                             model the app uses) -> identity tokens [B,4,768]
  profile_prompts.bin        CLIP text embeddings of the fixed prompts, one per
                             gender / age / beard / view combination (see PROMPTS below).
                             The phone never tokenises text, so no text encoder ships.

The app loads these from a folder ("Models", then "Load from a folder"). Licences:
Stable Diffusion 1.5 is CreativeML OpenRAIL-M; IP-Adapter-FaceID is for
non-commercial research only (it is trained on InsightFace embeddings);
LCM-LoRA is OpenRAIL++.

Needs: torch (CPU is fine), diffusers>=0.30, transformers, peft, safetensors,
onnx, numpy, and for --check also onnxruntime and Pillow. Downloads are cached
in --cache (default: the Hugging Face cache). Peak memory is about 10 GB.
"""

import argparse
import gc
import os
import struct
import sys
import tempfile
from pathlib import Path

SD_REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"
FACEID_REPO = "h94/IP-Adapter-FaceID"
FACEID_WEIGHTS = "ip-adapter-faceid_sd15.bin"
FACEID_LORA = "ip-adapter-faceid_sd15_lora.safetensors"
LCM_REPO = "latent-consistency/lcm-lora-sdv1-5"

SIZE = 512
TOKENS = 77
DIM = 768

GENDERS = ("man", "woman", "person")
AGES = ("child", "teen", "young", "middle", "old")
BEARDS = ("none", "beard")
VIEWS = ("profile", "threeq", "up", "down")

_SUBJECT = {
    ("man", "child"): "boy", ("woman", "child"): "girl", ("person", "child"): "child",
    ("man", "teen"): "teenage boy", ("woman", "teen"): "teenage girl", ("person", "teen"): "teenager",
    ("man", "young"): "young man", ("woman", "young"): "young woman", ("person", "young"): "young adult",
    ("man", "middle"): "middle-aged man", ("woman", "middle"): "middle-aged woman", ("person", "middle"): "middle-aged person",
    ("man", "old"): "elderly man", ("woman", "old"): "elderly woman", ("person", "old"): "elderly person",
}
_VIEW = {
    "profile": "side profile view",
    "threeq": "three-quarter view",
    "up": "head tilted up, looking up",
    "down": "head tilted down, looking down",
}
NEGATIVE = "cartoon, painting, illustration, 3d render, deformed, distorted face, extra eyes, blurry, low quality"


def prompt_text(gender, age, beard, view):
    subject = _SUBJECT[(gender, age)]
    hair = ", with a beard" if beard == "beard" else ""
    return f"photo of a {subject}{hair}, {_VIEW[view]}, natural skin texture, realistic face, sharp focus, high quality"


def prompt_keys():
    for g in GENDERS:
        for a in AGES:
            for b in BEARDS:
                if b == "beard" and (g == "woman" or a == "child"):
                    continue
                for v in VIEWS:
                    yield f"{g}|{a}|{b}|{v}", prompt_text(g, a, b, v)
    yield "negative", NEGATIVE


# ---- loading --------------------------------------------------------------------------


def load_pipeline(args):
    import torch
    from diffusers import AutoencoderKL, LCMScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    kw = dict(cache_dir=args.cache)
    print("loading Stable Diffusion 1.5 inpainting ...", flush=True)
    unet = UNet2DConditionModel.from_pretrained(SD_REPO, subfolder="unet", variant="fp16", use_safetensors=True, torch_dtype=torch.float32, **kw)
    vae = AutoencoderKL.from_pretrained(SD_REPO, subfolder="vae", variant="fp16", use_safetensors=True, torch_dtype=torch.float32, **kw)
    text = CLIPTextModel.from_pretrained(SD_REPO, subfolder="text_encoder", variant="fp16", use_safetensors=True, dtype=torch.float32, **kw)
    tok = CLIPTokenizer.from_pretrained(SD_REPO, subfolder="tokenizer", **kw)
    sched = LCMScheduler.from_pretrained(SD_REPO, subfolder="scheduler", **kw)
    pipe = StableDiffusionInpaintPipeline(
        vae=vae, text_encoder=text, tokenizer=tok, unet=unet, scheduler=sched,
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False,
    )
    adapters, weights = [], []
    if not args.no_lcm:
        print("merging LCM-LoRA ...", flush=True)
        pipe.load_lora_weights(LCM_REPO, adapter_name="lcm", **kw)
        adapters.append("lcm"); weights.append(1.0)
    if args.faceid_lora:
        print("merging the FaceID LoRA ...", flush=True)
        pipe.load_lora_weights(FACEID_REPO, weight_name=FACEID_LORA, adapter_name="faceid", **kw)
        adapters.append("faceid"); weights.append(args.faceid_lora_scale)
    if adapters:
        pipe.set_adapters(adapters, adapter_weights=weights)
        pipe.fuse_lora(adapter_names=adapters)
        pipe.unload_lora_weights()
    print("loading IP-Adapter-FaceID ...", flush=True)
    pipe.load_ip_adapter(FACEID_REPO, subfolder=None, weight_name=FACEID_WEIGHTS, image_encoder_folder=None, **kw)
    pipe.set_ip_adapter_scale(args.ip_scale)
    pipe.unet.eval(); pipe.vae.eval(); pipe.text_encoder.eval()
    return pipe


# ---- exports --------------------------------------------------------------------------


def export_prompts(pipe, path):
    import torch

    entries = list(prompt_keys())
    with torch.no_grad(), open(path, "wb") as f:
        f.write(b"PKPB")
        f.write(struct.pack("<IIII", 1, len(entries), TOKENS, DIM))
        for key, text in entries:
            ids = pipe.tokenizer(text, padding="max_length", max_length=TOKENS, truncation=True, return_tensors="pt").input_ids
            emb = pipe.text_encoder(ids)[0][0].float().numpy()
            assert emb.shape == (TOKENS, DIM), emb.shape
            k = key.encode("utf-8")
            f.write(struct.pack("<H", len(k)))
            f.write(k)
            f.write(emb.astype("<f4").tobytes())
    print(f"wrote {path} ({len(entries)} prompts)")


def _export(module, inputs, path, input_names, output_names, dynamic_axes, opset):
    import torch

    with torch.no_grad():
        torch.onnx.export(
            module, inputs, str(path), input_names=input_names, output_names=output_names,
            dynamic_axes=dynamic_axes, opset_version=opset, do_constant_folding=True, dynamo=False,
        )


def export_faceid_proj(unet, path, opset):
    import torch

    proj = unet.encoder_hid_proj.image_projection_layers[0]
    _export(proj, (torch.randn(1, 512),), path, ["embedding"], ["tokens"],
            {"embedding": {0: "batch"}, "tokens": {0: "batch"}}, opset)
    print(f"wrote {path}")


def export_vae(vae, out, opset):
    import torch

    scale = float(vae.config.scaling_factor)

    class Encoder(torch.nn.Module):
        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        def forward(self, image):
            return self.vae.encode(image).latent_dist.mean * scale

    class Decoder(torch.nn.Module):
        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        def forward(self, latents):
            return self.vae.decode(latents / scale).sample

    _export(Encoder(vae), (torch.randn(1, 3, SIZE, SIZE),), out / "profile_vae_encoder.onnx", ["image"], ["latents"], None, opset)
    _export(Decoder(vae), (torch.randn(1, 4, SIZE // 8, SIZE // 8),), out / "profile_vae_decoder.onnx", ["latents"], ["image"], None, opset)
    print(f"wrote VAE encoder and decoder (scaling factor {scale})")


def export_unet(pipe, path, opset):
    """Exports the UNet to a scratch folder (fp32, one file per tensor), then
    rewrites it as a single fp16-stored file. Takes the pipeline so the caller
    holds no reference to the 3.4 GB model while the conversion runs."""
    import shutil

    import torch

    class PassThrough(torch.nn.Module):
        """Stands in for the FaceID projection, which is exported on its own."""

        def forward(self, image_embeds):
            return image_embeds

    class Wrapped(torch.nn.Module):
        def __init__(self, unet):
            super().__init__()
            self.unet = unet
            self.unet.encoder_hid_proj = PassThrough()

        def forward(self, sample, timestep, text_embeds, faceid_tokens):
            return self.unet(
                sample, timestep, encoder_hidden_states=text_embeds,
                added_cond_kwargs={"image_embeds": [faceid_tokens.unsqueeze(1)]}, return_dict=False,
            )[0]

    h = SIZE // 8
    inputs = (torch.randn(1, 9, h, h), torch.tensor([999.0]), torch.randn(1, TOKENS, DIM), torch.randn(1, 4, DIM))
    raw_dir = Path(tempfile.mkdtemp(prefix="unet-raw-", dir=path.parent))
    raw = raw_dir / "unet.onnx"
    print("exporting the UNet (several minutes) ...", flush=True)
    _export(Wrapped(pipe.unet), inputs, raw, ["sample", "timestep", "text_embeds", "faceid_tokens"], ["noise_pred"],
            {"sample": {0: "batch"}, "text_embeds": {0: "batch"}, "faceid_tokens": {0: "batch"}, "noise_pred": {0: "batch"}}, opset)
    pipe.unet = None
    gc.collect()
    fp16_storage(raw, path)
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB)")


def fp16_storage(src, dst, min_elements=1024):
    """Rewrites an exported model as one file with its large fp32 initialisers
    stored as fp16, each with a Cast back to fp32 in front. The source weights
    are fp16 already, so nothing is lost; ONNX Runtime folds the casts when the
    session loads. Reads external tensors one at a time, so it needs about as
    much memory as the result (1.7 GB), not the 3.4 GB fp32 model."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    src = Path(src)
    model = onnx.load(str(src), load_external_data=False)
    g = model.graph
    casts, keep = [], []
    for init in g.initializer:
        n = 1
        for d in init.dims:
            n *= d
        if init.data_location == TensorProto.EXTERNAL:
            info = {e.key: e.value for e in init.external_data}
            dtype = helper.tensor_dtype_to_np_dtype(init.data_type)
            arr = np.fromfile(src.parent / info["location"], dtype=dtype, count=n, offset=int(info.get("offset", 0)))
            arr = arr.reshape(tuple(init.dims))
        else:
            arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and n >= min_elements:
            keep.append(numpy_helper.from_array(arr.astype(np.float16), init.name + "__f16"))
            casts.append(helper.make_node("Cast", [init.name + "__f16"], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        else:
            keep.append(numpy_helper.from_array(arr, init.name))
        del arr
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save_model(model, str(dst))


# ---- optional end-to-end check ----------------------------------------------------------


def lcm_timesteps(steps, train_steps=1000, origin_steps=50):
    """Same schedule as diffusers' LCMScheduler (and the app's Kotlin port)."""
    import numpy as np

    k = train_steps // origin_steps
    origin = (np.arange(1, origin_steps + 1) * k - 1)[::-1]
    idx = np.floor(np.linspace(0, origin_steps, num=steps, endpoint=False)).astype(np.int64)
    return [int(t) for t in origin[idx]]


def check(out, image_path, seed=1):
    """Inpaints the middle of a face crop with the exported models (ONNX Runtime)."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    img = Image.open(image_path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1.0
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    mask = ((((xx - SIZE / 2) / (SIZE * 0.26)) ** 2 + ((yy - SIZE / 2) / (SIZE * 0.34)) ** 2) <= 1.0).astype(np.float32)
    so = ort.SessionOptions()
    enc = ort.InferenceSession(str(out / "profile_vae_encoder.onnx"), so)
    dec = ort.InferenceSession(str(out / "profile_vae_decoder.onnx"), so)
    unet = ort.InferenceSession(str(out / "profile_unet.onnx"), so)
    proj = ort.InferenceSession(str(out / "profile_faceid_proj.onnx"), so)
    bank = read_prompts(out / "profile_prompts.bin")
    rng = np.random.default_rng(seed)
    ident = rng.standard_normal((1, 512)).astype(np.float32)
    ident /= np.linalg.norm(ident)
    tokens = proj.run(None, {"embedding": ident})[0]
    text = bank["man|young|none|profile"][None]
    masked = enc.run(None, {"image": x * (1.0 - mask)[None, None]})[0]
    m8 = mask.reshape(SIZE // 8, 8, SIZE // 8, 8).mean(axis=(1, 3))[None, None]
    m8 = (m8 >= 0.5).astype(np.float32)
    betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2
    ac = np.cumprod(1.0 - betas)
    latents = rng.standard_normal((1, 4, SIZE // 8, SIZE // 8)).astype(np.float32)
    ts = lcm_timesteps(6)
    for i, t in enumerate(ts):
        inp = np.concatenate([latents, m8, masked], axis=1).astype(np.float32)
        eps = unet.run(None, {"sample": inp, "timestep": np.array([t], np.float32), "text_embeds": text, "faceid_tokens": tokens})[0]
        prev = ts[i + 1] if i + 1 < len(ts) else -1
        a, ap = ac[t], (ac[prev] if prev >= 0 else 1.0)
        st = t * 10.0
        c_skip = 0.25 / (st * st + 0.25)
        c_out = st / (st * st + 0.25) ** 0.5
        x0 = (latents - (1 - a) ** 0.5 * eps) / a ** 0.5
        den = c_out * x0 + c_skip * latents
        latents = (ap ** 0.5 * den + (1 - ap) ** 0.5 * rng.standard_normal(den.shape)).astype(np.float32) if prev >= 0 else den.astype(np.float32)
    y = dec.run(None, {"latents": latents})[0][0]
    y = np.clip((y.transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype(np.uint8)
    res = Image.fromarray(y)
    path = out / "profile_check.png"
    side = Image.new("RGB", (SIZE * 2, SIZE))
    side.paste(img, (0, 0)); side.paste(res, (SIZE, 0))
    side.save(path)
    print(f"wrote {path}")


def read_prompts(path):
    import numpy as np

    with open(path, "rb") as f:
        assert f.read(4) == b"PKPB"
        _, count, tokens, dim = struct.unpack("<IIII", f.read(16))
        out = {}
        for _ in range(count):
            (n,) = struct.unpack("<H", f.read(2))
            key = f.read(n).decode("utf-8")
            out[key] = np.frombuffer(f.read(tokens * dim * 4), dtype="<f4").reshape(tokens, dim)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", default=None, help="Hugging Face download cache")
    ap.add_argument("--ip-scale", type=float, default=1.0, help="IP-Adapter-FaceID strength baked into the UNet")
    ap.add_argument("--no-lcm", action="store_true", help="export the plain UNet (then use 25+ steps with guidance)")
    ap.add_argument("--faceid-lora", action="store_true", help="also merge the FaceID LoRA (stronger identity)")
    ap.add_argument("--faceid-lora-scale", type=float, default=0.6)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--only", choices=["prompts", "proj", "vae", "unet"], help="export just one part")
    ap.add_argument("--check", metavar="FACE_IMAGE", help="after exporting, inpaint this face crop as a smoke test")
    ap.add_argument("--convert", metavar="RAW_ONNX", help="only rewrite an already exported fp32 UNet as profile_unet.onnx")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.convert:
        fp16_storage(args.convert, args.out / "profile_unet.onnx")
        print(f"wrote {args.out / 'profile_unet.onnx'}")
        return 0
    if not (args.check and args.only is None and (args.out / "profile_unet.onnx").exists()):
        pipe = load_pipeline(args)
        parts = [args.only] if args.only else ["prompts", "proj", "vae", "unet"]
        if "prompts" in parts:
            export_prompts(pipe, args.out / "profile_prompts.bin")
        if "proj" in parts:
            export_faceid_proj(pipe.unet, args.out / "profile_faceid_proj.onnx", args.opset)
        if "vae" in parts:
            export_vae(pipe.vae, args.out, args.opset)
        if "unet" in parts:
            pipe.text_encoder = None
            pipe.vae = None
            gc.collect()
            export_unet(pipe, args.out / "profile_unet.onnx", args.opset)
    if args.check:
        check(args.out, args.check)


if __name__ == "__main__":
    sys.exit(main())
