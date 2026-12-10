#!/usr/bin/env python3
"""Builds the face test set: downloads freely licensed photos from Unsplash and
derives the cases real photos rarely cover on demand (heavy roll, low light,
tiny faces).

  python3 tools/fetch_testset.py                 # writes testset/images + testset/manifest.json
  python3 tools/fetch_testset.py --no-download   # only rebuild the derived images

Every photo is under the Unsplash License (free to use and modify, no
permission needed); the manifest still credits each photographer. The images
are not committed: they show real people, and the anonymiser is the only
thing that should ever process them.

The photos were picked to cover the quality bar in the README: frontal,
three-quarter, full profile, looking up and down, rolled heads, glasses and
sunglasses, beards, hands, masks and face paint, low light, groups and crowds,
tiny faces, plus two animals that face detectors tend to mistake for people.

Needs Pillow and numpy.
"""

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageFilter

UA = "PikassoTestsetFetcher/1.0 (face anonymiser test fixtures)"
CDN = "https://images.unsplash.com/"
WIDTH = 2000
LICENCE = "Unsplash License (https://unsplash.com/license)"

# (photo id, CDN image path, category, note, photographer, Unsplash username)
# Categories drive the report: frontal, threeq, profile, up, down, roll, glasses,
# beard, mask, hand, group, crowd, lowlight, tiny, fullres, nonhuman.
PHOTOS = [
    ("P7ASbD-vHW8", "photo-1572509756260-d189f7d6558e", "frontal", "bearded man facing the camera, two people beside him", "JJ Jordan", "jjjordan"),
    ("AkJE6ZZUSLo", "photo-1588552777777-c10bc7175a5b", "frontal", "glasses, smiling, head tilted", "Gione Josh Jorquin", "gionejosh"),
    ("3KmgJ3-Iuto", "photo-1518287924895-5a1d0c1ce798", "frontal", "glasses, hair across the face", "Greg Kantra", "gregkantra"),
    ("_CSO9yi3fbU", "photo-1584694758976-94b0bbc1cf43", "threeq", "three-quarter view, freckles", "Altin Ferreira", "attiepatatie"),
    ("LZ7Io98GuRw", "photo-1582586745152-083e9f93445f", "threeq", "three-quarter view, glasses, cap", "Yusuf Shamsudeen", "elasoshi"),
    ("VQRm94PV_20", "photo-1551253133-9c31671a2baa", "beard", "three-quarter view, moustache and beard, dark background", "JJ Jordan", "jjjordan"),
    ("QmDCGPnbLhg", "photo-1531724068258-b26e63873a33", "beard", "beard, smoke over the mouth", "Andre Guerra", "andredoesphoto"),
    ("uOnxXwB3KNE", "photo-1531095521189-e3b0fc888826", "lowlight", "black and white, deep shadows", "Jabari Timothy", "jabari21"),
    ("A25sCBl2JCs", "photo-1562361233-2c977823327f", "profile", "full profile, hair blowing over the face, backlit", "Vadim Sadovski", "vadimsadovski"),
    ("Ji8-hGno4rA", "photo-1580423759973-57a33122bf42", "profile", "profile, glasses, flower near the mouth", "Guilherme Stecanella", "guilhermestecanella"),
    ("kBlqlwbuxHU", "photo-1542587498-9808d287f836", "profile", "profile, glasses, beard, coloured light", "Mahdis Mousavi", "dissii"),
    ("LpIy3YxbDA4", "photo-1465391422195-6be887eb93a9", "profile", "profile in low light, hand at the ear", "Andrew Neel", "andrewtneel"),
    ("J-qS7KbOHWY", "photo-1564447350789-cddd6c318f3c", "up", "profile looking up", "Blake Cheek", "blakecheekk"),
    ("2EmLMaTshko", "photo-1547812374-17741c8f6365", "up", "looking up, sunglasses, backlit", "Alexandre Debiève", "alexkixa"),
    ("EOEH1bjAcSg", "photo-1584500495277-1e35f9354f94", "hand", "hands on the head, looking up", "Ella Arie", "ella_arie"),
    ("FfA1uTlRKNI", "photo-1578220154766-1c39bcecc1dc", "down", "looking down, close-up", "Tamara Bellis", "tamarabellis"),
    ("-RTT_sBji8U", "photo-1569339235754-14228772f415", "down", "looking down, glasses, holding a dog", "Valya Polishchuk", "romanivna13"),
    ("mT4OiPEbUZw", "photo-1581299894330-0ff5faf1529d", "down", "looking down, head covering", "Febrian Zakaria", "febrianzakaria"),
    ("keNdmwAyzl4", "photo-1553369415-3928d9f6735f", "down", "two faces, glasses, looking down", "Helena Lopes", "wildlittlethingsphoto"),
    ("5mmNz49oQ2A", "photo-1538090110374-37686ab3f231", "hand", "hand in front of the face, glasses", "Isaac Castillejos", "chack622"),
    ("PbF_KzTNw1E", "photo-1542595608-735a52535022", "hand", "hand shading the eyes", "Brooke Cagle", "brookecagle"),
    ("b_T2nTaBaps", "photo-1493809827277-90e70b516f3e", "hand", "hands and goggles over the eyes", "Mohammad Metri", "mohammadmetri"),
    ("OxPuMO3zQ9s", "photo-1566204580788-1437e545bb36", "hand", "hand in the hair, glasses, head tilted", "Miguel Dominguez", "migueldominguez"),
    ("ThUbfKvmZWI", "photo-1564559450151-413b6ff9cc81", "hand", "sunflower covering half the face, glasses", "Sunny Ng", "sunnysmng"),
    ("gj80u3CgKvM", "photo-1548189797-82c6a7cb85d2", "mask", "scarf over nose and mouth", "Alesia Kazantceva", "saltnstreets"),
    ("uG5IIOXRyIY", "photo-1586470208442-67c5c1abbc78", "mask", "decorative mask over half the face", "Vitaliy Zalishchyker", "zalishchyker"),
    ("OjffNmVYBpE", "photo-1572535594155-4d26bc683b9e", "mask", "full face paint", "Joackim Weiler", "joackimweiler"),
    ("zBG29d6Z98I", "photo-1553034132-0234e7dd7a57", "crowd", "protest crowd, many small and turned faces", "Harrison Moore", "moorecreative"),
    ("_BfG3aGhKmI", "photo-1552395599-0aced1169753", "group", "crowd holding signs", "Jonathan Kemper", "jupp"),
    ("iZYJzBWXfYA", "photo-1569060368746-4b99609d49d8", "group", "crowd, partly hidden faces", "Markus Spiske", "markusspiske"),
    ("ssC6HHt6YEc", "photo-1559738140-1deb5cace01b", "group", "profile with sunglasses, crowd behind", "Nico Roicke", "muskelberg"),
    ("r077pfFsdaU", "photo-1463852247062-1bbca38f7805", "nonhuman", "gorilla: detector false-positive check", "Kelly Sikkema", "kellysikkema"),
    ("0eKR4M2uuL8", "photo-1532800823423-4190be17792c", "nonhuman", "dog: detector false-positive check", "Joseph Keil", "sephkeil"),
]

# Downloaded at the photographer's original resolution (26 MP), to exercise the
# large-image paths a phone camera produces.
FULL_RES = [("AkJE6ZZUSLo", "fullres", "original 4160x6240 resolution")]

# Derived cases: (output name, source photo id, operation, category)
DERIVED = [
    ("roll_plus45.jpg", "P7ASbD-vHW8", ("rotate", 45), "roll"),
    ("roll_minus45.jpg", "P7ASbD-vHW8", ("rotate", -45), "roll"),
    ("roll_plus90.jpg", "3KmgJ3-Iuto", ("rotate", 90), "roll"),
    ("roll_180.jpg", "_CSO9yi3fbU", ("rotate", 180), "roll"),
    ("lowlight_frontal.jpg", "P7ASbD-vHW8", ("dark", 0.18), "lowlight"),
    ("lowlight_group.jpg", "_BfG3aGhKmI", ("dark", 0.22), "lowlight"),
    ("tiny_faces.jpg", "_BfG3aGhKmI", ("tiny", 4000), "tiny"),
]


def fetch(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503):
                raise
            time.sleep(10 * (attempt + 1))
        except urllib.error.URLError:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("download keeps failing: " + url)


def file_name(pid, category, suffix=""):
    return f"{category}_{pid}{suffix}.jpg"


def entry(pid, category, note, author, user, name):
    return {
        "file": name, "category": category, "note": note,
        "source": f"https://unsplash.com/photos/{pid}",
        "licence": LICENCE, "author": f"{author} (unsplash.com/@{user})",
    }


def download(out_dir):
    entries = []
    by_id = {p[0]: p for p in PHOTOS}
    jobs = [(p, WIDTH, "") for p in PHOTOS] + [
        ((pid, by_id[pid][1], cat, note, by_id[pid][4], by_id[pid][5]), 0, "_full") for pid, cat, note in FULL_RES
    ]
    for (pid, path, category, note, author, user), width, suffix in jobs:
        name = file_name(pid, category, suffix)
        target = os.path.join(out_dir, name)
        if not os.path.exists(target):
            query = f"?w={width}&q=92&fm=jpg&fit=max" if width else "?q=95&fm=jpg"
            data = fetch(CDN + path + query)
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.save(target, quality=95)  # re-encoded: no metadata travels with the fixture
            print("saved", name, img.size)
        entries.append(entry(pid, category, note, author, user, name))
    return entries


def derive(out_dir, entries):
    by_id = {p[0]: p for p in PHOTOS}
    rng = np.random.default_rng(7)
    for name, src_id, (op, arg), category in DERIVED:
        pid, _, src_cat, _, author, user = by_id[src_id]
        src = os.path.join(out_dir, file_name(pid, src_cat))
        if not os.path.exists(src):
            print("skipping", name, "- source missing", file=sys.stderr)
            continue
        img = Image.open(src).convert("RGB")
        if op == "rotate":
            out = img.rotate(arg, resample=Image.BICUBIC, expand=True, fillcolor=(128, 128, 128))
        elif op == "dark":
            a = np.asarray(img).astype(np.float32) / 255.0
            a = np.power(a, 1.6) * arg  # underexposed
            a = a + rng.normal(0, 0.012, a.shape)  # sensor noise once pushed
            out = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
        elif op == "tiny":
            # The crowd shrunk into a big plain canvas: faces end up around 40-60 px.
            canvas = Image.new("RGB", (arg, int(arg * 0.75)), (96, 110, 100))
            small = img.copy()
            small.thumbnail((arg // 2, arg // 2), Image.LANCZOS)
            canvas.paste(small, (arg // 4, int(arg * 0.75) // 4))
            out = canvas.filter(ImageFilter.GaussianBlur(0.3))
        else:
            raise ValueError(op)
        out.save(os.path.join(out_dir, name), quality=94)
        e = entry(pid, category, f"derived from {file_name(pid, src_cat)}: {op} {arg}", author, user, name)
        entries.append(e)
        print("derived", name)
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="testset")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.json")
    if args.no_download and os.path.exists(manifest_path):
        entries = [e for e in json.load(open(manifest_path))["images"] if not e["note"].startswith("derived")]
    else:
        entries = download(img_dir)
    entries = derive(img_dir, entries)
    with open(manifest_path, "w") as f:
        json.dump({"images": entries}, f, indent=1, ensure_ascii=False)
    print(len(entries), "images in", manifest_path)


if __name__ == "__main__":
    main()
