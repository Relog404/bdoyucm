#!/usr/bin/env python3
"""Prepare compact working copies of the source GLB models.

The original Dropbox models ship with 4K/8K PNG textures (215 MB total).
This script rewrites the GLB buffers with downscaled JPEG/PNG textures so that
Blender / three.js can load them quickly and the results stay small enough to
ship in the repository.

Usage:
    python3 tools/prepare_assets.py <SWATOWEC.glb> <ak-74m.glb> <out_dir>
"""
import io
import json
import os
import struct
import sys

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def read_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, ver, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", "not a GLB"
    off = 12
    jlen, jtype = struct.unpack_from("<II", data, off)
    off += 8
    js = json.loads(data[off:off + jlen])
    off += jlen
    blen, btype = struct.unpack_from("<II", data, off)
    off += 8
    bin_ = data[off:off + blen]
    return js, bin_


def write_glb(path, js, bin_):
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    bb = bin_ + b"\x00" * ((4 - len(bin_) % 4) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bb)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A))
        f.write(jb)
        f.write(struct.pack("<II", len(bb), 0x004E4942))
        f.write(bb)


def shrink_image(raw, max_size, keep_alpha=False, quality=86):
    im = Image.open(io.BytesIO(raw))
    im.load()
    w, h = im.size
    if max(w, h) > max_size:
        s = max_size / float(max(w, h))
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    out = io.BytesIO()
    has_alpha = im.mode in ("RGBA", "LA") and keep_alpha
    if has_alpha:
        im.save(out, format="PNG", optimize=True)
        return out.getvalue(), "image/png"
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.save(out, format="JPEG", quality=quality, optimize=True, subsampling=1)
    return out.getvalue(), "image/jpeg"


def classify_images(js):
    """Find which glTF images are base colour / normal / ORM / emissive (and which need alpha)."""
    roles = {}
    for mi, mat in enumerate(js.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        alpha = mat.get("alphaMode", "OPAQUE") != "OPAQUE"
        for key, role in (("baseColorTexture", "base"), ("metallicRoughnessTexture", "orm")):
            if key in pbr:
                src = js["textures"][pbr[key]["index"]]["source"]
                roles.setdefault(src, set()).add(role)
                if alpha and key == "baseColorTexture":
                    roles[src].add("alpha")
        for key, role in (("normalTexture", "normal"), ("occlusionTexture", "orm"),
                          ("emissiveTexture", "emissive")):
            if key in mat:
                src = js["textures"][mat[key]["index"]]["source"]
                roles.setdefault(src, set()).add(role)
    return roles


def process(src_path, dst_path, max_base, max_aux, keep_alpha_all=False):
    js, bin_ = read_glb(src_path)
    roles = classify_images(js)
    views = js["bufferViews"]
    # extract every bufferView payload in order
    payloads = []
    for bv in views:
        start = bv.get("byteOffset", 0)
        payloads.append(bytearray(bin_[start:start + bv["byteLength"]]))
    for img_i, img in enumerate(js.get("images", [])):
        bv_i = img["bufferView"]
        raw = bytes(payloads[bv_i])
        r = roles.get(img_i, set())
        if r & {"base", "emissive"}:
            raw2, mime = shrink_image(raw, max_base, keep_alpha=keep_alpha_all or ("alpha" in r))
        elif r & {"normal"}:
            raw2, mime = shrink_image(raw, max_aux, keep_alpha=False, quality=92)
        else:
            raw2, mime = shrink_image(raw, max_aux, keep_alpha=False, quality=86)
        payloads[bv_i] = bytearray(raw2)
        img["mimeType"] = mime
        print(f"  image {img_i} ({','.join(sorted(r)) or 'other'}): {len(raw)//1024} KB -> {len(raw2)//1024} KB ({mime})")
    # rebuild the binary buffer
    out = bytearray()
    for bv, pl in zip(views, payloads):
        pad = (4 - len(out) % 4) % 4
        out += b"\x00" * pad
        bv["byteOffset"] = len(out)
        bv["byteLength"] = len(pl)
        out += pl
    pad = (4 - len(out) % 4) % 4
    out += b"\x00" * pad
    js["buffers"][0]["byteLength"] = len(out)
    write_glb(dst_path, js, bytes(out))
    print(f"{os.path.basename(dst_path)}: {os.path.getsize(dst_path)/1024/1024:.1f} MB")


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    swat, gun, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    print("SWAT operator:")
    process(swat, os.path.join(out_dir, "SWATOWEC_small.glb"), 1024, 1024)
    print("AK-74M:")
    process(gun, os.path.join(out_dir, "ak-74m_small.glb"), 2048, 1024)


if __name__ == "__main__":
    main()
