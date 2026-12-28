"""Optional frozen Reader V3/V4 inference on verified slabs. Requires PyTorch."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import windows
from .inputs import manifest, verified


def weights(root, version, device):
    key = f"models/reader-v{version}.pth"
    verified(root, key, manifest()[key])
    # Reader V4 includes NumPy scalars in its training metadata.
    with torch.serialization.safe_globals(
        [
            np.dtype,
            np._core.multiarray.scalar,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
            type(np.dtype("int64")),
        ]
    ):
        data = torch.load(root / key, weights_only=True, map_location="cpu")
    if data["config"]["patch_size"] != [17, 384, 384]:
        raise ValueError(key)
    return {
        k: v.to(device) for k, v in data["model"].items() if ".all_modules." not in k
    }


def predict(w, x):
    def params(prefix):
        return w[prefix + ".weight"], w.get(prefix + ".bias")

    def norm(x, key):
        return F.instance_norm(x, weight=w[key + ".weight"], bias=w[key + ".bias"])

    def conv(x, key, stride=1):
        return norm(
            F.conv2d(x, *params(key + ".conv"), stride=stride, padding=1), key + ".norm"
        )

    for i in (0, 3):
        key = "depth_fusion.features."
        x = F.leaky_relu(
            norm(F.conv3d(x, *params(key + str(i)), padding=1), key + str(i + 1))
        )
    att = F.conv3d(x, *params("depth_fusion.attention_logits")).float().softmax(2)
    x = torch.cat(((x * att.to(x.dtype)).sum(2), x.amax(2)), 1)
    enc = "network.shared_encoder."
    x = F.leaky_relu(conv(x, enc + "stem.convs.0"))
    skips = []
    for i, count in enumerate((1, 3, 4, 6, 6, 6)):
        for j in range(count):
            key = enc + f"stages.{i}.blocks.{j}."
            down = i > 0 and j == 0
            skip = F.avg_pool2d(x, 2) if down else x
            if down and i < 5:
                skip = norm(
                    F.conv2d(skip, *params(key + "skip.1.conv")), key + "skip.1.norm"
                )
            z = F.leaky_relu(conv(x, key + "conv1", 2 if down else 1))
            x = F.leaky_relu(skip + conv(z, key + "conv2"))
        skips.append(x)
    for i, y in enumerate(skips[-2::-1]):
        key = "network.shared_decoder."
        x = F.conv_transpose2d(x, *params(key + f"transpconvs.{i}"), stride=2)
        x = F.leaky_relu(conv(torch.cat((x, y), 1), key + f"stages.{i}.convs.0"))
    return F.conv2d(x, *params("network.task_heads.ink")).float().sigmoid()[:, 0]


def normalize(x):
    # Compute clipped median and median absolute deviation from uint8 counts.
    counts = np.bincount(x.ravel(), minlength=256)
    cdf = counts.cumsum()
    q = (x.size - 1) * np.array([0.01, 0.5, 0.99])
    lo, med, hi = np.interp(
        q,
        np.unique(np.r_[np.floor(q), np.ceil(q)]),
        cdf.searchsorted(np.unique(np.r_[np.floor(q), np.ceil(q)]), side="right"),
    )
    lut = np.arange(256, dtype=float)
    v = lut.clip(lo, hi) - med
    ids = np.abs(v).argsort()
    mad = np.abs(v[ids])[
        counts[ids]
        .cumsum()
        .searchsorted([(x.size - 1) // 2, x.size // 2], side="right")
    ].mean()
    scale = 1.4826 * mad
    if scale < 1e-6:
        scale = np.sqrt(
            np.average((lut - np.average(lut, weights=counts)) ** 2, weights=counts)
        )
        if scale < 1e-6:
            scale = 1.0
    return (v / scale).astype("f")[x]


@torch.inference_mode()
def run(root, out, window, device):
    torch.set_num_threads(4)
    rows = [
        r
        for r in windows()
        if r["status"] == "ok" and (window is None or r["ix"] == window)
    ]
    if not rows:
        raise ValueError("Choose an eligible window ID")
    print(device, torch.__version__, np.__version__, flush=True)
    models = [weights(root, v, device) for v in (3, 4)]
    dest = out / "preds"
    dest.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        file = out / "layers" / f"{row['ix']}.npy"
        if sha256(file.read_bytes()).hexdigest() != row["sha"]:
            raise ValueError(file)
        layers = [normalize(v) for v in np.load(file)]
        x = torch.from_numpy(np.stack(layers + [layers[0][::-1]]))[:, None].to(device)
        y = np.stack([predict(w, x).cpu().numpy() for w in models])
        if not np.isfinite(y).all():
            raise ValueError(file)
        with (dest / file.name).open("xb") as f:
            np.save(f, y)
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"{i+1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--window", type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    run(args.root, args.out, args.window, args.device)
