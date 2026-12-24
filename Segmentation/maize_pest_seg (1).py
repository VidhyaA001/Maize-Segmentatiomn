"""
Maize pest-affected region segmentation and severity mapping (TensorFlow 2 / Keras)

Install:
  pip install "tensorflow>=2.16" opencv-python numpy pandas

Run in this order:
  1) python maize_pest_seg.py prepare --coco export/_annotations.coco.json --images export --out data
  2) Create fields.csv with columns image,field (one row per image)
     python maize_pest_seg.py split --data data --fields fields.csv
  3) python maize_pest_seg.py train --data data
  4) python maize_pest_seg.py evaluate --data data
  5) python maize_pest_seg.py predict --image field.jpg --weights runs/seed42.weights.h5
Ablation: add --no-eca, --no-gate or --single-skip to train AND evaluate (use a new --runs folder).
"""
import argparse, json, random, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------- configuration ----------------
SIZE = 416
CLASSES = ["background", "fall_armyworm", "shoot_fly", "stem_borer", "weevil"]
NC = len(CLASSES)
SEEDS = [42, 123, 2024]
COLORS = np.array([[0, 0, 0], [0, 0, 255], [0, 255, 255], [255, 0, 0], [255, 0, 255]], np.uint8)  # BGR

# NOT stated in the manuscript: tune on the validation set and report the values used.
C_MIN, C_MAX, SIGMA_REF = 1.0, 3.0, 64.0       # adaptive CLAHE
LR, BATCH, EPOCHS = 1e-4, 8, 100               # optimisation (Adam)
ALPHA, BETA, GAMMA, LAM = 0.7, 0.3, 4 / 3, 0.5  # initial values given in the manuscript
THRESH, MIN_AREA = 0.5, 20                     # post-processing
LOW_MAX, MOD_MAX = 0.05, 0.20                  # ratio < 5% Low, < 20% Moderate, else High
TILE, BUFFER_TILES = 416, 1


# ---------------- preprocessing ----------------
def adaptive_clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    p = np.bincount(L.ravel(), minlength=256) / L.size
    entropy = -np.sum(p[p > 0] * np.log2(p[p > 0]))
    s = 0.5 * min(1.0, L.std() / SIGMA_REF) + 0.5 * entropy / 8
    clip = C_MAX - (C_MAX - C_MIN) * s
    lab[..., 0] = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(L)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------- dataset preparation ----------------
def prepare(a):
    """COCO polygon export -> index masks (0 = background, 1-4 = pest classes)."""
    coco = json.loads(Path(a.coco).read_text())
    norm = lambda s: s.lower().replace("_", "").replace("-", "").replace(" ", "")
    lookup = {norm(c): i for i, c in enumerate(CLASSES)}
    used = {x["category_id"] for x in coco["annotations"]}
    cat = {}
    for c in coco["categories"]:
        if c["id"] in used:
            if norm(c["name"]) not in lookup:
                raise ValueError(f"Unknown class '{c['name']}'. Expected one of {CLASSES[1:]}")
            cat[c["id"]] = lookup[norm(c["name"])]
    anns = {}
    for x in coco["annotations"]:
        anns.setdefault(x["image_id"], []).append(x)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    for im in coco["images"]:
        img = cv2.imread(str(Path(a.images) / im["file_name"]))
        if img is None:
            raise FileNotFoundError(im["file_name"])
        mask = np.zeros(img.shape[:2], np.uint8)
        # large polygons first, so small regions are not painted over
        for x in sorted(anns.get(im["id"], []), key=lambda x: -x.get("area", 0)):
            if not isinstance(x["segmentation"], list):
                raise ValueError("RLE masks found: export polygon annotations instead")
            polys = [np.array(p).reshape(-1, 2).round().astype(np.int32) for p in x["segmentation"]]
            cv2.fillPoly(mask, polys, cat[x["category_id"]])
        name = Path(im["file_name"]).stem
        cv2.imwrite(str(out / "images" / f"{name}.png"), img)
        cv2.imwrite(str(out / "masks" / f"{name}.png"), mask)
    print(f"Wrote {len(coco['images'])} image/mask pairs to {out}")


def split(a):
    """70/20/10 split where all images from one field stay in the same subset."""
    data = Path(a.data)
    df = pd.read_csv(a.fields)
    df["image"] = df["image"].map(lambda s: Path(s).stem)
    on_disk = {p.stem for p in (data / "images").glob("*.png")}
    if set(df.image) != on_disk or df.image.duplicated().any():
        raise ValueError("fields.csv must list every prepared image exactly once")
    counts = {n: np.bincount(cv2.imread(str(data / "masks" / f"{n}.png"), 0).ravel() > 0, minlength=2)[1]
              for n in df.image}
    labels = {n: set(np.unique(cv2.imread(str(data / "masks" / f"{n}.png"), 0))) - {0} for n in counts}
    groups = [list(g.image) for _, g in df.groupby("field")]
    if len(groups) < 3:
        raise ValueError("At least 3 fields are needed for a field-level split")
    target = {"train": 0.7, "val": 0.2, "test": 0.1}
    rng, best = random.Random(42), None
    for _ in range(3000):   # random search for balanced, leakage-free grouping
        assign = [rng.choices(list(target), weights=list(target.values()))[0] for _ in groups]
        sets = {s: [n for g, k in zip(groups, assign) if k == s for n in g] for s in target}
        score = sum(abs(len(v) / len(df) - target[s]) for s, v in sets.items())
        score += sum(10 for v in sets.values() for c in range(1, NC) if not any(c in labels[n] for n in v))
        if best is None or score < best[0]:
            best = (score, sets)
    df["split"] = df.image.map({n: s for s, v in best[1].items() for n in v})
    df.to_csv(data / "split.csv", index=False)
    for s, v in best[1].items():
        per = {CLASSES[c]: sum(c in labels[n] for n in v) for c in range(1, NC)}
        print(f"{s}: {len(v)} images {per}")
    if best[0] >= 10:
        print("WARNING: at least one class is missing from a subset. Collect more fields.")


def augment(img, mask):
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if random.random() < 0.5:
        img, mask = img[::-1], mask[::-1]
    angle = random.uniform(-15, 15) if random.random() < 0.5 else 0
    scale = random.uniform(0.8, 1.2) if random.random() < 0.5 else 1
    tx = ty = 0
    if random.random() < 0.5:   # random crop/shift
        tx, ty = random.uniform(-0.1, 0.1) * SIZE, random.uniform(-0.1, 0.1) * SIZE
    M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, scale)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.5:
        img = np.clip(img + np.random.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if random.random() < 0.5:
        img = cv2.convertScaleAbs(img, alpha=random.uniform(0.8, 1.2), beta=random.uniform(-20, 20))
    return img, mask


class PestData(keras.utils.PyDataset):
    def __init__(self, data, subset, batch, train=False):
        super().__init__()
        df = pd.read_csv(Path(data) / "split.csv")
        self.names = list(df[df.split == subset].image)
        if not self.names:
            raise ValueError(f"No images in the '{subset}' split")
        self.data, self.batch, self.train = Path(data), batch, train

    def __len__(self):
        return int(np.ceil(len(self.names) / self.batch))

    def load(self, name):
        img = cv2.resize(read_rgb(self.data / "images" / f"{name}.png"), (SIZE, SIZE))
        mask = cv2.resize(cv2.imread(str(self.data / "masks" / f"{name}.png"), 0), (SIZE, SIZE),
                          interpolation=cv2.INTER_NEAREST)
        if self.train:
            img, mask = augment(img, mask)
        return adaptive_clahe(img).astype(np.float32) / 255, np.eye(NC, dtype=np.float32)[mask]

    def __getitem__(self, i):
        x, y = zip(*[self.load(n) for n in self.names[i * self.batch:(i + 1) * self.batch]])
        return np.stack(x), np.stack(y)

    def on_epoch_end(self):
        if self.train:
            random.shuffle(self.names)


# ---------------- model ----------------
class CaffePreprocess(layers.Layer):
    """[0,1] RGB -> the input format of Keras ImageNet ResNet-50."""
    def call(self, x):
        return x[..., ::-1] * 255.0 - tf.constant([103.939, 116.779, 123.68])


class BranchGate(layers.Layer):
    """w = softmax(W z); branch i is scaled by 6 * w_i."""
    def build(self, shapes):
        self.n = len(shapes)
        self.fc = layers.Dense(self.n)
        self.fc.build((None, sum(s[-1] for s in shapes)))

    def call(self, branches):
        z = tf.reduce_mean(tf.concat(branches, -1), axis=[1, 2])
        w = tf.nn.softmax(self.fc(z))
        return [b * (self.n * w[:, i])[:, None, None, None] for i, b in enumerate(branches)]


def resnet50_os8(pretrained):
    base = keras.applications.ResNet50(include_top=False, input_shape=(SIZE, SIZE, 3),
                                       weights="imagenet" if pretrained else None)

    def modify(layer):
        cfg = layer.get_config()
        if isinstance(layer, layers.Conv2D) and layer.name.startswith(("conv4_", "conv5_")):
            cfg["strides"] = (1, 1)
            if tuple(cfg["kernel_size"]) == (3, 3):
                rate = 2 if layer.name.startswith("conv4_") else 4
                cfg["dilation_rate"] = (rate, rate)
                cfg["padding"] = "same"
        return layer.__class__.from_config(cfg)

    new = keras.models.clone_model(base, clone_function=modify)
    new.set_weights(base.get_weights())
    return new


def cbr(x, filters, k, rate=1):
    x = layers.Conv2D(filters, k, padding="same", dilation_rate=rate, use_bias=False)(x)
    return layers.ReLU()(layers.BatchNormalization()(x))


def eca(x):
    w = layers.GlobalAveragePooling2D()(x)
    w = layers.Reshape((x.shape[-1], 1))(w)
    w = layers.Conv1D(1, 5, padding="same", use_bias=False, activation="sigmoid")(w)
    return layers.Multiply()([x, layers.Reshape((1, 1, x.shape[-1]))(w)])


def build_model(a, pretrained=False):
    backbone = resnet50_os8(pretrained)
    feats = keras.Model(backbone.input, [backbone.get_layer(n).output for n in
                        ("conv2_block3_out", "conv3_block4_out", "conv5_block3_out")])
    inp = keras.Input((SIZE, SIZE, 3))
    low, mid, high = feats(CaffePreprocess()(inp))
    h, w = high.shape[1], high.shape[2]

    branches = [cbr(high, 256, 1)] + [cbr(high, 256, 3, r) for r in (4, 8, 16, 24)]
    pool = layers.GlobalAveragePooling2D(keepdims=True)(high)
    branches.append(layers.UpSampling2D((h, w), interpolation="bilinear")(cbr(pool, 256, 1)))
    if not a.no_eca:
        branches = [eca(b) for b in branches]
    if not a.no_gate:
        branches = BranchGate()(branches)
    x = cbr(layers.Concatenate()(branches), 256, 1)

    if not a.single_skip:
        x = cbr(layers.Concatenate()([x, cbr(mid, 64, 1)]), 256, 3)
    x = layers.UpSampling2D(2, interpolation="bilinear")(x)
    x = layers.Concatenate()([x, cbr(low, 48, 1)])
    x = cbr(cbr(x, 256, 3), 256, 3)
    x = layers.Conv2D(NC, 1)(x)
    x = layers.UpSampling2D(4, interpolation="bilinear")(x)
    return keras.Model(inp, layers.Softmax(dtype="float32")(x))


# ---------------- loss and training ----------------
def focal_tversky_dice(y, p, eps=1.0):
    y, p = y[..., 1:], p[..., 1:]          # four pest classes only
    tp = tf.reduce_sum(y * p, [0, 1, 2])
    fn = tf.reduce_sum(y * (1 - p), [0, 1, 2])
    fp = tf.reduce_sum((1 - y) * p, [0, 1, 2])
    ti = (tp + eps) / (tp + ALPHA * fn + BETA * fp + eps)
    ft = tf.reduce_mean(tf.pow(tf.maximum(1 - ti, 1e-7), 1 / GAMMA))
    dice = 1 - tf.reduce_mean((2 * tp + eps) / (2 * tp + fn + fp + eps))
    return LAM * ft + (1 - LAM) * dice


def train(a):
    Path(a.runs).mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_model(a, pretrained=not a.no_pretrained)
        model.compile(optimizer=keras.optimizers.Adam(LR), loss=focal_tversky_dice)
        model.fit(
            PestData(a.data, "train", a.batch, train=True),
            validation_data=PestData(a.data, "val", a.batch), epochs=a.epochs,
            callbacks=[
                keras.callbacks.ModelCheckpoint(f"{a.runs}/seed{seed}.weights.h5",
                                                save_best_only=True, save_weights_only=True),
                keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
                keras.callbacks.EarlyStopping(patience=15),
                keras.callbacks.CSVLogger(f"{a.runs}/seed{seed}_log.csv"),
            ])


# ---------------- post-processing and severity ----------------
def postprocess(prob):
    cls = prob[..., 1:].argmax(-1) + 1
    fg = prob[..., 1:].sum(-1) >= THRESH
    out = np.zeros(cls.shape, np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for c in range(1, NC):
        m = ((cls == c) & fg).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)    # remove noise
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)   # join fragments
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA:
                out[lab == i] = c
    return out


def grade(ratio):
    return 0 if ratio < LOW_MAX else 1 if ratio < MOD_MAX else 2


def treatment_zones(grades):
    marked = (grades >= 1).astype(np.uint8)
    if BUFFER_TILES:
        marked = cv2.dilate(marked, np.ones((2 * BUFFER_TILES + 1,) * 2, np.uint8))
    return marked.astype(bool)


# ---------------- evaluation ----------------
def instances(mask, prob, c):
    n, lab = cv2.connectedComponents((mask == c).astype(np.uint8))
    return [(float(prob[..., c][lab == i].mean()) if prob is not None else 1.0, lab == i)
            for i in range(1, n)]


def average_precision(hits, n_gt):
    """hits: list of (score, is_true_positive), all-point interpolation."""
    if n_gt == 0:
        return float("nan")
    if not hits:
        return 0.0
    tp = np.array([h for _, h in sorted(hits, key=lambda x: -x[0])], float)
    rec = np.cumsum(tp) / n_gt
    pre = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    pre = np.maximum.accumulate(pre[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * pre))


def evaluate_seed(model, data):
    cm = np.zeros((NC, NC), np.int64)
    hits, n_gt = [[] for _ in range(NC)], [0] * NC
    ratios, true_ratios = [], []
    ds = PestData(data, "test", 1)
    for i in range(len(ds)):
        x, y = ds[i]
        prob = model.predict_on_batch(x)[0]
        gt, pred = y[0].argmax(-1), postprocess(prob)
        cm += np.bincount(NC * gt.ravel() + pred.ravel(), minlength=NC * NC).reshape(NC, NC)
        for c in range(1, NC):     # mask AP at IoU 0.5 on connected regions
            truth = instances(gt, None, c)
            n_gt[c] += len(truth)
            free = set(range(len(truth)))
            for score, m in sorted(instances(pred, prob, c), key=lambda t: -t[0]):
                ious = [((m & truth[j][1]).sum() / (m | truth[j][1]).sum(), j) for j in free]
                iou, j = max(ious, default=(0, None))
                if iou >= 0.5:
                    free.remove(j)
                hits[c].append((score, iou >= 0.5))
        ratios.append((pred > 0).mean())
        true_ratios.append((gt > 0).mean())

    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    div = lambda a_, b_: np.divide(a_, b_, out=np.zeros_like(a_), where=b_ > 0)
    per = pd.DataFrame({
        "IoU": div(tp, tp + fp + fn), "Dice": div(2 * tp, 2 * tp + fp + fn),
        "Precision": div(tp, tp + fp), "Recall": div(tp, tp + fn),
        "AP50": [np.nan] + [average_precision(hits[c], n_gt[c]) for c in range(1, NC)],
    }, index=CLASSES).iloc[1:]
    g = np.array([grade(r) for r in ratios])
    tg = np.array([grade(r) for r in true_ratios])
    ref = tg >= 1
    summary = {
        "mIoU": per.IoU.mean(), "Dice": per.Dice.mean(), "Precision": per.Precision.mean(),
        "Recall": per.Recall.mean(), "mAP50": per.AP50.mean(), "PixelAcc": tp.sum() / cm.sum(),
        "Severity_MAE": np.abs(np.array(ratios) - true_ratios).mean(),
        "Grade_agreement": (g == tg).mean(),
        # test images are independent tiles here, so no spatial buffer is applied
        "Area_reduction": 1 - (g >= 1).mean(),
        "Zone_recovery": (g[ref] >= 1).mean() if ref.any() else np.nan,
    }
    return per, summary


def evaluate(a):
    rows = []
    for seed in SEEDS:
        keras.backend.clear_session()
        model = build_model(a)
        model.load_weights(f"{a.runs}/seed{seed}.weights.h5")
        per, s = evaluate_seed(model, a.data)
        per.to_csv(f"{a.runs}/seed{seed}_per_class.csv")
        print(f"\nSeed {seed}\n{per.round(4)}")
        rows.append(s)
    df = pd.DataFrame(rows, index=SEEDS)
    ci = 4.303 * df.std(ddof=1) / np.sqrt(len(df))   # t-value for 3 runs
    result = pd.DataFrame({"mean": df.mean(), "95%CI": ci})
    result.to_csv(f"{a.runs}/summary.csv")
    x = np.zeros((1, SIZE, SIZE, 3), np.float32)
    model.predict_on_batch(x)
    t = time.perf_counter()
    for _ in range(50):
        model.predict_on_batch(x)
    print(f"\n{result.round(4)}\n\nParams: {model.count_params() / 1e6:.2f} M")
    print(f"Network-only FPS at {SIZE}x{SIZE}, batch 1: {50 / (time.perf_counter() - t):.1f}")


# ---------------- inference on a large field image ----------------
def predict(a):
    model = build_model(a)
    model.load_weights(a.weights)
    img = read_rgb(a.image)
    H, W = img.shape[:2]
    rows, cols = int(np.ceil(H / TILE)), int(np.ceil(W / TILE))
    full = np.zeros((rows * TILE, cols * TILE), np.uint8)
    ratios = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            tile = img[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
            h, w = tile.shape[:2]
            pad = np.zeros((TILE, TILE, 3), np.uint8)
            pad[:h, :w] = tile
            x = adaptive_clahe(cv2.resize(pad, (SIZE, SIZE))).astype(np.float32) / 255
            mask = postprocess(model.predict_on_batch(x[None])[0])
            mask = cv2.resize(mask, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
            full[r * TILE:r * TILE + h, c * TILE:c * TILE + w] = mask[:h, :w]
            ratios[r, c] = (mask[:h, :w] > 0).mean()
    grades = np.vectorize(grade)(ratios)
    zones = treatment_zones(grades)
    mask = full[:H, :W]
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    overlay = np.where(mask[..., None] > 0, (0.5 * bgr + 0.5 * COLORS[mask]).astype(np.uint8), bgr)
    for r in range(rows):
        for c in range(cols):
            if zones[r, c]:
                cv2.rectangle(overlay, (c * TILE, r * TILE),
                              (min(W, (c + 1) * TILE) - 1, min(H, (r + 1) * TILE) - 1), (0, 165, 255), 4)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "mask.png"), mask)
    cv2.imwrite(str(out / "overlay.png"), overlay)
    pd.DataFrame([{"row": r, "col": c, "ratio": ratios[r, c],
                   "grade": ["Low", "Moderate", "High"][grades[r, c]], "treat": bool(zones[r, c])}
                  for r in range(rows) for c in range(cols)]).to_csv(out / "severity.csv", index=False)
    print(f"Affected area: {(mask > 0).mean():.2%} | tiles to treat: {zones.sum()}/{zones.size}")


# ---------------- command line ----------------
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--coco", required=True)
    s.add_argument("--images", required=True)
    s.add_argument("--out", default="data")
    s = sub.add_parser("split")
    s.add_argument("--data", default="data")
    s.add_argument("--fields", required=True)
    for name in ("train", "evaluate", "predict"):
        s = sub.add_parser(name)
        for flag in ("--no-eca", "--no-gate", "--single-skip"):
            s.add_argument(flag, action="store_true")
        if name != "predict":
            s.add_argument("--data", default="data")
            s.add_argument("--runs", default="runs")
        if name == "train":
            s.add_argument("--epochs", type=int, default=EPOCHS)
            s.add_argument("--batch", type=int, default=BATCH)
            s.add_argument("--no-pretrained", action="store_true")
        if name == "predict":
            s.add_argument("--image", required=True)
            s.add_argument("--weights", required=True)
            s.add_argument("--out", default="prediction")
    a = p.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
