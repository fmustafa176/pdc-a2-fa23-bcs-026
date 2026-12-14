"""Kaggle training notebook (run by `kaggle kernels push -p kaggle/`).

First run  : no model.pt in the checkpoint dataset -> ImageNet ResNet-50,
             train on all of train.txt for EPOCHS_FIRST epochs.
Later runs : load model.pt, train EPOCHS_RETRAIN epochs on the new batch rows
             + 30,000 random train.txt images.
Both: evaluate top-1 on test.txt and write model.pt + metrics.json to /kaggle/working.
"""
import json, os, random, time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Food-101 is mounted under /kaggle/input/food-101 (layout may include an extra folder)
FOOD = next(p.parent for p in Path("/kaggle/input").rglob("classes.txt") if p.parent.name == "meta").parent
IMG = FOOD / "images"
CKPT_DIR = Path("/kaggle/input/datasets/faizanmustafa1764/fa23-bcs026-checkpoint")  # checkpoint dataset (may be empty first run)
BATCH_DIR = Path("/kaggle/input/datasets/faizanmustafa1764/fa23-bcs026-batches")    # private batch dataset
OUT = Path("/kaggle/working")
ROLL = "FA23-BCS-026"
EPOCHS_FIRST, EPOCHS_RETRAIN, EXTRA_TRAIN = 15, 5, 30000
BATCH, LR = 128, 1e-3

print("GPUs visible:", torch.cuda.device_count())
print("inputs:", os.listdir("/kaggle/input"))
for _d in os.listdir("/kaggle/input"):
    print(_d, os.listdir(os.path.join("/kaggle/input", _d)))
dev = "cuda"
TRAIN_LINES = BATCH_DIR / "train.txt"  # your split files, uploaded with the batch dataset
TEST_LINES = BATCH_DIR / "test.txt"

tf_train = transforms.Compose([
    transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
tf_test = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class ImgDS(Dataset):
    def __init__(self, ids, labels, tf):
        self.ids, self.labels, self.tf = ids, labels, tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.tf(Image.open(IMG / f"{self.ids[i]}.jpg").convert("RGB")), self.labels[i]


def read_ids(p):
    return [l.strip() for l in open(p) if l.strip()]


classes = sorted({l.split("/")[0] for l in read_ids(TRAIN_LINES)})
cidx = {c: i for i, c in enumerate(classes)}
train_ids = read_ids(TRAIN_LINES)
test_ids = read_ids(TEST_LINES)

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(model.fc.in_features, len(classes))
ckpt = CKPT_DIR / "model.pt"
if ckpt.exists():
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    trained_on_batch = "batch_" + os.environ.get("BATCH_NAME", "01")
    # new batch rows + 30k random train.txt images
    batch_rows = [l.strip().split(",") for l in open(BATCH_DIR / "batch_01.csv")][1:]
    batch_ids = [r[0] for r in batch_rows]
    batch_lbl = [cidx[r[1]] for r in batch_rows]
    rnd = random.Random(0)
    extra = rnd.sample(range(len(train_ids)), EXTRA_TRAIN)
    ids = batch_ids + [train_ids[i] for i in extra]
    labels = batch_lbl + [cidx[train_ids[i].split("/")[0]] for i in extra]
    epochs = EPOCHS_RETRAIN
else:
    trained_on_batch = "none"
    ids = train_ids
    labels = [cidx[i.split("/")[0]] for i in ids]
    epochs = EPOCHS_FIRST

model = nn.DataParallel(model.to(dev))  # uses both T4s when present
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
loader = DataLoader(ImgDS(ids, labels, tf_train), batch_size=BATCH, shuffle=True,
                    num_workers=4, pin_memory=True)
loss_fn = nn.CrossEntropyLoss()
scaler = torch.cuda.amp.GradScaler()

t0 = time.time()
for ep in range(epochs):
    model.train()
    te = time.time()
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.cuda.amp.autocast():
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    sched.step()
    print(f"epoch {ep + 1}/{epochs} loss={loss.item():.4f} epoch_s={time.time() - te:.1f}")
train_minutes = round((time.time() - t0) / 60, 1)

# top-1 accuracy on test.txt (never trained on)
model.eval()
correct = 0
with torch.no_grad():
    for i in range(0, len(test_ids), 256):
        batch = test_ids[i:i + 256]
        x = torch.stack([tf_test(Image.open(IMG / f"{b}.jpg").convert("RGB")) for b in batch]).to(dev)
        y = torch.tensor([cidx[b.split("/")[0]] for b in batch]).to(dev)
        correct += (model(x).argmax(1) == y).sum().item()
accuracy = round(correct / len(test_ids), 4)
print("test top-1 accuracy:", accuracy)

torch.save(model.module.state_dict(), OUT / "model.pt")
prev = json.loads((CKPT_DIR / "metrics.json").read_text()) if (CKPT_DIR / "metrics.json").exists() else {}
metrics = {
    "accuracy": accuracy,
    "model_version": f"build-{os.environ.get('BUILD_NUMBER', '1')}",
    "trained_on_batch": trained_on_batch,
    # gpus and train_minutes describe the FIRST full run and stay unchanged on retrain
    "gpus": prev.get("gpus", torch.cuda.device_count()),
    "train_minutes": prev.get("train_minutes", train_minutes),
    "student_id": ROLL,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("metrics:", metrics)
