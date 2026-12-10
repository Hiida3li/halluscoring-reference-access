"""Fine-tune one encoder and score it after every epoch. Runs on the GPU.

The best epoch is chosen on the validation rows only. Dev and held-out rows are
scored after every epoch so the choice can be checked later, but they never
take part in it. Inputs are padded per batch, not to the maximum length.
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(tokenizer, texts: dict, max_length: int) -> list[dict]:
    enc = tokenizer(texts["a"], texts["b"], truncation=True, max_length=max_length)
    keys = [k for k in ("input_ids", "token_type_ids", "attention_mask") if k in enc]
    return [{k: enc[k][i] for k in keys} for i in range(len(texts["a"]))]


def make_batch(tokenizer, features: list[dict], rows) -> dict:
    """Pad one batch to its own longest input."""
    return dict(tokenizer.pad([features[i] for i in rows], return_tensors="pt"))


def kd_loss(logits, labels, teacher_margin, alpha: float, temperature: float):
    """Paper Eq. 3: (1 - alpha) * CE + alpha * T^2 * KL(teacher_T || student_T).

    teacher_margin is the teacher's logit difference z1 - z0, so its softened
    probabilities are softmax([0, z1 - z0] / T). Both sides are softened by T.
    """
    ce = F.cross_entropy(logits, labels)
    zero = torch.zeros_like(teacher_margin)
    teacher = F.softmax(torch.stack([zero, teacher_margin], dim=-1) / temperature, dim=-1)
    student_log = F.log_softmax(logits / temperature, dim=-1)
    kl = F.kl_div(student_log, teacher, reduction="batchmean")
    return (1 - alpha) * ce + alpha * temperature**2 * kl


@torch.no_grad()
def margins(model, tokenizer, features: list[dict], batch_size: int, device) -> np.ndarray:
    """Logit difference z1 - z0 for every row; sigmoid of it is p(hallucinated)."""
    model.eval()
    order = np.argsort([len(f["input_ids"]) for f in features], kind="stable")
    out = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        batch = {k: v.to(device) for k, v in make_batch(tokenizer, features, rows).items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits.float()
        out[rows] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return out


def train_and_score(
    model, tokenizer, job: dict, device, log=print
) -> tuple[list[dict], dict[str, list[list[float]]]]:
    """Train for the set number of epochs; after each one, score validation and score sets.

    Returns one record per epoch and, for every score set, one list of margins per epoch.
    """
    s = job["settings"]
    kd = job.get("kd")
    set_seed(job["seed"])
    train = tokenize(tokenizer, job["train"], s["max_length"])
    val = tokenize(tokenizer, job["val"], s["max_length"])
    scored = {
        name: tokenize(tokenizer, texts, s["max_length"]) for name, texts in job["score"].items()
    }
    labels = torch.tensor(job["train"]["label"], dtype=torch.long)
    teacher = None
    if kd is not None:
        teacher = torch.tensor(job["train"]["teacher_margin"], dtype=torch.float32)

    generator = torch.Generator().manual_seed(job["seed"])
    loader = DataLoader(
        list(range(len(train))),
        batch_size=s["batch_size"],
        shuffle=True,
        generator=generator,
        collate_fn=lambda rows: rows,
    )
    steps = len(loader) * s["epochs"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"]
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, int(s["warmup_ratio"] * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epochs, margin_sets = [], {name: [] for name in scored}
    for epoch in range(1, s["epochs"] + 1):
        started = time.time()
        model.train()
        total = 0.0
        for rows in loader:
            batch = {k: v.to(device) for k, v in make_batch(tokenizer, train, rows).items()}
            y = labels[rows].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits.float()
            if teacher is None:
                loss = F.cross_entropy(logits, y)
            else:
                t = teacher[rows].to(device)
                loss = kd_loss(logits, y, t, kd["alpha"], kd["temperature"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), s["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()

        val_margin = margins(model, tokenizer, val, s["eval_batch_size"], device)
        val_auc = float(roc_auc_score(job["val"]["label"], val_margin))
        for name, feats in scored.items():
            margin = margins(model, tokenizer, feats, s["eval_batch_size"], device)
            margin_sets[name].append(margin.tolist())
        record = {
            "epoch": epoch,
            "train_loss": total / len(loader),
            "val_auc": val_auc,
            "seconds": round(time.time() - started, 1),
        }
        epochs.append(record)
        log(f"  epoch {epoch}: loss {record['train_loss']:.4f}  validation AUC {val_auc:.4f}")
    return epochs, margin_sets


def best_epoch(epochs: list[dict]) -> int:
    """The epoch with the highest validation AUC; the earlier one wins a tie."""
    best = max(epochs, key=lambda e: (e["val_auc"], -e["epoch"]))
    return best["epoch"]


def run_job(job: dict, log=print) -> dict:
    """Download the encoder, train it, and return the scores. Needs a GPU."""
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("no GPU found in the container")
    started = time.time()
    path = snapshot_download(
        job["model"],
        ignore_patterns=["*.h5", "*.msgpack", "*.ot", "*.onnx", "flax_model*", "tf_model*"],
    )
    device = torch.device("cuda")
    set_seed(job["seed"])  # before the new classifier layer is made
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2).to(device)
    log(f"{job['run']}: {job['model']} on {torch.cuda.get_device_name(0)}")
    epochs, margin_sets = train_and_score(model, tokenizer, job, device, log)
    return {
        "run": job["run"],
        "model": job["model"],
        "model_revision": path.rstrip("/").rsplit("/", 1)[-1],
        "epochs": epochs,
        "best_epoch": best_epoch(epochs),
        "margins": margin_sets,
        "seconds": round(time.time() - started, 1),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
        },
    }
