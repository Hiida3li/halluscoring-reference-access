"""Training tests with a tiny random BERT made on the spot (no download).

They need torch, so they are skipped where torch is not installed (the Mac).
"""

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from halluscoring.training import (  # noqa: E402
    best_epoch,
    kd_loss,
    make_batch,
    tokenize,
    train_and_score,
)

WORDS = ["q", "a", "g", "yes", "no", "one", "two", "three"]


@pytest.fixture
def tiny(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    config = transformers.BertConfig(
        vocab_size=len(WORDS) + 5,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=2,
    )
    torch.manual_seed(0)
    return tokenizer, transformers.BertForSequenceClassification(config)


def _texts(n, with_label=True):
    texts = {
        "a": [f"q {WORDS[i % 8]}" for i in range(n)],
        "b": [" ".join(["a"] * (1 + i % 5)) + (" yes" if i % 2 else " no") for i in range(n)],
    }
    if with_label:
        texts["label"] = [i % 2 for i in range(n)]
    return texts


def _job(kd=None):
    job = {
        "run": "test",
        "seed": 42,
        "settings": {
            "max_length": 32,
            "batch_size": 4,
            "eval_batch_size": 3,
            "epochs": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
        },
        "train": _texts(12),
        "val": _texts(6),
        "score": {"dev": _texts(5, False), "heldout": _texts(3, False)},
        "kd": kd,
    }
    if kd:
        job["train"]["teacher_margin"] = [2.0 if y else -2.0 for y in job["train"]["label"]]
    return job


def test_kd_loss_follows_paper_eq3():
    torch.manual_seed(1)
    logits, labels, margin = torch.randn(5, 2), torch.tensor([0, 1, 1, 0, 1]), torch.randn(5)
    alpha, t = 0.3, 2.0
    ce = torch.nn.functional.cross_entropy(logits, labels).item()
    kl = 0.0
    for z, m in zip(logits.tolist(), margin.tolist(), strict=True):
        p_t1 = 1 / (1 + math.exp(-m / t))
        teacher = [1 - p_t1, p_t1]
        norm = math.log(math.exp(z[0] / t) + math.exp(z[1] / t))
        student = [math.exp(z[0] / t - norm), math.exp(z[1] / t - norm)]
        kl += sum(p * math.log(p / q) for p, q in zip(teacher, student, strict=True))
    expected = (1 - alpha) * ce + alpha * t**2 * kl / 5
    assert kd_loss(logits, labels, margin, alpha, t).item() == pytest.approx(expected, rel=1e-5)


def test_kd_loss_with_alpha_zero_is_cross_entropy():
    logits, labels, margin = torch.randn(4, 2), torch.tensor([0, 1, 0, 1]), torch.randn(4)
    ce = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.isclose(kd_loss(logits, labels, margin, 0.0, 2.0), ce)


def test_batches_are_padded_to_their_own_longest_input(tiny):
    tokenizer, _ = tiny
    features = tokenize(tokenizer, {"a": ["q", "q one two three"], "b": ["a", "a"]}, 32)
    batch = make_batch(tokenizer, features, [0])
    assert batch["input_ids"].shape == (1, 5)  # [CLS] q [SEP] a [SEP]
    batch = make_batch(tokenizer, features, [0, 1])
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"][0].tolist() == [1] * 5 + [0] * 3


def test_inputs_are_cut_at_max_length(tiny):
    tokenizer, _ = tiny
    features = tokenize(tokenizer, {"a": ["q " * 40], "b": ["a " * 40]}, 32)
    assert len(features[0]["input_ids"]) == 32


@pytest.mark.parametrize("kd", [None, {"alpha": 0.3, "temperature": 2.0}])
def test_one_short_training_run(tiny, kd):
    tokenizer, model = tiny
    epochs, margins = train_and_score(model, tokenizer, _job(kd), torch.device("cpu"), log=print)
    assert [e["epoch"] for e in epochs] == [1, 2]
    assert all(0 <= e["val_auc"] <= 1 and e["train_loss"] > 0 for e in epochs)
    assert set(margins) == {"dev", "heldout"}
    assert [len(m) for m in margins["dev"]] == [5, 5]
    assert [len(m) for m in margins["heldout"]] == [3, 3]


def test_scores_keep_row_order_when_sorted_by_length(tiny):
    tokenizer, model = tiny
    from halluscoring.training import margins

    texts = {"a": ["q one two three", "q", "q one"], "b": ["a", "a", "a"]}
    features = tokenize(tokenizer, texts, 32)
    together = margins(model, tokenizer, features, 2, torch.device("cpu"))
    alone = [margins(model, tokenizer, [f], 1, torch.device("cpu"))[0] for f in features]
    assert together == pytest.approx(alone, abs=1e-5)


def test_best_epoch_prefers_the_earlier_epoch_on_a_tie():
    epochs = [
        {"epoch": 1, "val_auc": 0.8},
        {"epoch": 2, "val_auc": 0.9},
        {"epoch": 3, "val_auc": 0.9},
    ]
    assert best_epoch(epochs) == 2
