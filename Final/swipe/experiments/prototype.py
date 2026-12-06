"""
    Baseline: the early Colab prototype (legacy/prototype/ece539project.py), a small 1D CNN that classifies a swipe
    into a closed vocabulary. Kept from the prototype: the model (ResidualBlock1D and SwipeTCN, copied below), the
    optimizer (Adam, lr 3e-3), batch size 64, 10 epochs, and keeping the epoch with the best validation
    cross-entropy (its epoch 0 is the untrained model).

    Changed, so that it runs on the shared protocol:
      - input: the cached preprocessed trajectories (x, y resampled to 64 points, the encoder's input), so the stem
        takes 2 channels. The prototype fed raw (x / 500, y / 500, t / 1000) with t in epoch milliseconds (~1.7e9),
        which is why its initial cross-entropy was 6.5e7; resampling at a fixed rate makes t implicit.
      - vocabulary: the 10,000 most frequent training target words (the prototype's stated "10k-word vocabulary";
        its code took the distinct words of the first 10,000 training rows, 4,426 words).
      - data: every training swipe whose word is in the vocabulary (the prototype used 8,000), and validation for
        model selection restricted to in-vocabulary swipes, as the prototype's was.
      - test: every test swipe; a word outside the vocabulary counts as a miss, and the coverage is reported.
      - bookkeeping: the running training loss is logged instead of re-scoring the whole training set each epoch.
"""
import copy
import time

import torch
import torch.nn.functional as F
from torch import nn

from ..steps.common import bundle, load_swipes, open_run, say, topk_row
from ..utils.device import DEVICE, seed_everything


# ------------------------------------------------------------- legacy/prototype/ece539project.py, copied verbatim
class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_channels)
        )
        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        return F.relu(self.branch(x) + self.shortcut(x))


class SwipeTCN(nn.Module):
    def __init__(self, vocab_size, in_channels=3):  # in_channels added: 2 for the resampled (x, y)
        super().__init__()
        self.stem = nn.Conv1d(in_channels, 16, kernel_size=3, padding=1)
        self.block1 = ResidualBlock1D(16, 32, stride=2)
        self.block2 = ResidualBlock1D(32, 64, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(64, vocab_size)

    def forward(self, x):
        x = F.relu(self.stem(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x)


# ------------------------------------------------------------------------------------------------------ baseline
def vocabulary(train_ids, size):
    """The `size` most frequent target words (lexicon ids), most frequent first; ties go to the lower id."""
    counts = torch.bincount(train_ids)
    order = torch.argsort(-counts.float(), stable=True)
    return order[:min(size, int((counts > 0).sum()))]


@torch.no_grad()
def score(model, x, labels, batch_size):
    """Cross-entropy and accuracy over the swipes with a label (as the prototype's score_model)."""
    model.eval()
    total, correct, n = 0.0, 0, 0

    for start in range(0, len(x), batch_size):
        logits = model(x[start:start + batch_size])
        y = labels[start:start + batch_size]
        total += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)

    return total / max(1, n), correct / max(1, n)


@torch.no_grad()
def topk(model, x, target_ids, vocab, ks, batch_size):
    """Top-k accuracy over every swipe; vocab maps class -> lexicon id, so out-of-vocabulary targets are misses."""
    model.eval()
    hits = torch.zeros(len(ks))

    for start in range(0, len(x), batch_size):
        predicted = vocab[model(x[start:start + batch_size]).topk(max(ks), dim=1).indices]
        found = predicted == target_ids[start:start + batch_size].unsqueeze(1)
        hits += torch.tensor([found[:, :k].any(1).sum().item() for k in ks], dtype=torch.float)

    return {f"top-{k}": h.item() / max(1, len(x)) for k, h in zip(ks, hits)}


def run_prototype(config, spec):
    params = spec["params"]
    run = open_run(config, "experiments", spec["name"], question=spec["question"])

    with run:
        swipes = load_swipes(config, ("train", "val", "test"))
        b = bundle(config, swipes)
        vocab = vocabulary(b.word_ids["train"], params["vocab_size"]).to(DEVICE)
        index = torch.full((len(b.lexicon.words),), -1, dtype=torch.long, device=DEVICE)
        index[vocab] = torch.arange(len(vocab), device=DEVICE)

        data = {}
        for name, s in swipes.items():
            ids = b.word_ids[name].to(DEVICE)
            data[name] = (s.x.to(DEVICE, torch.float32), ids, index[ids])

        x_train, _, y_train = data["train"]
        keep = y_train >= 0
        x_train, y_train = x_train[keep], y_train[keep]
        x_val, _, y_val = data["val"]
        x_val_in, y_val_in = x_val[y_val >= 0], y_val[y_val >= 0]
        coverage = {name: (d[2] >= 0).float().mean().item() for name, d in data.items()}
        say(f"vocabulary {len(vocab):,} words; {len(x_train):,} training swipes in it; "
            f"coverage: " + ", ".join(f"{k} {v:.1%}" for k, v in coverage.items()))

        seed_everything(config["run"]["seed"])
        model = SwipeTCN(len(vocab), in_channels=2).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
        say(f"{sum(p.numel() for p in model.parameters()):,} parameters")

        batch, eval_batch = params["batch_size"], params["eval_batch_size"]
        best_loss, best_state, best_epoch = float("inf"), None, 0

        for epoch in range(params["epochs"] + 1):
            started, running, steps = time.time(), 0.0, 0

            if epoch > 0:
                model.train()
                order = torch.randperm(len(x_train), generator=torch.Generator().manual_seed(config["run"]["seed"] + epoch))
                order = order.to(DEVICE)

                for start in range(0, len(order), batch):
                    i = order[start:start + batch]
                    loss = F.cross_entropy(model(x_train[i]), y_train[i])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    running += loss.item()
                    steps += 1

            val_ce, val_acc = score(model, x_val_in, y_val_in, eval_batch)
            record = {"event": "val", "epoch": epoch, "ce": val_ce, "acc": val_acc, "lr": params["lr"],
                      "seconds": time.time() - started}
            if steps:
                run.log({"event": "train", "epoch": epoch, "step": steps, "loss": running / steps, "lr": params["lr"]})
            run.log(record)
            say(f"epoch {epoch:2d}  train CE {running / max(1, steps):.4f}  val CE {val_ce:.4f}  val acc {val_acc:.2%}"
                f"  ({record['seconds']:.0f}s)")

            if val_ce < best_loss:
                best_loss, best_epoch = val_ce, epoch
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        torch.save({"model": best_state, "vocab": vocab.cpu(), "epoch": best_epoch, "params": params},
                   run.checkpoints / "prototype_best.pt")

        rows = []
        for name in ("val", "test"):
            x, ids, _ = data[name]
            acc = topk(model, x, ids, vocab, (1, 3, 10), eval_batch)
            rows.append(topk_row("prototype CNN classifier (10k words)", name, acc, len(x), coverage=coverage[name],
                                 best_epoch=best_epoch))
            say(f"{name:>5}  " + "  ".join(f"{k} {v:.2%}" for k, v in acc.items()) + f"  (coverage {coverage[name]:.1%})")
            run.log({"event": name, **rows[-1]})

        run.summary(rows, selected={"best_epoch": best_epoch})

    return run
