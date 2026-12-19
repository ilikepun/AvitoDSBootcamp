"""Совместный выбор фрагмента цены и NONE через условные вероятности внутри чата."""

import random

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup

from price.common import NONE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Inputs:
    def __init__(self, data, tokenizer):
        left = tokenizer(
            [r[1] for r in data.context], add_special_tokens=False, verbose=False
        )["input_ids"]
        right = tokenizer(
            [r[2] for r in data.context], add_special_tokens=False, verbose=False
        )["input_ids"]
        self.seq = []
        self.mark = []
        for a, b in zip(left, right, strict=True):
            # Сохраняем маркер категории, ближайший левый контекст и всю цену справа.
            before = [tokenizer.cls_token_id] + (a if len(a) <= 64 else a[:3] + a[-61:])
            self.mark.append(len(before))
            self.seq.append(
                before + [tokenizer.mask_token_id] + b[:61] + [tokenizer.sep_token_id]
            )
        x = np.sign(data.x) * np.log1p(np.abs(data.x))
        self.features = torch.tensor(x, dtype=torch.float32, device=DEVICE)
        self.y = data.data.labels
        self.service = data.services
        self.groups = np.split(np.arange(len(self.seq)), np.cumsum(data.counts)[:-1])
        self.known = np.array(
            [
                c.target == NONE or self.y[rows].any()
                for c, rows in zip(data.data.chats, self.groups, strict=True)
            ]
        )

    def batches(self, ids, limit, training=False):
        items = []
        for i in ids:
            rows = self.groups[i]
            if not len(rows) or (training and not self.known[i]):
                continue
            if training and len(rows) > limit:
                # Только в обучении ограничиваем число отрицательных примеров в очень длинном чате.
                pos = rows[self.y[rows] > 0][:limit]
                neg = rows[self.y[rows] == 0]
                rows = np.r_[
                    pos, np.random.choice(neg, size=limit - len(pos), replace=False)
                ]
            items.append((i, rows))
        if training:
            random.shuffle(items)
        items.sort(key=lambda t: max(len(self.seq[j]) for j in t[1]) // 16)
        batch = []
        size = 0
        for item in items:
            if batch and size + len(item[1]) > limit:
                yield batch
                batch = []
                size = 0
            batch.append(item)
            size += len(item[1])
        if batch:
            yield batch

    def tensors(self, rows):
        width = ((max(len(self.seq[j]) for j in rows) + 7) // 8) * 8
        ids = np.zeros((len(rows), width), dtype=np.int64)
        for k, r in enumerate(rows):
            ids[k, : len(self.seq[r])] = self.seq[r]
        marks = torch.as_tensor([self.mark[j] for j in rows], device=DEVICE)
        return (
            torch.as_tensor(ids, device=DEVICE),
            marks,
            self.features[torch.as_tensor(rows, device=DEVICE)],
        )


class Model(nn.Module):
    def __init__(self, path, n):
        super().__init__()
        self.bert = BertModel.from_pretrained(
            path, add_pooling_layer=False, local_files_only=True
        )
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        h = self.bert.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(2 * h + n),
            nn.Dropout(0.18),
            nn.Linear(2 * h + n, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, ids, marks, x):
        states = self.bert(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        local = states[torch.arange(len(ids), device=ids.device), marks]
        return self.head(torch.cat((states[:, 0], local, x), dim=-1)).squeeze(1).float()


def objective(logits, batch, inputs, rows):
    """Многоклассовая кросс-энтропия с логитом NONE=0 и небольшая вспомогательная BCE."""
    lengths = np.array([len(r) for _, r in batch])
    groups = torch.as_tensor(np.repeat(np.arange(len(batch)), lengths), device=DEVICE)
    position = torch.as_tensor(
        np.concatenate([np.arange(n) for n in lengths]), device=DEVICE
    )
    padded = logits.new_full((len(batch), int(lengths.max()) + 1), -torch.inf)
    padded[:, 0] = 0
    padded[groups, position + 1] = logits
    truth = torch.as_tensor(inputs.y[rows], device=DEVICE)
    label = torch.zeros_like(padded)
    label[groups, position + 1] = truth
    label[:, 0] = (label.sum(1) == 0).float()
    label = label / label.sum(1, keepdim=True)
    label_loss = torch.logsumexp(padded, dim=1) - (
        padded.masked_fill(label == 0, 0.0) * label
    ).sum(1)
    aux = nn.functional.binary_cross_entropy_with_logits(
        logits, truth, reduction="none"
    )
    aux = torch.zeros_like(label_loss).scatter_add_(0, groups, aux) / torch.as_tensor(
        lengths, device=DEVICE
    )
    weights = logits.new_tensor([2.5 if inputs.service[i] else 1.0 for i, _ in batch])
    return ((label_loss + 0.2 * aux) * weights).mean()


@torch.no_grad()
def infer(model, inputs, ids, limit):
    model.eval()
    out = np.zeros(len(inputs.y))
    for batch in inputs.batches(ids, limit):
        rows = np.concatenate([r for _, r in batch])
        with torch.autocast(device_type=DEVICE, enabled=DEVICE == "cuda"):
            raw = (
                torch.cat(
                    [
                        model(*inputs.tensors(rows[a : a + limit]))
                        for a in range(0, len(rows), limit)
                    ]
                )
                .cpu()
                .numpy()
            )
        offset = 0
        for _, r in batch:
            z = raw[offset : offset + len(r)]
            peak = max(0.0, z.max())
            e = np.exp(z - peak)
            out[r] = e / (np.exp(-peak) + e.sum())
            offset += len(r)
    return out


def train_fold(train, other, fit, held, k, path, limit):
    seed = 330 + k
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = Model(path, train.features.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.bert.parameters() if p.requires_grad],
                "lr": 6e-5,
            },
            {"params": model.head.parameters(), "lr": 8e-4},
        ],
        weight_decay=0.015,
    )
    batches = [list(train.batches(fit, limit, True)) for _ in range(3)]
    steps = sum(map(len, batches))
    schedule = get_linear_schedule_with_warmup(optimizer, round(0.08 * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    oof, pred = [], []
    for epoch, parts in enumerate(batches, 1):
        model.train()
        random.shuffle(parts)
        for batch in parts:
            rows = np.concatenate([r for _, r in batch])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE, enabled=DEVICE == "cuda"):
                logits = model(*train.tensors(rows))
            loss = objective(logits, batch, train, rows)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        print(f"ruBERT {DEVICE} | fold {k + 1} | epoch {epoch}/3", flush=True)
        if epoch >= 2:
            oof.append(infer(model, train, held, limit))
            pred.append(infer(model, other, np.flatnonzero(other.service), limit))
    return np.mean(oof, axis=0), np.mean(pred, axis=0)


def encode_pair(train, other, path, threads):
    torch.set_num_threads(min(threads, 4))
    tok = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    return Inputs(train, tok), Inputs(other, tok)
