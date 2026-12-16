"""Совместная оценка размеченных фрагментов в окне диалога."""

import math
import random
import re
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup

from features import feature_matrix

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
CATEGORY = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Realty": "недвижимость",
    "Services": "услуги",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def marked_text(chat, spans):
    """Каждый [MASK] стоит перед суммой, саму сумму оставляем в тексте."""
    messages = [m["text"].replace("[MASK]", " ") for m in chat.messages]
    for s in reversed(spans):
        t = messages[s.message]
        messages[s.message] = t[: s.start] + " [MASK] " + t[s.start : s.end] + " " + t[s.end :]
    parts = []
    for m, text in zip(chat.messages, messages):
        role = "продавец" if m["side"] else "покупатель"
        text = re.sub(r"(?:\\u[\da-fA-F]{4})+", " ", text)
        text = re.sub(r"<([A-Za-z_]+)-#\d+>", r" \1 ", text)
        parts.append(f"{role}: {text}")
    return " [SEP] ".join(parts)


class Encoded:
    def __init__(self, dataset, tokenizer, max_len=144):
        self.features = torch.tensor(feature_matrix(dataset), device=DEVICE)
        self.labels = torch.tensor(dataset.labels, device=DEVICE)
        self.samples = []
        docs = [marked_text(c, sp) if sp else "" for c, sp in zip(dataset.chats, dataset.spans)]
        tokens = tokenizer(docs, add_special_tokens=False, verbose=False)["input_ids"]
        prefix = {
            name: [tokenizer.cls_token_id]
            + tokenizer.encode(text, add_special_tokens=False)
            + [tokenizer.sep_token_id]
            for name, text in CATEGORY.items()
        }
        offset = 0
        for i, (c, spans, ids) in enumerate(zip(dataset.chats, dataset.spans, tokens)):
            start = prefix[c.vertical]
            budget = max_len - len(start) - 1
            marks = [j for j, t in enumerate(ids) if t == tokenizer.mask_token_id]
            if len(marks) != len(spans):
                raise ValueError(f"Неверное число маркеров в строке {i}")
            # Соседние кандидаты используют одно окно и один проход энкодера.
            a = 0
            while a < len(marks):
                left = max(0, min(len(ids) - budget, marks[a] - budget * 2 // 5))
                right = left + budget
                b = a + 1
                while b < len(marks) and (right >= len(ids) or marks[b] < right - 30):
                    b += 1
                seq = start + ids[left:right] + [tokenizer.sep_token_id]
                pos = [p - left + len(start) for p in marks[a:b]]
                self.samples.append((i, seq, pos, list(range(offset + a, offset + b))))
                a = b
            offset += len(spans)

    def batches(self, indices, batch_size=64):
        wanted = set(indices)
        samples = sorted((s for s in self.samples if s[0] in wanted), key=lambda s: len(s[1]))
        batches = []
        for i in range(0, len(samples), batch_size):
            group = samples[i : i + batch_size]
            width = math.ceil(len(group[-1][1]) / 8) * 8
            ids = np.zeros((len(group), width), dtype=np.int64)
            rows, positions, refs = [], [], []
            for j, (_, seq, pos, ref) in enumerate(group):
                ids[j, : len(seq)] = seq
                rows.extend([j] * len(pos))
                positions.extend(pos)
                refs.extend(ref)
            batches.append(
                tuple(torch.as_tensor(x, device=DEVICE) for x in (ids, rows, positions, refs))
            )
        return batches


class PriceModel(nn.Module):
    def __init__(self, base, n_features, use_features):
        super().__init__()
        self.bert = BertModel.from_pretrained(base, add_pooling_layer=False)
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.use_features = use_features
        self.norm = nn.LayerNorm(self.bert.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(self.bert.config.hidden_size + n_features * use_features, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, batch, data):
        ids, rows, pos, refs = batch
        output = self.bert(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        hidden = self.norm(output[rows, pos])
        if self.use_features:
            hidden = torch.cat((hidden, torch.log1p(data.features[refs])), dim=1)
        return self.head(hidden).squeeze(-1).float()


@torch.no_grad()
def predict(model, data, batches):
    model.eval()
    out = torch.zeros_like(data.labels)
    for batch in batches:
        with torch.autocast(device_type=DEVICE, enabled=DEVICE == "cuda"):
            out[batch[-1]] = model(batch, data).sigmoid()
    return out.cpu().numpy()


def train_encoder(
    train,
    test,
    splits,
    base=MODEL,
    epochs=4,
    seed=42,
    use_features=True,
    max_len=144,
    verbose=False,
):
    if base == MODEL:
        from huggingface_hub import snapshot_download

        base = snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "vocab.txt",
                "tokenizer*.json",
                "special_tokens_map.json",
            ],
        )
    torch.set_num_threads(4)
    tokenizer = BertTokenizerFast.from_pretrained(base)
    x = Encoded(train, tokenizer, max_len)
    z = Encoded(test, tokenizer, max_len)
    test_batches = z.batches(range(len(test.chats)))
    oof = np.zeros((epochs, len(train.owner)))
    pred = np.zeros((epochs, len(test.owner)))
    for k, (fit, valid) in enumerate(splits):
        random.seed(seed + k)
        torch.manual_seed(seed + k)
        model = PriceModel(base, x.features.size(1), use_features).to(DEVICE)
        opt = torch.optim.AdamW(
            [
                {"params": [p for p in model.bert.parameters() if p.requires_grad], "lr": 8e-5},
                {
                    "params": list(model.head.parameters()) + list(model.norm.parameters()),
                    "lr": 1e-3,
                },
            ],
            weight_decay=0.01,
        )
        batches = x.batches(fit)
        held_out = x.batches(valid)
        steps = len(batches) * epochs
        schedule = get_linear_schedule_with_warmup(opt, int(steps * 0.08), steps)
        scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
        print(f"ruBERT {k + 1}/{len(splits)}, {DEVICE}, {len(batches)} batches", flush=True)
        for epoch in range(epochs):
            t0 = perf_counter()
            model.train()
            random.shuffle(batches)
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE, enabled=DEVICE == "cuda"):
                    logits = model(batch, x)
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, x.labels[batch[-1]]
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                schedule.step()
            oof[epoch] += predict(model, x, held_out)
            pred[epoch] += predict(model, z, test_batches) / len(splits)
            if verbose:
                from common import VERTICALS, metrics

                answers = train.decode(oof[epoch], dict.fromkeys(VERTICALS, 0.45))
                m = metrics([train.chats[i] for i in valid], answers[valid])
                print(
                    "epoch",
                    epoch + 1,
                    round(perf_counter() - t0, 1),
                    "s",
                    [round(v["f1"], 4) for v in m.values()],
                    flush=True,
                )
    return oof, pred
