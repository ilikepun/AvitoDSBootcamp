"""Классификатор на символьных n-граммах до и после кандидата и соседних реплик."""

import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import NOISE, feature_matrix


def textviews(data):
    for c, ss in zip(data.chats, data.spans):
        msgs = [m["text"].lower() for m in c.messages]
        for s in ss:
            i = s.message
            prev = " ".join(msgs[max(i - 2, 0) : i])[-110:]
            nxt = " ".join(msgs[i + 1 : i + 3])[:110]
            left = msgs[i][: s.start][-90:]
            right = msgs[i][s.end :][:90]
            row = [left + " # " + right, prev, nxt]
            yield [re.sub(r"\d+", "0", NOISE.sub(" ", t)) for t in row]


def train_linear(train, val, splits):
    ft = feature_matrix(train)
    zt = feature_matrix(val)
    texts = np.array(list(textviews(train)))
    texts2 = np.array(list(textviews(val)))
    oof = np.zeros(len(ft))
    pred = np.zeros(len(zt))
    for k, (fit, valid) in enumerate(splits):
        a, b = np.isin(train.owner, fit), np.isin(train.owner, valid)
        sc = StandardScaler().fit(np.log1p(ft[a]))
        y1 = [sc.transform(np.log1p(ft[a])) * 0.06]
        y2 = [sc.transform(np.log1p(ft[b])) * 0.06]
        y3 = [sc.transform(np.log1p(zt)) * 0.06]
        for ix, w in enumerate([1.0, 0.72, 0.72]):
            tf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=6, sublinear_tf=True)
            y1.append(tf.fit_transform(texts[a, ix]) * w)
            y2.append(tf.transform(texts[b, ix]) * w)
            y3.append(tf.transform(texts2[:, ix]) * w)
        model = LogisticRegression(C=5, max_iter=300, tol=0.0002)
        model.fit(hstack(y1), train.labels[a])
        oof[b] = model.predict_proba(hstack(y2))[:, 1]
        pred += model.predict_proba(hstack(y3))[:, 1] / len(splits)
        print(f"TF-IDF {k + 1}/{len(splits)}", flush=True)
    return oof, pred
