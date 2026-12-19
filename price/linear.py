import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from price.features import NOISE, feature_matrix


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
    ft = np.log1p(feature_matrix(train))
    zt = np.log1p(feature_matrix(val))
    texts = np.array(list(textviews(train)))
    other_texts = np.array(list(textviews(val)))
    oof = np.zeros(len(ft))
    pred = np.zeros(len(zt))
    for k, (fit, valid) in enumerate(splits):
        a, b = np.isin(train.owner, fit), np.isin(train.owner, valid)
        sc = StandardScaler().fit(ft[a])
        train_blocks = [sc.transform(ft[a]) * 0.06]
        valid_blocks = [sc.transform(ft[b]) * 0.06]
        test_blocks = [sc.transform(zt) * 0.06]
        for ix, w in enumerate([1.0, 0.72, 0.72]):
            tf = TfidfVectorizer(
                analyzer="char", ngram_range=(3, 5), min_df=6, sublinear_tf=True
            )
            train_blocks.append(tf.fit_transform(texts[a, ix]) * w)
            valid_blocks.append(tf.transform(texts[b, ix]) * w)
            test_blocks.append(tf.transform(other_texts[:, ix]) * w)
        model = LogisticRegression(C=5, max_iter=300, tol=0.0002)
        model.fit(hstack(train_blocks), train.labels[a])
        oof[b] = model.predict_proba(hstack(valid_blocks))[:, 1]
        pred += model.predict_proba(hstack(test_blocks))[:, 1] / len(splits)
        print(f"TF-IDF {k + 1}/{len(splits)}", flush=True)
    return oof, pred
