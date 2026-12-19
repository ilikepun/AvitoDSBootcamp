import re

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from price.common import VERTICALS
from price.evidence_v9 import (
    ASK,
    BUYBACK,
    CASH,
    MATCH,
    NEG,
    OTHER,
    PROPOSE,
    QUOTE,
    REJECT,
    normalized,
    views,
)

MARKERS = [
    PROPOSE,
    QUOTE,
    CASH,
    REJECT,
    MATCH,
    ASK,
    NEG,
    BUYBACK,
    OTHER,
    *map(
        re.compile,
        (
            r"\bза\s*#",
            r"\b(до|по|от|на|под)\s*#",
            r"налич|налом|бюджет|располага|на руках|рассчитыв",
            r"макс|миним|рассчит|предел|потолок|край|лимит|не более",
            r"соглас|пойдет|по рукам|куплю|давай|готов|возьму|рассмотр",
            r"мне|меня|мой|хочу|для себя|нам|мы |у нас",
            r"искать|купить|ищу|приобрест|приед|надума|интересно|забрал|хотел",
            r"сделае|сторгу|договор|отда|отдо|забер|уступ|вазму|беру",
            r"даю|могу|предложить|предлага|если|можно|возмож|интерес",
            r"может|хотя бы|дешевле|больше|меньше|дороже|еще",
            r"устраива|устроит|подойдет|уложи|уступ|отда[лмст]|готовы",
            r"обмен|бартер|допла|добав|скину|скидк|сверху|плюс",
            r"сразу|залог|рассрочк|первый|взнос|остаток|остальн|месяц|банк",
            r"расход|платить|платеж|кредит|ипотек|доставк|комисси|торга",
            r"друг|предложили|сказали|посчита|договорил|договари|выставл|наш[ле]",
            r"стоит|стоял|покупал|предлагали|брал|стоил|рынок|оценк|взял",
            r"выходит|входит|должно быть|в описан|у вас|в объяв|правильно",
            r"какой|какая|размер|какие|почему|за что|только за|что за|сколько",
            r"день|час|возраст|пробег|год|метр|кв\b|объем|мощност|месяц",
            r"штук|лет|сколько|количеств|гр\b|кг\b|размер|рост|наличии",
            r"сегодня|вечер|утром|после|подъеду|врем|подскаж|завтра",
            r"оплат|гарант|сниму|поедет|сдадите|работу|закажу|на дом",
            r"ваш[аиуе]? |сами|эт[ауио] |судя|вижу|такое|раньше|котор",
            r"\bцен[аыеу]|торг|интерес|на какую|сумм|ден[ье]г|дороговато",
            r"мало|спасибо|не смо|отказ|не готов|не интересно|к сожалению",
            r"^нет\b|откаж|приезжа|уже прод|да\b|нет спасибо|подумаю|забирай",
            r"^#\s*[?.!]*$",
            r"\bэто\s*#|#\s*это\b",
            r"\?$",
            r"\d",
        ),
    ),
]


def features(r):
    values = [s.value() for s in r.spans]
    n = len(values)
    buyers = r.chat.buyer()
    for v in views(r):
        j = v.ix
        s = r.spans[j]
        l, h = v.left, v.right
        m = normalized(r.chat.messages[s.message]["text"])
        phrase = f"{l[-42:]} # {h[:42]}".strip()
        texts = (phrase, v.before[-84:], v.after[:96], v.following[:62])
        masks = [bool(rx.search(x)) for x in texts for rx in MARKERS]
        first = j == 0
        last = j + 1 == n
        x = [
            *(r.cat == k for k in VERTICALS),
            first,
            last,
            v.first,
            v.echo,
            v.repeats,
            v.response,
            v.counters,
            any(t < j for t in v.equivalent),
            any(t > j for t in v.equivalent),
            len(v.equivalent),
            bool(v.before),
            bool(v.after),
            matched_unit(s),
            s.currency != "",
            s.scale != "",
            s.number.isdigit(),
            s.number.endswith("00"),
            s.number.endswith("0"),
            s.number[0].isdigit(),
            len(s.text),
            len(s.number),
            len(l),
            len(h),
            len(v.turn),
            len(v.after),
            len(buyers),
            n,
            j,
            n - 1 - j,
            len(m),
            s.message,
            len(r.chat.messages) - s.message,
            min(values) == values[j],
            max(values) == values[j],
            values[j],
            values[j] in range(1950, 2031),
            values[j] >= 1000,
            values[j] >= 100000,
            h.startswith("?"),
            l.endswith("за"),
            bool(re.search(r"\d\s*(?:[+./-]|до)$", l)),
            bool(re.match(r"[-/:xх*%]|(?:км|час|кв|см|года|лет|шт)\b", h)),
            *masks,
        ]

        masked = re.sub(
            r"\d+(?:[.,]\d+)*",
            "0",
            " ".join(
                (
                    "кл " + texts[0],
                    "затем " + texts[3],
                    "ответ " + texts[2],
                    "до " + texts[1],
                )
            ),
        )
        yield (x, masked)


def matched_unit(s):
    return int(bool(s.scale or s.currency))


def matrices(rows):
    x, text = zip(*(f for r in rows for f in features(r)))
    owner = np.repeat(np.arange(len(rows)), [len(r.spans) for r in rows])
    y = np.array([s.text == r.y for r in rows for s in r.spans], int)
    return np.asarray(x, dtype=np.float32), np.asarray(text), owner, y


def predict(rows):
    x, t, owner, y = matrices(rows)
    fold = np.array([r.fold if r.split == "train" else -1 for r in rows])[owner]
    new = fold < 0
    folds = sorted(set(fold) - {-1})
    prob = np.zeros((len(owner), 2))
    predictions = np.zeros((len(owner), len(folds)))
    for column, k in enumerate(folds):
        fit = (fold >= 0) & (fold != k)
        test = (fold == k) | new
        tf = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=5,
            sublinear_tf=True,
            dtype=np.float32,
        )
        scale = StandardScaler()
        features_fit = csr_matrix(
            np.clip(scale.fit_transform(np.log1p(x[fit])), -5, 5) * 0.073
        )
        features_test = csr_matrix(
            np.clip(scale.transform(np.log1p(x[test])), -5, 5) * 0.073
        )
        train = hstack((features_fit, tf.fit_transform(t[fit])), format="csr")
        valid = hstack((features_test, tf.transform(t[test])), format="csr")
        linear = LogisticRegression(C=4, max_iter=500, tol=0.0002)
        linear.fit(train, y[fit])
        cat = CatBoostClassifier(
            iterations=350,
            depth=6,
            learning_rate=0.075,
            l2_leaf_reg=4,
            random_seed=400 + int(k),
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        cat.fit(x[fit], y[fit])
        scores = np.column_stack(
            [linear.predict_proba(valid)[:, 1], cat.predict_proba(x[test])[:, 1]]
        )
        prob[test] += scores
        predictions[test, column] = scores.mean(1)
        predictions[fold == k] = predictions[fold == k, column, None]
        print(f"Проверяющие модели, часть {k}", flush=True)
    prob[new] /= len(folds)
    return np.split(
        np.column_stack([prob, predictions]),
        np.cumsum([len(r.spans) for r in rows])[:-1],
    )
