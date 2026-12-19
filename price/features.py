import math
import re

import numpy as np

from price.common import VERTICALS

PATTERNS = [
    r"\bза$",
    r"\bдо$",
    r"\bот$",
    r"\b(?:на|по|в|с|к|из)$",
    r"[-–—]$",
    r"бюджет|рассчитыва|раcсчитыва|уложи|располага|сумм|потолок|предел",
    r"предл[оа]|да[мю]\b|дать\b|дава[йи]|давайте|готов|возьм|купл|плачу|заб[еи]р",
    r"больше|не более|макс|край|последн|только|налич|на рук|есть|могу|устро",
    r"дешев|стоит|стоимость|поч[её]м|цена|сколько|наш[её]л|объявлен|указа",
    r"скин|скид|сброс|уступ|доставк|доплат|перв[а-я]+ взнос|обмен|торг",
    r"^[-–—]",
    r"^\?",
    r"^(\+|с\s|и\s|за\s|на\s|в\s)",
    r"отда|отд[оа]д|отд[ао]ш|прода|прод[оа]д|отпуст|уступ|устро|отпуск|сдад",
    r"приед|заб[еи]р|купл|готов|возьм|беру|возму|предл[ао]|смотр|дава|дорог|пойд",
    r"договор|вариант|можно|реаль|подой|соглас|получ|рассмотр|интерес|налич|макс|бюджет",
    r"^(?:шт|ч\b|час|дн|день|мин|год|г\b|лет|мес|км|мм|см|кг|кв|тон|метр|сот|рубл.+дост)",
    r"скин|скид|сброс|доплат|обмен|торг|стоит|верно|правильно|цена",
    r"цен|бюджет|предлаг|сколько|рассчит|хотит|хотел|дадите|вариант|готов|торг",
    r"нет|мал[оа]|низк|меньше|дороже|дешевле|смешно|не интерес|исключ|торг|край|миним|низ|увы|цен",
    r"да\b|хорош|соглас|дава|ладно|приезжа|забир|устро|возможно|могу|отдам|извини",
    r"\d",
    r"бюджет|предлож|максим|рассчиты|договор|заберу|отдад|дорого",
]
RULES = [re.compile(p) for p in PATTERNS]
NOISE = re.compile(r"<[^<>]{1,45}>|\\u[0-9a-f]{4}", re.IGNORECASE)


def context_features(left, right, prev, reply, prior, following):
    local = left + " # " + right
    tests = [
        (left, r"\bза\s*$|\bпо\s*$|предл[оа]\w*\s*$"),
        (left, r"бюджет|рассчитыв|расч[её]т|располага|смет[ае]|ор[ие]ентир|имею"),
        (left, r"макс|более|больше|не выше|не дороже|до\b|рамках|пределах|только"),
        (
            left,
            r"нашл|наш[её]л|брал|покупал|предлагали|други[ех]|продал|объявлен|указа",
        ),
        (left, r"обмен|доплат|скидк|сбро|скину|минус|доставк|рассрочк|плат[её]ж"),
        (left, r"отда[лм]|хочу|хотел|отдал|планир|соглас|предл[ао]|могу|готов"),
        (left, r"\d\s*[-–—]\s*$|от\s*\d+.{0,12}до$"),
        (right, r"^[-–—]\s*\d|^до\s*\d"),
        (
            right,
            r"^(\s|[.!?,…])*(край|макс|потолок|на руки|налич|нал\b|больше|есть|только|бюджет)",
        ),
        (right, r"^(тыс|мил|руб|т\b|р\b|₽|кило|лям)"),
        (right, r"^(доплат|скин|скидк|сбро|предопл|предоплат|доставк)"),
        (
            right,
            r"заб[еи]р|забра|отда[мт]|сделае|возьм|можете|сможете|рассм|отпуст|дадите|готов",
        ),
        (
            right,
            r"^(\W)*(это|за что|в объяв|у вас|правиль|цена|стоит|указа|верно|получается)",
        ),
        (
            right,
            r"^(кг|руб\w* за достав|сот|тр[а-я]|шту|руб\w* с чел|тыс.*км|квад|процент|шт|высот|х|раз|года|руб.*скид|литр|двер|чел|метр|л[. ]|сут|гб|gb)",
        ),
        (
            local,
            r"договор|по рукам|сойдем|сойд[её]м|устро|вариант|подойдет|можно|давай|соглас",
        ),
        (local, r"готов|забер|прие[дз]|возьм|выкуп|покуп|могу|беру|купл|сегодня|налич"),
        (local, r"предлага|предлож|отдад|отдаш|прода[еёшд]|продад|сдад"),
        (local, r"нужн|хотел|хочу|желател|дава|туда|интерес|ищу|рассмотр"),
        (local, r"обмен|доплат|скидк|доставк|рассрочк|взнос|плат[её]ж"),
        (
            local,
            r"сколько|стоит|стоимость|правил|верно|указа|в объяв|получается|выходит",
        ),
        (prev, r"бюджет|рассчит|потратить|планир|желаем|предлаг|готовы|вариант|хотели"),
        (prev, r"сколько|какую|предлож|ваш[аиу]? цен|почем|за что|хотите|сумм|дадите"),
        (prev, r"цен|тыс|руб|₽|дорог|мал[оа]|нет|\d{3}"),
        (prev, r"\?"),
        (
            reply,
            r"мал[оа]|нет|не[ т]|ниже|низк|смешно|не интерес|меньше|дорого|дешев|увы|удач|цен|спасибо",
        ),
        (
            reply,
            r"отда|прод|край|мин[ие]|последн|максим|скину|уступ|торг|сниз|хотя бы|готов|дава",
        ),
        (reply, r"забир|приезжа|хорош|соглас|адрес|ладно|догов|забра|встрет"),
        (reply, r"^(\W|ну )*(нет|мал|не\b|дорог|да\b|отказ|миним|низк)"),
        (
            prior,
            r"дорог|скидк|торг|уступ|цен|сколько|бюджет|отдад|заб[еи]|купить|предл[оа]",
        ),
        (
            following,
            r"налич|купл|заб[еи]|готов|приед|надума|подума|больше|вар[иа]|предл[оа]|бюджет",
        ),
    ]
    return [bool(re.search(pattern, context)) for context, pattern in tests]


def chat_features(chat, spans):
    if not spans:
        return
    messages = chat.messages
    texts = [m["text"].lower() for m in messages]
    values = [s.value() for s in spans]
    seller = [i for i, m in enumerate(messages) if m["side"]]
    all_buyer = " ".join(t for j, t in enumerate(texts) if not messages[j]["side"])
    for j, s in enumerate(spans):
        i = s.message
        msg = texts[i]
        before = NOISE.sub(" ", msg[: s.start]).rstrip()
        after = NOISE.sub(" ", msg[s.end :]).lstrip()
        left, right = before[-45:], after[:45]
        prev = next((texts[k] for k in reversed(seller) if k < i), "")[-150:]
        reply = next((texts[k] for k in seller if k > i), "")[:150]
        value = values[j]
        digits = re.sub(r"\D", "", s.number)
        suffix = s.text[len(s.number) :].lower()
        contexts = [left] * 10 + [right] * 8 + [prev, reply, reply, reply, all_buyer]
        same = [x for x in spans if x.message == i]
        prior = next(
            (texts[k][-100:] for k in range(i - 1, -1, -1) if not messages[k]["side"]),
            "",
        )
        following = next(
            (
                texts[k][:100]
                for k in range(i + 1, len(texts))
                if not messages[k]["side"]
            ),
            "",
        )
        yield [
            *[chat.vertical == v for v in VERTICALS],
            math.log1p(value),
            len(digits),
            len(digits) - len(digits.rstrip("0")),
            not digits,
            bool(s.scale),
            bool(s.currency),
            s.scale.lower() == "м",
            "₽" in suffix,
            bool(re.search(r"[.,]", s.number)),
            bool(re.search(r"\s", s.number)),
            bool(re.search(r"тыс|мил|руб|млн|лям|тр", suffix)),
            digits.startswith("0"),
            1900 <= value <= 2035,
            value in (1, 2, 3, 4, 5),
            len(s.text),
            len(messages),
            i,
            i / max(1, len(messages) - 1),
            len(spans),
            len(same),
            j,
            len(spans) - j - 1,
            s == same[0],
            s == same[-1],
            value == max(values),
            any(v > value for v in values[j + 1 :]),
            any(v > value for v in values[:j]),
            s.number in prev,
            s.number in reply,
            sum(x.text == s.text for x in spans),
            len(msg),
            len(before),
            len(after),
            not before,
            not after,
            not (before or after),
            bool(re.match(r"^\W*$", after)),
            re.search(r"\w$", msg[: s.start]) is not None,
            re.match(r"\w", msg[s.end :]) is not None,
            "?" in msg,
            "?" in right[:16],
            bool(re.match(r"[%:/хx*+]", right)),
            bool(re.search(r"[:/хx*+]\s*$", left)),
            bool(
                re.search(r"\bза\s*$", left)
                and re.search("отда|прода|заб|бер|возь", right)
            ),
            *context_features(left, right, prev, reply, prior, following),
            bool(re.search(rf"(?<!\d){re.escape(s.number)}(?!\d)", prev)),
            bool(re.search(rf"(?<!\d){re.escape(s.number)}(?!\d)", reply)),
            len(prev),
            len(reply),
            i > 0 and messages[i - 1]["side"],
            i + 1 < len(messages) and messages[i + 1]["side"],
            len(all_buyer),
            len(before.split()),
            len(after.split()),
            len(prev.split()),
            len(reply.split()),
            *[bool(rule.search(t)) for rule, t in zip(RULES, contexts, strict=True)],
        ]


def feature_matrix(dataset):
    return np.asarray(
        [
            row
            for c, spans in zip(dataset.chats, dataset.spans)
            for row in chat_features(c, spans)
        ],
        dtype=np.float32,
    )
