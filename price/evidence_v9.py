import math
import re
from dataclasses import dataclass

from price.common import NONE
from price.intent import clean
from price.offer_roles import plain
from price.service_context import seller_amounts

SPLIT = re.compile(
    r"(?<![\d.,])(?:"
    r"\d{1,3}(?:[ \u00a0]{2,}\d{3}){1,2}|"
    r"\d{1,3}\s+0{2}(?=\s*руб)|"
    r"\d{1,2}[.,]0{4,5}|"
    r"\d{1,2}\s*[мМ]\.\s*\d{1,3}\s*[тТ]\b|"
    r"\d{1,2}\s*[лЛ]\s+\d{3}\s*[тТ]\b|"
    r"\d{1,4}\.\s*(?:т|м|мл)\b(?=\s*[?!.,]?\s*$)|"
    r"\d{1,2} *[.,] +\d{1,2}(?= *[мМ]?\s*(?:$|вазму|возьму|отда))"
    r")(?!\d)(?:\s*(?:₽|р(?:уб(?:лей)?)?\b))?",
    re.IGNORECASE,
)
MISSPELLED = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)?\s*(?:мил[ие]и+он\w*|миль\b|мл\s+н\b|"
    r"тис[ия]?ч\w*|ты[чш]\b|тыщщ?\b|тиш\b|тысч[аи]?|тч\b|"
    r"т\s*/\s*р\b|лур\b|лимона\b|тым\b|(?<=\d)ток\b)(?:\s*руб(?:лей|ля)?\b)?",
    re.IGNORECASE,
)
SLANG = re.compile(
    r"\b(?:к[ао]сарь|стольник|двестиписят|лямон|полцены|пол цены|полтос|"
    r"пят[её]ру|единичку|тр[её]хсот|лимон|сотка)\b",
    re.IGNORECASE,
)
PROPOSE = re.compile(
    r"предлага|заберу|отда[еёдшь]|отда[лмст]|готов[аы]? (?:куп|забр)|дам\b|"
    r"рассмотр|уступ|договор|могу за|торг|сторгу|куплю|предлож[иу]|хочу за|продад"
)
QUOTE = re.compile(
    r"правильно|понял[аи]? верно|это за|указан|написан|в объявлен|"
    r"по описанию|входит|получается|выходит|в профиле|сколько стоит"
)
CASH = re.compile(r"налич|налом|на руках|бюджет|выделил|готов заплат|располага|потолок")
REJECT = re.compile(
    r"не (?:готов|отдам|продам|смогу|интерес|вариант|получится)|дорог|откаж|мало\b|деш[её]в|не дам|нет\b|отказ"
)
MATCH = re.compile(
    r"одна и та же|подойд[её]т|како[йяег]|каки[ех]|на фото|котор[аы]|наличии|по размер|комплект|какая"
)
ASK = re.compile(r"цен[ауы]|сколько|предл[ао][гж]|на как|готовы|сумм|бюджет|расс?чит")
NEG = re.compile(
    r"(не (?:готов|устраив|смогу|буду|могу|беру)|не (?:потян|интерес)|откаж|дорого для|сколько стоит)"
)
BUYBACK = re.compile(
    r"выкуп|скуп|отдам|примете|продать|прода[юм]|продаю|за сколько возьм|сдать|сколько дадите"
)
OTHER = re.compile(
    r"(?:покупал|предлагали|другие|стои[тл]|выставлял|предложили|брали|платил|отдал[аи]? за|рынок|оценка)"
)


def same(a, b):
    """Допускаем пропуск слов 'тысяч' и 'миллионов' в разговорной записи."""
    if not (a > 0 and b > 0):
        return False
    ratio = max(a, b) / min(a, b)
    return any(math.isclose(ratio, v, rel_tol=1e-8) for v in (1, 1000, 1000000))


def normalized(t):
    return clean(t).lower().replace("ё", "е")


def extend(text, span):
    for pattern in (SPLIT, MISSPELLED):
        for m in pattern.finditer(text):
            if m.start() <= span.start < span.end <= m.end():
                return m.group()
    return span.text


@dataclass
class View:
    ix: int
    left: str
    right: str
    before: str
    after: str
    turn: str
    following: str
    first: bool
    echo: bool
    repeats: bool
    response: bool
    counters: bool
    equivalent: list

    @property
    def phrase(self):
        return f"{self.left} # {self.right}"


def views(r):
    if not r.spans:
        return
    msgs = r.chat.messages
    texts = [normalized(plain(m["text"])) for m in msgs]
    sellers = [i for i, m in enumerate(msgs) if m["side"] and texts[i]]
    amounts = {i: list(seller_amounts(texts[i])) for i in sellers}
    values = [s.value() for s in r.spans]
    for j, s in enumerate(r.spans):
        i = s.message
        raw = msgs[i]["text"]
        prev = [k for k in sellers if k < i]
        nxt = [k for k in sellers if k > i]
        a = prev[-1] + 1 if prev else 0
        b = nxt[0] if nxt else len(msgs)
        others = [
            k
            for k in nxt[:3]
            if all(msgs[h]["side"] or not texts[h] for h in range(b, k))
        ]
        before = " ".join(texts[k] for k in prev[-2:])[-210:]
        after = " ".join(texts[k] for k in others)[:230]
        left, right = normalized(raw[: s.start])[-100:], normalized(raw[s.end :])[:100]
        later = " ".join(texts[i + 1 : b])[:80].strip()
        equiv = [h for h, v in enumerate(values) if h != j and same(v, values[j])]
        echo = any(same(x, values[j]) for k in prev for x in amounts[k])
        matched = any(same(x, values[j]) for k in others for x in amounts[k])
        counter = any(
            x >= 5 and not same(x, values[j]) for k in others for x in amounts[k]
        )
        yield View(
            j,
            left,
            right,
            before,
            after,
            " ".join(texts[a:b]),
            later,
            not prev,
            echo,
            bool(equiv),
            matched,
            counter,
            equiv,
        )


def offers(r, v):
    s = r.spans[v.ix]
    left, right = v.left, v.right
    val = s.value()
    if not val or val > 1e9:
        return
    if re.search(
        r"\b(?:могу|есть|сейчас|меня|максимум|сумма|бюджет)\s*$", left
    ) and re.match(r"^(?:это )?(?:мой )?(?:потолок|предел|максимум|край)\b", right):
        return "limit"
    if (
        re.search(
            r"(?:к приобретению|готов(?:а|ы)? (?:купить|взять)|(?:могу|готов) забрать) за\s*$",
            left,
        )
        and not NEG.search(left)
        and not re.search(r"дорого|не интересно", right)
        and not v.echo
    ):
        return "purchase"
    if (
        re.search(
            r"(?:вижу (?:ее )?цену|цену вижу(?: в)?|цена видится|моя цена|хочу за|хотел бы за)\s*[:\-]?$",
            left,
        )
        and not QUOTE.search(v.phrase)
        and not re.search(r"у вас|в описании|на сайте", v.turn)
    ):
        return "valuation"
    if (
        re.search(r"\bторг на$", left)
        and re.search(r"возмож|реал", right)
        and v.response
        and REJECT.search(v.after)
    ):
        return "seller_interprets"
    if (
        re.search(r"\b(?:тысячи?|тыщ[иу]?) за$", left)
        and not OTHER.search(v.phrase)
        and not re.match(r"-\s*\d", right)
        and not re.search(r"\b(?:км|час|дн|штуки)\b", right)
    ):
        return "prefix"
    if (
        val >= 5
        and not right.strip("?!. ")
        and not left.strip("?!. ")
        and not v.echo
        and re.match(
            r"^(?:а )?(?:за )?(?:отд[ао]|уступ|забер|возьм|куплю|готов забрать|договор|рассмотр)",
            v.following,
        )
    ):
        return "split_turn"
    if (
        re.search(r"(?:^| )за$", left)
        and re.match(
            r"^(?:я )?(?:куплю|заберу|возьму|готов[аы]? купить|готов[аы]? взять)\b",
            right,
        )
        and not NEG.search(v.phrase)
    ):
        return "commit"
    if (
        val >= 1000
        and not left
        and not right
        and v.first
        and v.counters
        and len(r.spans) <= 2
        and re.fullmatch(r"[\d., ]+", v.after)
    ):
        return "counter"
    if r.cat == "Services":
        if r.kind in "VES" and r.events[v.ix] in "OTKF":
            if v.repeats and any(r.events[k] in "FT" for k in v.equivalent):
                return "repeated_ask"
            if (
                v.after
                and REJECT.search(v.after)
                and re.search(
                    r"(?:за (?:эту|данную|такую) цен|дорог|цен[аеу]|не интерес)",
                    v.after,
                )
            ):
                return "rejected_ask"
        if (
            r.events[v.ix] == "W"
            and re.search(
                r"\b(?:мне|нам)\b.{0,23}(?:выстав|предл|насчита|озвуч|объяв|посчита|сказа)",
                left,
            )
            and not NEG.search(v.turn)
            and not re.search(r"мошенник|самозван", v.turn)
        ):
            return "quote_for_job"
        if (
            v.first
            and re.search(r"цена\s*$", left)
            and right.startswith("?")
            and not QUOTE.search(v.turn)
        ):
            return "question"
        if re.search(
            r"\b(?:можно|хочу|хотел[аи]? бы|хотим) записаться\b.{0,52}за$", left
        ):
            return "booking"
        if v.echo and re.search(
            r"^(?:хорошо|договорились|давайте|я соглас|устраивает)", v.turn
        ):
            return "agreed"


def reference(r, v):
    if r.tags[v.ix] in "BIFT" or r.cat == "Services":
        return
    if PROPOSE.search(v.phrase) or CASH.search(v.phrase):
        return
    if r.tags[v.ix] == "Q":
        if (
            v.echo
            and re.match(r"^(?:это|то есть|т.е.|получается|итого)\s*$", v.left)
            and "?" in v.right
        ):
            return "echo"
        if re.search(
            r"правильно понимаю|верно понимаю|цена верн|цена актуальна|это окончательн",
            v.turn,
        ):
            return "confirm"
        if re.search(r"котор\w* за$|интересует за$", v.left) and MATCH.search(
            v.phrase + " " + v.before
        ):
            return "identify"
        if re.search(r"за$", v.left) and re.search(
            r"^(?:како[йге]|кака[я]|они подо|в наличии|это )", v.right
        ):
            return "identify"
    if r.tags[v.ix] == "S" and re.search(
        r"выставля|продал бы|хочу продать|за скольк[оа] продам|продать за", v.phrase
    ):
        return "own_item"
    if r.tags[v.ix] == "C" and re.search(
        r"плюс # с меня|мо[её]й доплат|доплат[ауые]|доплатить", v.phrase
    ):
        return "surcharge"
    if (
        re.search(r"^(?:могу )?(?:дать )?сразу[, ]+остал", v.right)
        and len(r.spans) == 1
    ):
        return "advance"


def propose(r):
    found = []
    if r.old == NONE:
        for raw in r.chat.buyer():
            for m in SLANG.finditer(raw):
                if PROPOSE.search(
                    normalized(raw[max(0, m.start() - 40) : m.end() + 40])
                ):
                    found.append(("slang", m.group()))
    for v in views(r):
        j = v.ix
        s = r.spans[j]
        raw = r.chat.messages[s.message]["text"]
        value = extend(raw, s)
        if r.old == NONE:
            reason = offers(r, v)
            if reason:
                found.append((reason, value))
            if value != s.text and (r.prob[j] >= 0.1 or PROPOSE.search(v.phrase)):
                found.append(("joined", value))
        elif s.text == r.old:
            if value != s.text:
                found.append(("format", value))
            reason = reference(r, v)
            if reason:
                found.append((reason, NONE))
            if (
                r.cat == "Services"
                and r.events[j] in "CP"
                and r.tags[j] == "A"
                and not v.echo
            ):
                found.append(("comparison", NONE))
            if r.cat != "Services" and re.search(
                r"(?:ваша|ваш) (?:крайняя |последняя )?цен", v.right
            ):
                earlier = [
                    z
                    for z in range(j)
                    if r.prob[z] > 0.08
                    and re.search(
                        r"обсужда|соглас|рассмотр|отдад|заберу|продад",
                        normalized(r.chat.messages[r.spans[z].message]["text"]),
                    )
                ]
                if earlier and not v.repeats:
                    found.append(("last_price", r.spans[earlier[-1]].text))
            for z in v.equivalent:
                candidate = r.spans[z]
                if r.tags[z] in "CQANR" or r.prob[z] < 0.03 or r.events[z] in "CPNQR":
                    continue
                if len(candidate.text) > len(s.text) and candidate.message != s.message:
                    found.append(("fuller", candidate.text))
    return list(dict.fromkeys(found))
