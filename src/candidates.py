import re

import price_features as base

NUMBER_PATTERN = r"\d+(?:(?:[.,’']\s*\d+)|(?:[ \u00a0\u202f]+\d{3}(?!\d)))*"
UNIT_PATTERN = r"(?:миллион(?:ов|а)?|мильон(?:ов|а)?|милион|млн|мил(?:ь)?|м[.]?л|лям(?:ов|а)?|тысяч(?:ами|ей|и|у|а)?|тыщ[аиу]?|тысч?|тыш|тис|тсч|тиш|т[ .]*р|т|к|k|м|л|рубл(?:ей|я|ь|е)|руб|р|₽|\$|€|штук|сот(?:ен|ни|ню)|десятк(?:а|ов))"
EXTRA_PATTERNS = [
    re.compile(x, re.I)
    for x in [
        NUMBER_PATTERN + r"[\s.,]*" + UNIT_PATTERN + "(?![а-яёa-z])",
        UNIT_PATTERN + r"\.?\s+" + NUMBER_PATTERN + r"(?!\d)",
        NUMBER_PATTERN
        + r"\s*(?:млн|мил(?:ь)?|м[.]?|лям|миллион(?:а)?)\s*"
        + NUMBER_PATTERN
        + r"(?:\s*"
        + UNIT_PATTERN
        + r")?(?!\w)",
        NUMBER_PATTERN
        + r"\s*[-–—]\s*"
        + NUMBER_PATTERN
        + r"(?:\s*"
        + UNIT_PATTERN
        + r")?(?!\w)",
        NUMBER_PATTERN
        + r"\s*(?:\+\s*(?:ку|коммуналк[ау]|счетчики|счётчики|"
        + NUMBER_PATTERN
        + r")|(?:руб|р)?\s*/\s*(?:мес(?:яц)?|сутки)|(?:руб|р)?\s+в\s+(?:месяц|сутки)|(?:рублей|р)?\s+за\s+(?:квадрат|куб|1\s*кв\.\s*м)|(?:максимум|нал))(?!\w)",
        NUMBER_PATTERN,
        r"(?<!\w)(?:тр[её]хсот|двухсот|пятисот|шести сотен|полцены|пол цены|тыщу|тыщ[ау]|сотен|тысяч|миллиона|миллион)(?!\w)",
        r"(?<!\w)\d+\s*(?:-ку|ть|ток|о|О|мр|лур|рт|тым|тис|тиш)(?!\w)",
    ]
]
MILLION_PATTERN = re.compile(
    r"миллион|мильон|милион|млн|мил|лям|(?<!\w)м(?!\w)|(?<=\d)м(?![а-яё])", re.I
)
THOUSAND_PATTERN = re.compile(
    "тыс|тыщ|тыш|тис|тиш|тсч|(?<![а-яё])(?:к|k|т|тр)(?![а-яё])", re.I
)


def spans(text):
    matches = set(base.spans(text))
    for pattern in EXTRA_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            matches.add((start, end))
            if end < len(text) and text[end] == ".":
                matches.add((start, end + 1))
    for start, end in list(matches):
        span = text[start:end]
        if re.fullmatch(r"\d+(?:[ \u00a0\u202f]+\d{3})+", span):
            for match in re.finditer(r"[ \u00a0\u202f]+", span):
                matches.add((start, start + match.start()))
                matches.add((start + match.end(), end))
    placeholders = [match.span() for match in re.finditer(r"<[^<>\n]{1,100}>", text)]
    return sorted(
        (start, end)
        for start, end in matches
        if not any(
            start >= placeholder_start and end <= placeholder_end
            for placeholder_start, placeholder_end in placeholders
        )
    )


def number(text):
    number_text = re.sub(r"[\s’']", "", text)
    if number_text.count(".") + number_text.count(",") > 1 or re.fullmatch(
        r"\d{1,3}[.,]\d{3}", number_text
    ):
        number_text = number_text.replace(".", "").replace(",", "")
    try:
        return min(float(number_text.replace(",", ".")), 1e18)
    except ValueError:
        return 0.0


def value(text):
    lower_text = text.lower()
    number_matches = list(re.finditer(NUMBER_PATTERN, lower_text))
    million = bool(MILLION_PATTERN.search(lower_text))
    thousand = bool(THOUSAND_PATTERN.search(lower_text))
    multiplier = 1_000_000.0 if million else 1000 if thousand else 1
    if number_matches:
        numbers = [number(match.group()) for match in number_matches]
        amount = numbers[0]
        if (
            len(numbers) > 1
            and million
            and MILLION_PATTERN.search(
                lower_text[number_matches[0].end() : number_matches[1].start()]
            )
        ):
            return (
                amount * 1_000_000.0 + numbers[1] * (1000 if numbers[1] < 1000 else 1),
                amount,
                1_000_000.0,
            )
        if (
            len(numbers) == 1
            and million
            and MILLION_PATTERN.search(lower_text[: number_matches[0].start()])
        ):
            return (
                1_000_000.0 + amount * (1000 if amount < 1000 else 1),
                amount,
                1_000_000.0,
            )
        if len(numbers) > 1 and re.search("[-–—]", lower_text):
            amount = numbers[-1]
        return (amount * multiplier, amount, multiplier)
    total = 0.0
    chunk = 0.0
    word_values = {
        **base.WORD_VALUES,
        "трехсот": 300,
        "трёхсот": 300,
        "двухсот": 200,
        "пятисот": 500,
        "сотка": 100,
    }
    for word in re.findall("[а-яё]+", lower_text):
        if word.startswith(("тысяч", "тыщ")):
            total += (chunk or 1) * 1000
            chunk = 0
        elif word.startswith(("миллион", "мильон", "лям")):
            total += (chunk or 1) * 1_000_000.0
            chunk = 0
        elif word in ("сотен", "сотни"):
            chunk = (chunk or 1) * 100
        else:
            chunk += word_values.get(word, 0)
    return (total + chunk, total + chunk, 1)
