import json
import math
import re

import numpy as np

from structures import BaseFeatures, CandidateIndex

NONE = "NONE"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
NUMBER_PATTERN = re.compile(r"\d+(?:(?:[.,:]\d+)|(?:[ \u00a0\u202f]+\d{3}(?!\d)))*")
SUFFIX_PATTERN = re.compile(
    r"^[ \u00a0\u202f]*(?:тысяч(?:ами|ей|и|у|а)?|тыщ[аиу]?|тысч?|миллион(?:ов|а)?|мильон(?:ов|а)?|млн|мил|мл|лям(?:ов|а)?|рубл(?:ей|я|ь)|руб|р[эуб]?|т[ .]*р|т|к|k|м|₽|\$|€|штук|доллар(?:ов|а)?|дирхам)(?![а-яёa-z])",
    re.I,
)
WORDS = "один одну два две три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот полтора полтинник сотку сотка десятку тысячу тысяча тыщу тысячи миллион миллиона миллионов мильон милион лям лимон полмиллиона пару пятёрку единичку двестиписят".split()
WORD_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(WORDS) + r")(?!\w)", re.I)
WORD_VALUES = {
    "один": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "полтора": 1.5,
    "полтинник": 50,
    "сотку": 100,
    "тысячу": 1000,
    "тысяча": 1000,
    "миллион": 1000000.0,
    "лям": 1000000.0,
    "полмиллиона": 500000.0,
}
CONTEXT_CUES = [
    re.compile(x, re.I)
    for x in [
        r"\bза\s*$",
        r"\bдо\s*$",
        r"\bот\s*$",
        r"максимум|потолок|бюджет|предел|край",
        r"предлага|предлож|готов|могу|можем|давай|рассмотр|уступ|отда|прода|забер|куп|возьм|сдад|сним|договор|устро",
        r"торг|скин|сниз|сброс|скидк",
        r"на руках|в наличии|есть|только|не более|не больше|не потяну|располага|рассчитыва",
        r"достав|пересыл|отправ",
        r"обмен|доплат",
        r"год|месяц|дней|час|минут|\bкм\b|метр|квадрат|размер|штук|процент|пробег",
        r"цен|стоим|стоит|сколько",
        r"дорог|дешев|дешёв",
        r"руб|тысяч|миллион|тыс|млн",
        r"\b(?:не|нет)\b",
        r"здравствуйте|привет|добрый|доброе|доброго",
        r"сегодня|завтра|сразу|налич",
        r"покупал|купил|продаю|брали|брал|наш[её]л|видел",
    ]
]


def spans(text):
    matches = set()
    for match in list(NUMBER_PATTERN.finditer(text)) + list(
        WORD_PATTERN.finditer(text)
    ):
        start, stop = match.span()
        matches.add((start, stop))
        end = stop
        if match.re is NUMBER_PATTERN and re.search(r"\s", match.group()):
            for digit_match in re.finditer(r"\d+", match.group()):
                matches.add((start + digit_match.start(), start + digit_match.end()))
        for _ in range(2):
            suffix_match = SUFFIX_PATTERN.match(text[end:])
            if not suffix_match:
                break
            end += suffix_match.end()
            matches.add((start, end))
            if end < len(text) and text[end] == ".":
                matches.add((start, end + 1))
                end += 1
        if match.re is WORD_PATTERN:
            word_end = stop
            for _ in range(3):
                whitespace = re.match(r"\s+", text[word_end:])
                if not whitespace:
                    break
                digit_match = WORD_PATTERN.match(text, word_end + whitespace.end())
                if not digit_match:
                    break
                word_end = digit_match.end()
                matches.add((start, word_end))
                suffix_match = SUFFIX_PATTERN.match(text[word_end:])
                if suffix_match:
                    matches.add((start, word_end + suffix_match.end()))
    return sorted(matches)


def value(text):
    lower_text = text.lower()
    match = NUMBER_PATTERN.search(lower_text)
    if match:
        number_text = re.sub(r"\s", "", match.group())
        if number_text.count(".") + number_text.count(",") > 1 or re.fullmatch(
            r"\d{1,3}[.,]\d{3}", number_text
        ):
            number_text = number_text.replace(".", "").replace(",", "")
        try:
            amount = min(float(number_text.replace(",", ".").replace(":", ".")), 1e18)
        except ValueError:
            amount = 0
        suffix = lower_text[match.end() :].strip()
        multiplier = 1
        if re.match(r"(?:мл|мил|лям|м\b)", suffix):
            multiplier = 1e6
        elif re.match(r"(?:ты|т\b|тр|к\b|k\b)", suffix):
            multiplier = 1000
        return amount * multiplier, amount, multiplier
    amount = sum(WORD_VALUES.get(word, 0) for word in re.findall(r"\w+", lower_text))
    return amount, amount, 1


def clean(text):
    return re.sub(r"\d+", "0", text.lower())


def build(dialogs, span_fn=spans, value_fn=value):
    numeric_features = []
    text_features = []
    labels = []
    dialog_indices = []
    candidate_spans = []
    for dialog_index, row in enumerate(dialogs.itertuples(index=False)):
        messages = json.loads(row.payload)
        positions = []
        buyer_messages = []
        for message_index, message in enumerate(messages):
            text = message["text"]
            if not message["side"]:
                buyer_messages.append(message_index)
                for span_start, span_end in span_fn(text):
                    positions.append(
                        (message_index, span_start, span_end, text[span_start:span_end])
                    )
        amounts = [
            value_fn(span)[0] for message_index, span_start, span_end, span in positions
        ]
        max_amount = max(amounts, default=0)
        for message_index, span_start, span_end, span in positions:
            text = messages[message_index]["text"]
            left_text = text[:span_start]
            right_text = text[span_end:]
            amount, base_amount, multiplier = value_fn(span)
            before = left_text[-80:]
            after = right_text[:80]
            previous_text = messages[message_index - 1]["text"] if message_index else ""
            next_text = (
                messages[message_index + 1]["text"]
                if message_index + 1 < len(messages)
                else ""
            )
            same_message = [
                position for position in positions if position[0] == message_index
            ]
            left_count = sum(position[2] <= span_start for position in same_message)
            right_count = sum(position[1] >= span_end for position in same_message)
            features = [int(row.vertical == context) for context in VERTICALS] + [
                math.log1p(amount),
                math.log1p(base_amount),
                math.log10(multiplier),
                len(span),
                len(text),
                span_start,
                span_end,
                len(text) - span_end,
                message_index,
                message_index / (len(messages) or 1),
                len(messages),
                len(buyer_messages),
                len(positions),
                len(same_message),
                left_count,
                right_count,
                int(message_index == buyer_messages[0]),
                int(message_index == buyer_messages[-1]),
                int(amount == max_amount),
                math.log1p(max_amount),
                sum(other_amount > amount for other_amount in amounts),
                sum(other_amount == amount for other_amount in amounts),
                math.log1p(amount) / (1 + math.log1p(max_amount)),
                sum(character.isdigit() for character in span),
                int(bool(re.search(r"[a-zа-яё₽$€]", span, re.I))),
                int(" " in span),
                int("." in span),
                int("," in span),
                int(span.endswith(".")),
                int(span.isdigit()),
                int(bool(re.search(r"\d", span))),
                int(not left_text.strip()),
                int(not right_text.strip(" ?!.,\n")),
                int("?" in text),
                int(bool(re.match(r"\s*[-–—]", right_text))),
                int(bool(re.search(r"[-–—]\s*$", left_text))),
                int(bool(re.search(r"\d\s*$", left_text))),
                int(bool(re.match(r"\s*\d", right_text))),
                int(bool(SUFFIX_PATTERN.match(right_text))),
                int(bool(re.search(r"\w$", left_text))),
                int(bool(re.match(r"\w", right_text))),
                int(span in previous_text),
                int(span in next_text),
            ]
            for cue in CONTEXT_CUES:
                features.extend(
                    [
                        int(bool(cue.search(context)))
                        for context in (before, after, text, previous_text)
                    ]
                )
            candidate_context = clean(before) + " zzpricezz " + clean(after)
            shape = re.sub(r"\d", "D", span.lower())
            text_features.append(
                (
                    candidate_context,
                    " ".join(
                        [
                            row.vertical,
                            clean(text[:250]),
                            " zzprevzz ",
                            clean(previous_text[-90:]),
                            " zznextzz ",
                            clean(next_text[:90]),
                        ]
                    ),
                    shape
                    + " "
                    + clean(before[-22:])
                    + " zzpricezz "
                    + clean(after[:24]),
                )
            )
            numeric_features.append(features)
            dialog_indices.append(dialog_index)
            candidate_spans.append(span)
            labels.append(int(span == getattr(row, "target", None)))
    return BaseFeatures(
        numeric_features=np.asarray(numeric_features, dtype=np.float32),
        text_features=text_features,
        labels=np.asarray(labels, dtype=np.int8),
        candidates=CandidateIndex(
            dialog_indices=np.asarray(dialog_indices, dtype=np.int32),
            spans=np.asarray(candidate_spans, dtype=object),
        ),
    )
