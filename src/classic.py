import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import price_features
from candidates import spans, value
from data_utils import candidate_records, fingerprint, load_splits
from decision import select_predictions, tune_thresholds
from metrics import metric
from price_features import NONE, VERTICALS
from structures import ClassicFeatures

CONTEXT_CUES = [
    re.compile(s, re.I)
    for s in [
        "отдам|продам|продаю|выкуп|скуп|заберите|купите|покупаете",
        "покупал|покупала|брал|брала|наш[её]л|видел|другие|другой|предложили|сказали",
        "бюджет|предел|потолок|на руках|рассчитываю|максимум",
        "уступ|торг|заберу|куплю|готов|возьму|соглас|устро|отдадите",
        "дорого|отказ|не могу",
        "достав|скидк|доплат|обмен|пересыл",
        r"градус|метр|м²|квадрат|см\b|мм\b|размер|пробег|год|гб\b|час|минут|день|дата",
        "стоимость|цен[ауеы]|сколько|стоит|сумм|руб|тысяч",
        "слайд|штук|карточ|за час|за сутки|в месяц|за метр|за куб",
        "время|окошк|запис|свобод|занят|телефон|код|номер",
    ]
]


def dialog_features(row):
    extra_features = []
    candidate_contexts = []
    messages = json.loads(row.payload)
    positions = [
        (message_index, span_start, span_end, message["text"][span_start:span_end])
        for message_index, message in enumerate(messages)
        if not message["side"]
        for span_start, span_end in spans(message["text"])
    ]
    seller_prices = [
        (message_index, value(message["text"][span_start:span_end])[0])
        for message_index, message in enumerate(messages)
        if message["side"]
        for span_start, span_end in spans(message["text"])
    ]
    buyer_text = " ".join(
        message["text"] for message in messages if not message["side"]
    )
    seller_text = " ".join(message["text"] for message in messages if message["side"])
    dialog_text = (
        row.vertical
        + " "
        + price_features.clean(
            buyer_text[:1500]
            + " zzseller "
            + seller_text[:1000]
            + " zzend "
            + buyer_text[-700:]
        )
    )
    seller_amounts = [seller_amount for _, seller_amount in seller_prices]
    for message_index, span_start, span_end, span in positions:
        text = messages[message_index]["text"]
        left_text = text[:span_start]
        right_text = text[span_end:]
        amount = value(span)[0]
        previous_texts = " ".join(
            message["text"]
            for message in messages[max(0, message_index - 2) : message_index]
        )
        next_texts = " ".join(
            message["text"]
            for message in messages[message_index + 1 : message_index + 3]
        )
        previous_prices = [
            seller_amount
            for seller_message_index, seller_amount in seller_prices
            if seller_message_index < message_index
        ]
        next_prices = [
            seller_amount
            for seller_message_index, seller_amount in seller_prices
            if seller_message_index > message_index
        ]

        features = [
            len(seller_prices),
            len(buyer_text),
            len(seller_text),
            sum(seller_amount == amount for seller_amount in seller_amounts),
            sum(seller_amount > amount for seller_amount in seller_amounts),
            math.log1p(max(seller_amounts, default=0)),
            math.log1p(previous_prices[-1]) if previous_prices else 0,
            math.log1p(next_prices[0]) if next_prices else 0,
            int(span.lower() in seller_text.lower()),
            int(bool(re.search(r"\d\s*[-–—]\s*\d", span))),
            int(bool(re.search(r"\d\s*[-–—]\s*$", left_text))),
            int(bool(re.match(r"\s*[-–—]\s*\d", right_text))),
            int(bool(re.fullmatch(r"\d{9,}", span))),
            int(1900 <= amount <= 2030),
            sum(
                position[0] == message_index
                and position[1] <= span_start
                and position[2] >= span_end
                and position[2] - position[1] > span_end - span_start
                for position in positions
            ),
        ]
        for cue in CONTEXT_CUES:
            features.extend(
                int(bool(cue.search(context_text)))
                for context_text in [
                    left_text[-70:],
                    right_text[:70],
                    text,
                    previous_texts[-300:],
                    next_texts[:300],
                    buyer_text,
                    seller_text,
                ]
            )
        extra_features.append(features)
        candidate_contexts.append(
            row.vertical
            + " "
            + price_features.clean(left_text[-100:])
            + " zzprice "
            + re.sub(r"\d", "D", span.lower())
            + " zzend "
            + price_features.clean(right_text[:100])
            + " zzprev "
            + price_features.clean(previous_texts[-120:])
            + " zznext "
            + price_features.clean(next_texts[:120])
        )
    return dialog_text, extra_features, candidate_contexts


def build(dialogs):
    base_features = price_features.build(dialogs, span_fn=spans, value_fn=value)
    extra_features = []
    dialog_texts = []
    candidate_contexts = []
    for row in dialogs.itertuples(index=False):
        text, features, contexts = dialog_features(row)
        dialog_texts.append(text)
        extra_features.extend(features)
        candidate_contexts.extend(contexts)
    assert len(extra_features) == len(base_features.numeric_features)
    return ClassicFeatures(
        numeric_features=np.column_stack(
            (base_features.numeric_features, np.array(extra_features, dtype=np.float32))
        ),
        text_features=[
            (*features, text)
            for features, text in zip(base_features.text_features, candidate_contexts)
        ],
        labels=base_features.labels,
        candidates=base_features.candidates,
        dialog_texts=dialog_texts,
    )


def candidate_recall(dialogs, features):
    hit_dialogs = set(features.candidates.dialog_indices[features.labels == 1])
    return {
        vertical: sum(
            index in hit_dialogs
            for index in np.flatnonzero(
                (dialogs.vertical == vertical) & (dialogs.target != NONE)
            )
        )
        / max(1, sum((dialogs.vertical == vertical) & (dialogs.target != NONE)))
        for vertical in VERTICALS
    }


def augment(features, candidate_scores, dialog_scores):
    dialog_indices = features.candidates.dialog_indices
    max_scores = np.zeros(len(dialog_scores))
    sum_scores = np.zeros(len(dialog_scores))
    np.maximum.at(max_scores, dialog_indices, candidate_scores)
    np.add.at(sum_scores, dialog_indices, candidate_scores)
    return np.column_stack(
        (
            features.numeric_features,
            candidate_scores,
            max_scores[dialog_indices],
            candidate_scores / (max_scores[dialog_indices] + 1e-8),
            sum_scores[dialog_indices],
            candidate_scores / (sum_scores[dialog_indices] + 1e-8),
            dialog_scores[dialog_indices],
            candidate_scores * dialog_scores[dialog_indices],
        )
    )


def candidate_tfidf(text_features, fit_indices):
    matrices = []
    for field, analyzer, ngram_range, max_features in [
        (0, "char", (2, 4), 40000),
        (0, "word", (1, 2), 25000),
        (2, "char", (2, 4), 25000),
        (3, "word", (1, 2), 35000),
    ]:
        texts = [features[field] for features in text_features]
        vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            min_df=3,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        vectorizer.fit([texts[index] for index in fit_indices])
        matrices.append(vectorizer.transform(texts))
    return hstack(matrices, format="csr")


def cross_validated_scores(splits, features, start_time):
    train = splits[0]
    candidate_sizes = [len(batch.labels) for batch in features]
    candidate_edges = np.cumsum([0] + candidate_sizes)
    dialog_texts = [text for batch in features for text in batch.dialog_texts]
    text_features = [text for batch in features for text in batch.text_features]
    dialog_edges = np.cumsum([0] + [len(split) for split in splits])
    train_indices = features[0].candidates.dialog_indices
    train_labels = features[0].labels
    candidate_oof_scores = np.zeros(candidate_sizes[0])
    candidate_holdout_scores = [np.zeros(size) for size in candidate_sizes[1:]]
    dialog_oof_scores = np.zeros(len(train))
    dialog_holdout_scores = [np.zeros(len(split)) for split in splits[1:]]
    stratification = train.vertical + "_" + train.target.ne(NONE).astype(str)
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
        train, stratification, groups=train.chat_id
    )

    for fold, (fit_dialogs, heldout_dialogs) in enumerate(folds):
        fit_candidates = np.flatnonzero(np.isin(train_indices, fit_dialogs))
        heldout_candidates = np.flatnonzero(np.isin(train_indices, heldout_dialogs))
        matrix = candidate_tfidf(text_features, fit_candidates)
        classifier = LogisticRegression(C=5, solver="liblinear", random_state=42)
        classifier.fit(matrix[fit_candidates], train_labels[fit_candidates])
        candidate_oof_scores[heldout_candidates] = classifier.predict_proba(
            matrix[heldout_candidates]
        )[:, 1]
        for split_index in range(3):
            start, end = candidate_edges[split_index + 1 : split_index + 3]
            candidate_holdout_scores[split_index] += (
                classifier.predict_proba(matrix[start:end])[:, 1] / 3
            )
        del matrix

        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=3,
            max_features=35000,
            dtype=np.float32,
            sublinear_tf=True,
        )
        vectorizer.fit([dialog_texts[index] for index in fit_dialogs])
        dialog_matrix = vectorizer.transform(dialog_texts)
        classifier = LogisticRegression(C=3, solver="liblinear", random_state=42)
        classifier.fit(
            dialog_matrix[fit_dialogs], train.target.ne(NONE).to_numpy()[fit_dialogs]
        )
        dialog_oof_scores[heldout_dialogs] = classifier.predict_proba(
            dialog_matrix[heldout_dialogs]
        )[:, 1]
        for split_index in range(3):
            start, end = dialog_edges[split_index + 1 : split_index + 3]
            dialog_holdout_scores[split_index] += (
                classifier.predict_proba(dialog_matrix[start:end])[:, 1] / 3
            )
        print("fold", fold, "sec", round(time.time() - start_time), flush=True)

    return [candidate_oof_scores, *candidate_holdout_scores], [
        dialog_oof_scores,
        *dialog_holdout_scores,
    ]


def train_boosted_models(train_features, matrices):
    import lightgbm as lgb

    train_matrix, *holdout_matrices = matrices
    params = {
        "n_estimators": 500,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 2,
        "n_jobs": 4,
        "verbosity": -1,
        "random_state": 42,
    }
    classifier = lgb.LGBMClassifier(**params)
    classifier.fit(train_matrix, train_features.labels)
    boosted_scores = [
        classifier.predict_proba(matrix)[:, 1] for matrix in holdout_matrices
    ]

    ranker = lgb.LGBMRanker(
        **{**params, "n_estimators": 300, "objective": "lambdarank"}
    )
    ranker.fit(
        train_matrix,
        train_features.labels,
        group=np.unique(train_features.candidates.dialog_indices, return_counts=True)[
            1
        ],
    )

    rank_scores = [
        1 / (1 + np.exp(-np.clip(ranker.predict(matrix), -30, 30)))
        for matrix in holdout_matrices
    ]
    rank_blend = [
        0.8 * boosted + 0.2 * ranked
        for boosted, ranked in zip(boosted_scores, rank_scores)
    ]
    return boosted_scores, rank_blend


def evaluate_experiment(name, probabilities, splits, features, output_dir, start_time):
    calibration, validation, test = splits[1:]
    calibration_features, validation_features, test_features = features[1:]
    thresholds = tune_thresholds(
        calibration, calibration_features.candidates, probabilities[0]
    )
    validation_predictions, _ = select_predictions(
        validation, validation_features.candidates, probabilities[1], thresholds
    )
    test_predictions, _ = select_predictions(
        test, test_features.candidates, probabilities[2], thresholds
    )
    calibration_predictions, _ = select_predictions(
        calibration, calibration_features.candidates, probabilities[0], thresholds
    )
    report = {
        "experiment": name,
        **metric(validation, validation_predictions),
        "calibration_macro": metric(calibration, calibration_predictions)["macro"],
        "thresholds": json.dumps(thresholds),
        "seconds_total": round(time.time() - start_time),
    }
    print(report, flush=True)
    validation_frame = pd.DataFrame(
        {
            "chat_id": validation.chat_id,
            "vertical": validation.vertical,
            "target": validation.target,
            "prediction": validation_predictions,
        }
    )
    test_frame = pd.DataFrame(
        {"chat_id": test.chat_id, "target_price": test_predictions}
    )
    validation_frame.to_csv(output_dir / f"val_{name}.csv", index=False)
    test_frame.to_csv(output_dir / f"answer_{name}.csv", index=False)
    return report, validation_frame, test_frame


def save_final_scores(splits, features, probabilities, output_dir):
    for name, dialogs, batch, scores in zip(
        ("cal", "val", "test"), splits[1:], features[1:], probabilities
    ):
        rows = list(candidate_records(dialogs))
        assert len(rows) == len(scores)
        assert all(
            dialog_index == row_index and span == record["span"]
            for dialog_index, span, (row_index, record) in zip(
                batch.candidates.dialog_indices, batch.candidates.spans, rows
            )
        )
        np.savez_compressed(
            output_dir / f"classic_{name}.npz",
            scores=scores,
            fingerprint=fingerprint(dialogs, rows),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    splits = load_splits(args.data)
    features = [build(dialogs) for dialogs in splits]
    report = {
        name: candidate_recall(dialogs, batch)
        for name, dialogs, batch in zip(("train", "cal", "val"), splits, features)
    }
    print(
        "candidate counts",
        [len(batch.labels) for batch in features],
        "recall",
        report["val"],
        flush=True,
    )
    (args.out / "candidate_recall.json").write_text(json.dumps(report), encoding="utf8")

    candidate_scores, dialog_scores = cross_validated_scores(
        splits, features, start_time
    )
    matrices = [
        augment(batch, candidate, dialog)
        for batch, candidate, dialog in zip(features, candidate_scores, dialog_scores)
    ]
    boosted_scores, rank_scores = train_boosted_models(features[0], matrices)
    reports = []
    for name, probabilities in (
        ("logistic", candidate_scores[1:]),
        ("boosted", boosted_scores),
        ("rank_blend", rank_scores),
    ):
        report, validation_frame, test_frame = evaluate_experiment(
            name, probabilities, splits, features, args.out, start_time
        )
        reports.append(report)
        pd.DataFrame(reports).to_csv(args.out / "experiments.csv", index=False)
    save_final_scores(splits, features, rank_scores, args.out)
    test_frame.to_csv(args.out / "answer.csv", index=False)
    validation_frame.to_csv(args.out / "validation_predictions.csv", index=False)


if __name__ == "__main__":
    main()
