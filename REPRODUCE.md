# Воспроизведение

Для полного запуска нужны CSV задания в `data/`, Python 3.12.3, CUDA PyTorch с BF16 и зависимости из `requirements.txt`. Базовые модели скачиваются с Hugging Face. Исходные данные и веса не включены в репозиторий.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
bash run.sh
```

Ответ: `output/final/answer.csv`. Метрики, веса моделей и пороги финального эксперимента сохранены в `configs/ensemble_config.json`. Это отчёт о запуске, а не входной конфиг: `blend.py` заново подбирает параметры на calibration. Ревизии исходных моделей не зафиксированы; версия CUDA PyTorch в используемом окружении — 2.8.0+cu129.

## Готовые оценки кандидатов

```bash
python -m pip install -r requirements-cpu.txt
DATA_DIR=data OUT_DIR=/path/to/scores FINAL_DIR=output/final bash run.sh --reuse-scores
```

Нужны оценки для cal, val и test в директориях classic, listwise, qa, qwen_full_scores, qwen_short_scores. Старые имена файлов `rubert_*.npz` также поддерживаются.

## Проверки

```bash
python src/audit_splits.py --data data
python src/audit.py --data data --pred output/final/validation_predictions.csv
python src/check_submission.py data/test.csv output/final/answer.csv
ruff check src tests scripts
ruff format --check src tests scripts
```

Без PyTorch тесты нейронной модели автоматически пропускаются. Остальные доступны через `PYTHONPATH=src python -m unittest discover -s tests -v`.

Точных пересечений по chat_id и payload не было. После нормализации регистра и пробелов обнаружились совпадения коротких диалогов, в том числе два между fit и test (в fit они размечены как NONE). Семантические дубликаты отдельно не проверялись.

## Smoke-test на GPU

Для проверки работоспособности пайплайна на сокращённой выборке:

```bash
python scripts/make_smoke_data.py --data data --out data_smoke
python src/qwen.py train --data data_smoke --adapter output_smoke/check_adapter --smoke
DATA_DIR=data_smoke OUT_DIR=output_smoke bash run.sh
```
