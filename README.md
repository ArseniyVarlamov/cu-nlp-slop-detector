# Детектор сгенерированного текста в вебе

Решение и код исследования по определению LLM-текстов на веб-страницах (английский, русский и другие языки) и оценке доли LLM в Common Crawl за 2018-2026 годы.

Внутри ансамбль из трёх разных веток: дообученный энкодер BAAI/bge-m3 (2 фолда), двухмодельные статистики перплексии Qwen3-1.7B и таблично-лексический блок (TF-IDF, LinearSVC без Markdown-разметки, 55 признаков стилометрии и GBDT). На public.parquet через starter/evaluate.py это даёт PR-AUC 0.9428, ROC-AUC 0.9785, TPR@FPR=1% 0.6949 и F1 0.8586. На строгом Leave-One-Family-Out (4 полностью скрытых семейства) средний TPR@1% составляет 0.6774.

Полный разбор экспериментов и графики лежат в REPORT.pdf (исходник REPORT.md), описание собранного корпуса в DATA_CARD.md, а оценки по Common Crawl в cc_share.csv.

## Как получить предсказания

Требования к окружению: Python 3.10+, CUDA (рекомендуется одна GPU от 16 ГБ VRAM, проверено на T4 15 ГБ, рассчитано на A100/H100 80 ГБ) или CPU до 64 ГБ RAM. Внешние API во время инференса не вызываются, повторный запуск детерминирован.

### 1. Установить зависимости

```bash
pip install -r requirements.txt
```

### 2. Скачать обученные веса

```bash
python download_weights.py --weights-dir weights
```

Скрипт скачивает и распаковывает в папку weights три архива по прямым публичным ссылкам из weights_manifest.json без авторизации (всего 2.26 ГБ). Те же архивы доступны вручную на странице релиза https://github.com/ArseniyVarlamov/cu-nlp-slop-detector/releases/tag/v1.0-weights (tabular_meta_weights.tar.gz, bge_m3_fold0.tar, bge_m3_fold2.tar). Базовые модели Qwen/Qwen3-1.7B-Base и Qwen/Qwen3-1.7B подтягиваются автоматически с Hugging Face при первом запуске.

### 3. Запустить детектор

```bash
python predict.py --input input.jsonl --output predictions.csv --weights-dir weights
```

На вход подаётся UTF-8 JSONL со столбцами id и text. На выходе получается CSV со столбцами id,score,pred (непрерывный логит без NaN/inf и бинарная метка 0/1 по подобранному порогу).

### 4. Проверка на стартовом примере

```bash
python predict.py --input starter/sample_input.jsonl --output sample_pred.csv --weights-dir weights
python starter/evaluate.py --labels starter/public.parquet --predictions sample_pred.csv
```

Файл public.parquet берётся из стартового комплекта задания и кладётся в папку starter/.

## Скорость и воспроизводимость

На 3 000 документов инференс занимает около 4 минут на GPU A100 80 ГБ и около 12-13 минут на T4 15 ГБ (при лимите 30 минут). Работа на CPU тоже проверена.

В коде зафиксирован seed=42, отключён TF32 и включён детерминированный режим cuDNN. При повторном запуске на sample_input.jsonl бинарные метки pred совпали на 100% (20 из 20), а максимальная разница в score составила 0.000000.

## Что лежит в репозитории

- predict.py - запуск инференса и получение CSV с предсказаниями
- download_weights.py и weights_manifest.json - автоматическая загрузка весов в weights/
- requirements.txt - зависимости Python
- REPORT.pdf и REPORT.md - итоговый отчёт
- DATA_CARD.md - карточка синтетического корпуса
- cc_share.csv - доля LLM в Common Crawl (2018-2026) по годам, языкам и категориям
- data/synthetic_corpus.parquet - собранный двуязычный корпус (2 375 документов)
- src/ - скрипты сбора данных, извлечения признаков, обучения ансамбля, оценки устойчивости и расчёта Common Crawl
- kaggle_jobs/ - скрипты GPU-расчётов, которые запускались на Kaggle 2xT4

## Как воспроизвести исследование

```bash
# Сбор pre-2022 веб-текстов, не-веб доменов и выборки Common Crawl 2018-2026
python src/collect_human_corpus.py
python src/collect_common_crawl.py

# Аудит конфаундеров и генерация карточки корпуса
python src/audit_confounders.py
python src/data_card.py

# GPU-расчёты (скрипты в kaggle_jobs/):
# job1: log-prob признаки на public.parquet
# job2: генерация синтетики открытыми моделями (Llama-3.2, Gemma-2, Qwen2.5)
# job3: корпус перефразирования, не-веб домены и zero-shot LLM-судья
# job4: обучение BAAI/bge-m3 (синтетика, LOFO, CV-фолды и скоринг Common Crawl)

# Обучение мета-ансамбля, расчёт cc_share.csv, разбор ошибок и устойчивости
python src/train_ensemble.py
python src/compute_cc_share.py --cc-scored artifacts/cc_scored.parquet --cal-oof artifacts/public_cc_cal_oof.parquet --out-csv cc_share.csv --threshold -0.5
python src/error_analysis.py --labels starter/public.parquet --preds artifacts/public_final_oof.parquet --out-dir artifacts
python src/eval_robustness.py --rob-final-preds artifacts/job6_out/rob_final_preds.csv
```
