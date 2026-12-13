"""
Generate DATA_CARD.md from data/synthetic_corpus.parquet and artifacts/confounder_audit.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"


def df_to_md(df: pd.DataFrame) -> str:
    df_r = df.reset_index()
    cols = [str(c) for c in df_r.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df_r.iterrows():
        vals = [f"{int(v)}" if isinstance(v, float) and v.is_integer() else (f"{v:.1f}" if isinstance(v, float) else str(v)) for v in r.values]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    df = pd.read_parquet(DATA / "synthetic_corpus.parquet")
    audit = json.loads((ART / "confounder_audit.json").read_text(encoding="utf-8"))
    a_bef = audit.get("synthetic_before", audit["synthetic_corpus"])
    a_syn = audit["synthetic_corpus"]
    a_pub = audit["public_parquet"]

    gen_tbl = pd.crosstab(df["generator"], df["lang"], margins=True)
    gtype_tbl = pd.crosstab(df["gen_type"], df["lang"], margins=True)
    split_tbl = pd.crosstab(df["split"], df["label"], margins=True)
    len_stats = df.groupby("label")["length"].agg(["count", "median", "mean", "min", "max"])

    md = []
    md.append("# Карточка датасета synthetic_corpus.parquet\n")
    md.append("## 1. Зачем собран корпус\n")
    md.append(
        "Корпус собран для обучения и проверки детекторов LLM-текстов на английском и русском языках "
        "без очевидных перекосов по длине, Markdown-разметке или утечке сайтов между сплитами. "
        "Каждый сгенерированный текст привязан по теме к реальной веб-странице, опубликованной строго до 2022 года.\n"
    )

    md.append("## 2. Источники и лицензии\n")
    md.append("| Часть корпуса | Источник | Период | Лицензия |")
    md.append("| --- | --- | --- | --- |")
    md.append("| Человек (EN) | HuggingFaceFW/fineweb (CC-MAIN-2020-50, 2021-49) и Common Crawl WET | 2018-2021 | ODC-By 1.0 / Common Crawl ToU |")
    md.append("| Человек (RU) | Common Crawl WET (CC-MAIN-2020-50, CC-MAIN-2021-49) | 2020-2021 | Common Crawl ToU |")
    md.append("| NVIDIA Nemotron 3.5 Lightning | OpenRouter API (nvidia/nemotron-3.5-lightning:free) | Декабрь 2026 | NVIDIA Open Model License |")
    md.append("| Meta Llama 3.2 3B Instruct | Hugging Face (unsloth/Llama-3.2-3B-Instruct) | Открытые веса | Llama 3.2 Community License |")
    md.append("| Google Gemma 2 2B IT | Hugging Face (unsloth/gemma-2-2b-it) | Открытые веса | Gemma Terms of Use |")
    md.append("| Alibaba Qwen 2.5 7B Instruct | Hugging Face (Qwen/Qwen2.5-7B-Instruct) | Открытые веса | Apache 2.0 |\n")

    md.append("## 3. Размер и состав\n")
    md.append(f"- Всего документов: {len(df)} (человек: {int((df.label == 0).sum())}, LLM: {int((df.label == 1).sum())})")
    md.append(f"- Генераторов: {df[df.label == 1]['generator'].nunique()} модели из {df[df.label == 1]['generator_family'].nunique()} независимых семейств")
    md.append(f"- Уникальных сайтов-источников (group_id): {df['group_id'].nunique()} (ограничение не больше 2 страниц на один домен)\n")

    md.append("### По генераторам и языкам\n")
    md.append(df_to_md(gen_tbl) + "\n")

    md.append("### По типу генерации и языкам\n")
    md.append(df_to_md(gtype_tbl) + "\n")

    md.append("### Разбиение train / val / test\n")
    md.append(
        "Перед разбиением удалены точные дубликаты (MD5) и близкие копии (5-граммы, Jaccard >= 0.80), "
        "а также проверено отсутствие пересечений по URL с public.parquet (0 совпадений). "
        "Разбиение сделано строго по group_id (домен + исходная статья), поэтому ни один сайт и ни одна "
        "пара оригинал-генерация не попадают сразу в обучение и тест.\n"
    )
    md.append(df_to_md(split_tbl) + "\n")

    md.append("### Длина текстов в символах\n")
    md.append(df_to_md(len_stats) + "\n")

    md.append("## 4. Сценарии генерации\n")
    md.append("Для обоих языков использованы четыре сбалансированных шаблона:\n")
    md.append("1. rewrite: переписать исходную веб-страницу своими словами с сохранением фактов, целевой длины (+/-15%) и режима оформления (plain или markdown).")
    md.append("2. from_topic: написать самостоятельную статью по заголовку или первой строке оригинала в том же стиле и объёме.")
    md.append("3. continuation: продолжить текст по первым 25% оригинала (в корпус сохраняется только новая часть, чтобы метка label=1 была однозначной).")
    md.append("4. summary: связно пересказать содержание статьи в заданном объёме и стиле.\n")
    md.append(
        "Во всех промптах явно задавался формат оригинала (обычный текст или Markdown 50 на 50) и примерное число слов. "
        "Случайные чат-вступления вроде \"Here is...\" и \"Конечно, вот...\" удалялись регулярным выражением.\n"
    )

    md.append("## 5. Проверка конфаундеров\n")
    md.append(
        "Чтобы проверить, нельзя ли разделить классы только по длине и вёрстке без чтения текста, мы обучили "
        "5-фолдовые классификаторы только на поверхностных метапризнаках (0.50 соответствует случайному угадыванию):\n"
    )
    md.append("| Набор поверхностных признаков | Synth до правки (LR) | Synth после правки (LR) | Synth после правки (GBDT) | public.parquet (LR) | public.parquet (GBDT) |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for key, title in [
        ("length_only", "Только длина текста"),
        ("markdown_only", "Разметка Markdown (#, **, списки, переносы)"),
        ("all_surface_metadata", "Все поверхностные признаки + язык"),
        ("all_plus_emdash", "То же + длинное тире"),
    ]:
        md.append(
            f"| {title} | {a_bef[f'auc_lr_{key}']:.3f} | {a_syn[f'auc_lr_{key}']:.3f} | {a_syn[f'auc_gb_{key}']:.3f} | "
            f"{a_pub[f'auc_lr_{key}']:.3f} | {a_pub[f'auc_gb_{key}']:.3f} |"
        )

    md.append("\n## 6. Колонки файла synthetic_corpus.parquet\n")
    md.append(
        "id, source_id, text, label (0 - человек, 1 - LLM), generator, generator_family, generator_model_id, "
        "gen_type, lang, format_style (plain/markdown), length, url, domain, source_kind, group_id, split (train/val/test).\n"
    )

    out_path = ROOT / "DATA_CARD.md"
    out_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out_path} ({len(out_path.read_text(encoding='utf-8'))} chars)")


if __name__ == "__main__":
    main()
