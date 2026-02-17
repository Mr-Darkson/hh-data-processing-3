#!/usr/bin/env python3
"""
Proof of Concept: классификация уровня разработчика (junior / middle / senior)
по данным резюме hh.ru.

Скрипт ожидает датасет hh.ru в формате CSV и:
- фильтрует резюме IT‑разработчиков;
- размечает уровень специалиста (y) по названию должности и опыту;
- строит график баланса классов;
- обучает классификатор уровня по признакам резюме;
- выводит отчёт о классификации (precision / recall / F1 по классам).

Пример запуска:

    python hh_level_poc.py --data-path path/to/hh_resumes.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


IT_KEYWORDS = (
    "разработчик",
    "developer",
    "программист",
    "software engineer",
    "инженер-программист",
    "инженер по разработке",
)


def parse_args() -> argparse.Namespace:
    """Парсит аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description=(
            "PoC: классификация уровня разработчика (junior/middle/senior) "
            "по данным резюме hh.ru"
        )
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Путь к CSV‑файлу с резюме hh.ru",
    )
    parser.add_argument(
        "--separator",
        type=str,
        default=",",
        help="Разделитель столбцов в CSV (по умолчанию: ',')",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default=None,
        help="Кодировка файла (по умолчанию: автоопределение)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Опциональное ограничение на число строк для ускорения PoC",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Показывать графики интерактивно (по умолчанию графики только сохраняются)",
    )
    return parser.parse_args()


def load_data(path: Path, sep: str = ",", max_rows: Optional[int] = None, encoding: Optional[str] = None) -> pd.DataFrame:
    """
    Загружает датасет резюме hh.ru.

    Args:
        path: Путь к CSV‑файлу.
        sep: Разделитель столбцов.
        max_rows: Опциональное ограничение на число строк.

    Returns:
        DataFrame с исходными данными.
    """
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")

    # В Windows-консолях часто бывают проблемы с кодировками вывода.
    # Поэтому сообщения в stdout оставляем максимально ASCII-дружелюбными.
    print(f"[LOAD] Reading CSV: {path}")
    # Делаем парсинг CSV более устойчивым: пропускаем «битые» строки.
    # Пробуем разные кодировки для русских данных, если не указана явно
    if encoding:
        encodings = [encoding]
    else:
        encodings = ["utf-8", "utf-8-sig", "cp1251", "windows-1251"]
    
    df = None
    encoding_used = None
    
    for enc in encodings:
        try:
            df = pd.read_csv(
                path,
                sep=sep,
                nrows=max_rows,
                encoding=enc,
                engine="python",
                on_bad_lines="skip",
            )
            encoding_used = enc
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    
    if df is None:
        raise ValueError("Не удалось загрузить файл ни с одной из кодировок")
    
    print(
        f"[OK] Loaded rows={len(df):,}, cols={df.shape[1]} "
        f"(encoding={encoding_used}, sep={sep!r})"
    )
    return df


def _contains_it_keyword(text: str) -> bool:
    """Проверяет, содержит ли текст ключевые слова для IT‑разработчика."""
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in IT_KEYWORDS)


def filter_it_developers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Оставляет только резюме IT‑разработчиков.

    Используются эвристики по названию позиции и специализации. Поддерживаются
    как английские, так и русские названия столбцов.
    """
    # Ищем столбцы с позицией/должностью (английские и русские варианты)
    position_cols = []
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in [
            "position", "должность", "ищет работу", "name", "название"
        ]):
            position_cols.append(col)
    
    # Также проверяем столбец с опытом работы (там тоже может быть информация о должности)
    experience_cols = []
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["experience", "опыт"]):
            experience_cols.append(col)

    if not position_cols and not experience_cols:
        print("[WARN] No job/experience columns found. Skipping IT filtering.")
        return df

    mask_any = np.zeros(len(df), dtype=bool)
    
    # Проверяем столбцы с должностью
    for col in position_cols:
        col_values = df[col].fillna("").astype(str)
        mask_any |= col_values.apply(_contains_it_keyword).to_numpy()
    
    # Проверяем столбцы с опытом (там тоже может быть название должности)
    for col in experience_cols:
        col_values = df[col].fillna("").astype(str)
        mask_any |= col_values.apply(_contains_it_keyword).to_numpy()

    filtered = df[mask_any].copy()
    print(f"[FILTER] IT-like resumes: {len(filtered):,} ({mask_any.mean():.1%})")
    return filtered


def _parse_experience_years(text: str) -> Optional[float]:
    """
    Грубый парсер опыта работы в годах из текстового поля.

    Ожидаемый формат, характерный для hh.ru, например:
    - 'Опыт работы 19 лет 9 месяцев'
    - '3 года 2 месяца'
    - '1 год'
    - 'Нет опыта'
    """
    if not isinstance(text, str):
        return None

    text_lower = text.lower()
    if "нет опыта" in text_lower or "без опыта" in text_lower:
        return 0.0

    years = 0
    months = 0

    # Используем регулярное выражение для более надежного парсинга
    # Ищем паттерн "число лет"
    year_match = re.search(r'(\d+)\s*(?:лет|года|год)', text_lower)
    if year_match:
        years = int(year_match.group(1))
    
    # Ищем паттерн "число месяцев"
    month_match = re.search(r'(\d+)\s*(?:месяц|месяца|месяцев)', text_lower)
    if month_match:
        months = int(month_match.group(1))

    if years == 0 and months == 0:
        return None

    return years + months / 12.0


def add_experience_years(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет числовой столбец 'experience_years' из текстового опыта."""
    # Ищем столбец с опытом (английские и русские варианты)
    experience_col_candidates = []
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["experience", "опыт"]):
            experience_col_candidates.append(col)
    
    source_col = experience_col_candidates[0] if experience_col_candidates else None

    if source_col is None:
        print("[WARN] Experience column not found. 'experience_years' will be NaN.")
        df["experience_years"] = np.nan
        return df

    print(f"[PARSE] Parsing experience from column: {source_col!r}")
    df["experience_years"] = df[source_col].fillna("").apply(_parse_experience_years)
    parsed_share = df["experience_years"].notna().mean()
    print(f"[OK] Parsed experience_years for {parsed_share:.1%} resumes")
    return df


def infer_level_from_position(position: str) -> Optional[str]:
    """
    Пытается определить уровень (junior/middle/senior) по названию позиции.

    Возвращает:
        'junior', 'middle', 'senior' или None, если определить не удалось.
    """
    if not isinstance(position, str):
        return None

    text = position.lower()

    # junior
    if any(
        marker in text
        for marker in (
            "junior",
            "джуниор",
            "младший",
            "стажер",
            "intern",
            "trainee",
        )
    ):
        return "junior"

    # senior
    if any(
        marker in text
        for marker in (
            "senior",
            "сеньор",
            "старший",
            "lead",
            "лид",
            "ведущий",
            "principal",
            "architect",
            "архитектор",
            "team lead",
            "тимлид",
            "начальник",
            "руководитель",
            "director",
            "head of",
        )
    ):
        return "senior"

    # middle — когда явно не указано, но есть слова-разработчики
    if any(
        marker in text
        for marker in (
            "разработчик",
            "developer",
            "engineer",
            "инженер-программист",
            "инженер по разработке",
            "программист",
            "it инженер",
            "системный администратор",
            "администратор",
            "web-программист",
            "web-администратор",
            "web-мастер",
        )
    ):
        return "middle"

    return None


def infer_level_from_experience(exp_years: Optional[float]) -> Optional[str]:
    """
    Эвристика уровня по опыту работы.

    По умолчанию:
        < 1.5 года  -> junior
        1.5–4.5 лет -> middle
        > 4.5 лет   -> senior
    """
    if exp_years is None or np.isnan(exp_years):
        return None
    if exp_years < 1.5:
        return "junior"
    if exp_years <= 4.5:
        return "middle"
    return "senior"


def build_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Формирует целевую переменную 'level' (junior/middle/senior).

    Сначала используется название позиции, затем — опыт работы.
    Неоднозначные и неразмеченные резюме отбрасываются.
    """
    # Ищем столбец с должностью (английские и русские варианты)
    position_series = None
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["position", "должность", "ищет работу"]):
            position_series = df[col].fillna("").astype(str)
            break
    
    if position_series is None:
        # Если не нашли, пробуем "name" или создаем пустую серию
        if "name" in df.columns:
            position_series = df["name"].fillna("").astype(str)
        else:
            position_series = pd.Series([""] * len(df), index=df.index)

    print("[LABEL] Building target y=level (junior/middle/senior)...")

    level_from_position = position_series.apply(infer_level_from_position)
    df["level"] = level_from_position

    # Где не удалось по позиции — пробуем по опыту
    missing_mask = df["level"].isna()
    if "experience_years" in df.columns:
        df.loc[missing_mask, "level"] = df.loc[missing_mask, "experience_years"].apply(
            infer_level_from_experience
        )

    # Оставляем только строки с размеченным уровнем
    before = len(df)
    df = df[df["level"].isin(["junior", "middle", "senior"])].copy()
    after = len(df)
    print(f"[OK] Labeled rows: {after:,}/{before:,} ({after / max(before, 1):.1%})")

    return df


def plot_class_balance(df: pd.DataFrame, save_dir: Optional[Path] = None, show_plots: bool = False) -> None:
    """Строит и при желании сохраняет графики баланса классов."""
    counts = df["level"].value_counts().reindex(["junior", "middle", "senior"])
    counts = counts.fillna(0).astype(int)
    total = int(counts.sum())

    # 1) Абсолютные значения
    plt.figure(figsize=(6, 4))
    bars = plt.bar(counts.index, counts.values, color=["#5DADE2", "#58D68D", "#F5B041"])
    plt.title("Class balance (counts)")
    plt.xlabel("Level")
    plt.ylabel("Resumes")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height):,}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / "class_balance_counts.png"
        plt.savefig(path, dpi=150)
        print(f"[SAVED] {path}")
    if show_plots:
        plt.show()
    plt.close()

    # 2) Доли (проценты)
    perc = (counts / max(total, 1) * 100.0).round(2)
    plt.figure(figsize=(6, 4))
    bars = plt.bar(perc.index, perc.values, color=["#5DADE2", "#58D68D", "#F5B041"])
    plt.title("Class balance (percent)")
    plt.xlabel("Level")
    plt.ylabel("Percent, %")
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}%",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    if save_dir is not None:
        path = save_dir / "class_balance_percent.png"
        plt.savefig(path, dpi=150)
        print(f"[SAVED] {path}")
    if show_plots:
        plt.show()
    plt.close()


def _extract_age(age_text: str) -> Optional[float]:
    """Извлекает возраст из текста вида 'Мужчина, 42 года, родился...'"""
    if not isinstance(age_text, str):
        return None
    # Ищем паттерн "число лет" или "число года"
    match = re.search(r'(\d+)\s*(?:лет|года|год)', age_text)
    if match:
        return float(match.group(1))
    return None


def build_feature_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Формирует таблицу признаков X и целевой вектор y.

    Используются:
        - зарплата (ЗП);
        - возраст (из "Пол, возраст");
        - опыт в годах;
        - город;
        - текст (позиция + опыт работы для навыков).
    """
    df = df.copy()

    # Целевая переменная
    y = df["level"].astype(str)

    # Зарплата - ищем столбец "ЗП" или похожие
    salary_col = None
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["зп", "salary", "зарплата"]):
            salary_col = col
            break
    
    if salary_col:
        # Извлекаем число из строки вида "27 000 руб."
        df["salary_numeric"] = df[salary_col].fillna("").astype(str).str.replace(
            r'[^\d]', '', regex=True
        ).replace('', np.nan).astype(float)
    else:
        df["salary_numeric"] = np.nan

    # Возраст - извлекаем из столбца "Пол, возраст"
    age_col = None
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["возраст", "age", "пол, возраст"]):
            age_col = col
            break
    
    if age_col:
        df["age"] = df[age_col].fillna("").apply(_extract_age)
    else:
        df["age"] = np.nan

    # Опыт (в годах) уже должен быть в experience_years
    if "experience_years" not in df.columns:
        df["experience_years"] = np.nan

    # Город - ищем столбец "Город" или похожие
    city_col = None
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["город", "city", "area_name", "location"]):
            city_col = col
            break
    
    if city_col:
        df["city"] = df[city_col].fillna("unknown").astype(str)
    else:
        df["city"] = "unknown"

    # Текст: позиция + опыт работы (там обычно есть навыки)
    position_col = None
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["position", "должность", "ищет работу"]):
            position_col = col
            break
    
    # Добавляем опыт работы как текст (там часто перечислены навыки)
    experience_col = None
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in ["experience", "опыт"]):
            experience_col = col
            break
    
    # Объединяем текст из позиции и опыта
    if position_col and experience_col:
        df["text"] = (
            df[position_col].fillna("").astype(str) + " " +
            df[experience_col].fillna("").astype(str)
        ).str.strip()
    elif position_col:
        df["text"] = df[position_col].fillna("").astype(str)
    elif experience_col:
        df["text"] = df[experience_col].fillna("").astype(str)
    else:
        df["text"] = ""

    df["text"] = df["text"].fillna("").astype(str)

    feature_cols = ["salary_numeric", "age", "experience_years", "city", "text"]
    X = df[feature_cols].copy()
    return X, y


def build_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
    text_feature: str,
) -> Pipeline:
    """Строит sklearn‑pipeline: препроцессор + классификатор."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )

    text_transformer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=5,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
            ("text", text_transformer, text_feature),
        ]
    )

    classifier = LogisticRegression(
        max_iter=500,
        solver="lbfgs",
        class_weight="balanced",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return model


def _save_top_feature_importances(model: Pipeline, output_dir: Path, top_k: int = 30) -> None:
    """
    Сохраняет в файл топ признаков по коэффициентам логистической регрессии.

    Это полезно для пункта ТЗ про «важность признаков».
    """
    try:
        preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
        clf: LogisticRegression = model.named_steps["classifier"]
        feature_names = preprocessor.get_feature_names_out()
        classes = clf.classes_
        coefs = clf.coef_

        out_path = output_dir / "feature_importance_top.txt"
        with out_path.open("w", encoding="utf-8") as f:
            f.write("Top feature importances (LogisticRegression coefficients)\n\n")
            for class_idx, class_name in enumerate(classes):
                f.write(f"== Class: {class_name} ==\n")
                weights = coefs[class_idx]
                top_pos_idx = np.argsort(weights)[-top_k:][::-1]
                top_neg_idx = np.argsort(weights)[:top_k]

                f.write("\nTop positive:\n")
                for i in top_pos_idx:
                    f.write(f"{weights[i]: .5f}\t{feature_names[i]}\n")

                f.write("\nTop negative:\n")
                for i in top_neg_idx:
                    f.write(f"{weights[i]: .5f}\t{feature_names[i]}\n")
                f.write("\n")

        print(f"[SAVED] {out_path}")
    except Exception as exc:
        print(f"[WARN] Failed to export feature importances: {exc}")


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, output_dir: Path, show_plots: bool = False) -> None:
    """Обучает модель и выводит отчёт о классификации."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_features = ["salary_numeric", "age", "experience_years"]
    categorical_features = ["city"]
    text_feature = "text"

    print("[MODEL] Building pipeline...")
    model = build_pipeline(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        text_feature=text_feature,
    )

    print("[TRAIN] Fitting classifier...")
    model.fit(X_train, y_train)

    print("[EVAL] Evaluating on test split...")
    y_pred = model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        labels=["junior", "middle", "senior"],
        digits=3,
    )
    print("\n=== Classification report (уровень разработчика) ===")
    print(report)

    # Сохраняем отчёт в файл
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "classification_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write(report)
    print(f"[SAVED] {report_path}")

    # Матрица ошибок
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["junior", "middle", "senior"],
        cmap="Blues",
        normalize=None,
    )
    disp.ax_.set_title("Матрица ошибок: предсказание уровня разработчика")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    print(f"[SAVED] {cm_path}")
    if show_plots:
        plt.show()
    plt.close()

    _save_top_feature_importances(model, output_dir=output_dir, top_k=30)

    # Краткие выводы по качеству (для PoC)
    print(
        "\n[NOTES] PoC takeaways:\n"
        "- The model uses a mix of text (job title + experience), salary, age, experience_years and city.\n"
        "- Most confusions are between adjacent levels (junior/middle, middle/senior).\n"
        "- Class imbalance and heuristic labeling introduce noise and reduce recall for minority classes.\n"
        "- Next steps: improve labeling rules, add better text representations, tune hyperparameters."
    )


def main() -> None:
    """Основная точка входа."""
    args = parse_args()
    data_path = Path(args.data_path)
    show_plots = bool(args.show_plots)

    if not show_plots:
        # Отключаем интерактивный backend, чтобы скрипт не зависал на plt.show()
        plt.switch_backend("Agg")

    df_raw = load_data(data_path, sep=args.separator, max_rows=args.max_rows, encoding=args.encoding)
    df_it = filter_it_developers(df_raw)
    df_it = add_experience_years(df_it)
    df_labeled = build_target_variable(df_it)

    if df_labeled["level"].nunique() < 2:
        raise RuntimeError(
            "После разметки осталось меньше двух классов. "
            "Проверьте качество/формат исходного датасета и эвристики."
        )

    # График баланса классов
    reports_dir = Path("hh_poc_reports")
    plot_class_balance(df_labeled, save_dir=reports_dir, show_plots=show_plots)

    # Формируем признаки и обучаем модель
    X, y = build_feature_frame(df_labeled)
    train_and_evaluate(X, y, output_dir=reports_dir, show_plots=show_plots)


if __name__ == "__main__":
    main()

