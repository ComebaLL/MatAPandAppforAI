"""Gradio-интерфейс: нечёткая кластеризация пациентов (тревога и депрессия).

Запуск:  python app.py
Данные:  пользователь может загрузить свой CSV прямо в интерфейсе; предобработка выполняется автоматически.
         Без загрузки используется датасет с Kaggle (ak0212/anxiety-and-depression-mental-health-factors);
         вместо Kaggle можно задать локальный файл переменной окружения DATA_CSV=путь_к_csv.
"""
import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from fcm import FuzzyCMeans

# Параметры запуска, которые не вынесены в интерфейс
N_INIT = 10     # число случайных стартов; берётся запуск с минимальным J
SEED = 0        # зерно первого запуска (следующие: SEED+1, SEED+2, ...)
BORDER = 0.6    # порог пограничности: пациент пограничный, если max μ < BORDER
KAGGLE_ID = "ak0212/anxiety-and-depression-mental-health-factors"
COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
]  # палитра tab10 без серого: серый плохо читается на фоне


def load_dataframe() -> pd.DataFrame:
    """Загрузить датасет.

    Возвращает
    ----------
    df : pd.DataFrame
        Таблица из CSV: локального (переменная DATA_CSV) или скачанного с Kaggle.
    """
    local = os.environ.get("DATA_CSV")
    if local:
        return pd.read_csv(local)
    import kagglehub

    folder = kagglehub.dataset_download(KAGGLE_ID)
    files = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"в {folder} нет CSV-файлов")
    return pd.read_csv(files[0])


def read_csv_any(path: str) -> pd.DataFrame:
    """Прочитать CSV с автоопределением разделителя и кодировки.

    Параметры
    ---------
    path : str
        Путь к файлу.

    Возвращает
    ----------
    df : pd.DataFrame
        Таблица. Разделитель (запятая, точка с запятой, табуляция) определяется
        автоматически; кодировки пробуются по очереди: utf-8-sig, cp1251, latin-1.
    """
    for enc in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("не удалось определить кодировку файла")


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """Автоматическая предобработка таблицы.

    Шаги: очистка названий столбцов; удаление служебных столбцов (Unnamed, id, index),
    полностью пустых строк и столбцов; перевод текстовых столбцов в числа, если не менее
    90% их значений читаются как числа (запятая как десятичный разделитель допускается);
    удаление константных числовых столбцов. Пропуски и выбросы не трогаются: пациенты
    с пропуском в выбранном признаке исключаются при кластеризации, выбросы остаются,
    потому что их влияние на нечёткие k-средние нужно видеть, а не прятать.
    Дубликаты строк не удаляются: при малом числе дискретных признаков одинаковые
    строки - это разные пациенты с одинаковыми оценками.

    Параметры
    ---------
    df : pd.DataFrame
        Исходная таблица.

    Возвращает
    ----------
    clean : pd.DataFrame
        Очищенная таблица.
    report : str
        Что было сделано, в формате Markdown.

    Исключения
    ----------
    ValueError
        Если после очистки в таблице меньше двух числовых признаков.
    """
    rows0, cols0 = df.shape
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    service = [c for c in df.columns if c.lower().startswith("unnamed") or c.lower() in {"id", "index", "№"}]
    df = df.drop(columns=service)
    df = df.dropna(how="all").dropna(axis=1, how="all")

    converted: List[str] = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        txt = s.astype("string").str.strip().str.replace(",", ".", regex=False)
        num = pd.to_numeric(txt, errors="coerce")
        filled = int(s.notna().sum())
        if filled > 0 and int(num.notna().sum()) >= 0.9 * filled:
            df[col] = num.astype(float)
            converted.append(col)

    numeric = df.select_dtypes("number").columns
    constant = [c for c in numeric if df[c].nunique(dropna=True) <= 1]
    df = df.drop(columns=constant)

    numeric = list(df.select_dtypes("number").columns)
    if len(numeric) < 2:
        raise ValueError("в файле меньше двух числовых признаков, кластеризовать нечего")

    missing = {c: int(df[c].isna().sum()) for c in numeric if df[c].isna().any()}
    parts = [f"**Предобработка.** Было {rows0} строк и {cols0} столбцов, стало {len(df)} и {df.shape[1]}."]
    if service:
        parts.append(f"Удалены служебные столбцы: {', '.join(service)}.")
    if converted:
        parts.append(f"Переведены в числа: {', '.join(converted)}.")
    if constant:
        parts.append(f"Удалены константные столбцы: {', '.join(constant)}.")
    parts.append(f"Числовых признаков: {len(numeric)}.")
    if missing:
        shown = ", ".join(f"{k} ({v})" for k, v in list(missing.items())[:6])
        parts.append(f"Пропуски: {shown}.")
    else:
        parts.append("Пропусков в числовых признаках нет.")
    return df, " ".join(parts)


def default_features(df: pd.DataFrame) -> Tuple[str, str]:
    """Признаки по умолчанию для осей.

    Параметры
    ---------
    df : pd.DataFrame
        Очищенная таблица.

    Возвращает
    ----------
    x_feat, y_feat : str
        Столбцы с «anxiety» и «depression» в названии, если они есть;
        иначе первые два числовых столбца.
    """
    try:
        return pick(df, "anxiety"), pick(df, "depression")
    except ValueError:
        numeric = list(df.select_dtypes("number").columns)
        return numeric[0], numeric[1]


def pick(df: pd.DataFrame, key: str) -> str:
    """Имя числового столбца, в названии которого есть key (приоритет у столбцов со 'score').

    Параметры
    ---------
    df : pd.DataFrame
        Таблица данных.
    key : str
        Подстрока в нижнем регистре, например "anxiety".

    Возвращает
    ----------
    name : str
        Название столбца.
    """
    num = df.select_dtypes("number").columns
    hits = [c for c in num if key in c.lower()]
    if not hits:
        raise ValueError(f"не найден числовой столбец с '{key}': {list(df.columns)}")
    scored = [c for c in hits if "score" in c.lower()]
    return (scored or hits)[0]


def level(z: float) -> str:
    """Словесная оценка центра кластера относительно среднего по выборке.

    Параметры
    ---------
    z : float
        Координата центра в стандартных отклонениях от среднего.

    Возвращает
    ----------
    text : str
        "низкий" при z < -0.5, "высокий" при z > 0.5, иначе "средний".
    """
    if z < -0.5:
        return "низкий"
    if z > 0.5:
        return "высокий"
    return "средний"


def cluster_fuzzy(
    df: pd.DataFrame,
    x_feat: str,
    y_feat: str,
    c: int,
    m: float,
    eps: float,
    max_iter: int,
    n_init: int,
    seed: int,
    border: float,
) -> Tuple[Figure, pd.DataFrame, str]:
    """Обучить нечёткие k-средние по двум признакам и подготовить результат для показа.

    Параметры
    ---------
    df : pd.DataFrame
        Таблица данных.
    x_feat, y_feat : str
        Названия двух разных числовых признаков (оси графика).
    c : int
        Число кластеров, не меньше 2.
    m : float
        Экспоненциальный вес, строго больше 1.
    eps : float
        Параметр останова по ||U(l) - U(l-1)||.
    max_iter : int
        Максимальное число итераций одного запуска.
    n_init : int
        Число запусков с разными случайными стартами; берётся запуск с минимальным J.
    seed : int
        Зерно первого запуска (следующие используют seed+1, seed+2, ...).
    border : float
        Порог пограничности: пациент пограничный, если его максимальная степень
        принадлежности меньше border.

    Возвращает
    ----------
    fig : matplotlib.figure.Figure
        График разбиения: цвет - кластер, размер точки - размытость принадлежности.
    table : pd.DataFrame
        По строке на кластер: номер, описание, число пациентов, число пограничных,
        центр в исходных единицах.
    summary : str
        Текст с метриками (J, индекс Хие-Бени, итерации, сходимость) в формате Markdown.

    Исключения
    ----------
    ValueError
        Если признаки совпадают или данных слишком мало.
    """
    if x_feat == y_feat:
        raise ValueError("выберите два разных признака")
    data = df[[x_feat, y_feat]].dropna()
    N = len(data)
    if N < c:
        raise ValueError(f"после удаления пропусков осталось {N} пациентов, меньше числа кластеров")

    raw = data.to_numpy(dtype=float)
    mu, sigma = raw.mean(axis=0), raw.std(axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    X = (raw - mu) / sigma                                   # евклидова норма чувствительна к масштабу

    runs = [FuzzyCMeans(c, m=m, eps=eps, max_iter=max_iter, random_state=seed + i).fit(X)
            for i in range(int(n_init))]
    best = min(runs, key=lambda r: r.objective_)

    # Нумерация кластеров: по возрастанию суммарной выраженности признаков (центры в z-единицах)
    order = np.argsort(best.centers_.sum(axis=1))
    U = best.U_[order]
    V = best.centers_[order]
    centers = V * sigma + mu                                 # центры в исходных единицах
    mx = U.max(axis=0)
    labels = U.argmax(axis=0)

    names: List[str] = []
    for i in range(c):
        names.append(f"{x_feat}: {level(V[i, 0])}, {y_feat}: {level(V[i, 1])}")

    # --- график ---
    jitter = np.random.default_rng(0).normal(0, 0.03, raw.shape) * sigma   # только для показа
    fig = Figure(figsize=(9, 6.5))
    ax = fig.subplots()
    pt_colors = [COLORS[k % len(COLORS)] for k in labels]
    ax.scatter(raw[:, 0] + jitter[:, 0], raw[:, 1] + jitter[:, 1], c=pt_colors,
               s=12 + 90 * (1 - mx), alpha=0.55, edgecolors="none")
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", c="k", s=170, edgecolors="w", linewidths=1.2, zorder=3)
    for i in range(c):
        ax.annotate(str(i), centers[i], xytext=(7, 7), textcoords="offset points",
                    fontsize=13, fontweight="bold", zorder=4)
    handles = [Patch(color=COLORS[i % len(COLORS)], label=f"{i}: {names[i]}") for i in range(c)]
    ax.legend(handles=handles, title="Кластер", loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=1, frameon=False, fontsize=9)
    ax.set_xlabel(x_feat)
    ax.set_ylabel(y_feat)
    ax.set_title("Крупные точки - пациенты с размытой принадлежностью (ближе к границе)")
    fig.tight_layout()

    # --- таблица ---
    rows = []
    for i in range(c):
        mine = labels == i
        rows.append({
            "Кластер": i,
            "Описание": names[i],
            "Пациентов": int(mine.sum()),
            "Пограничных": int((mine & (mx < border)).sum()),
            f"Центр: {x_feat}": round(float(centers[i, 0]), 2),
            f"Центр: {y_feat}": round(float(centers[i, 1]), 2),
        })
    table = pd.DataFrame(rows)

    xb = best.xie_beni(X)
    summary = (
        f"**J** = {best.objective_:.4f} &nbsp;|&nbsp; **индекс Хие-Бени** = {xb:.4f} "
        f"&nbsp;|&nbsp; итераций: {best.n_iter_} &nbsp;|&nbsp; "
        f"{'сошлось' if best.converged_ else 'остановка по max_iter (не сошлось)'}\n\n"
        f"Пациентов: {N} из {len(df)}. Пограничных (max μ < {border}): "
        f"{int((mx < border).sum())} ({(mx < border).mean():.1%}). "
        f"Запусков: {int(n_init)}, выбран с минимальным J (разброс J: "
        f"{max(r.objective_ for r in runs) - best.objective_:.4g}).\n\n"
        "Кластеры пронумерованы по возрастанию суммарной выраженности обоих признаков: "
        "0 - наименьшая, последний - наибольшая. «Низкий/высокий» - положение центра "
        "относительно среднего по выборке (порог 0.5 стандартного отклонения)."
    )
    return fig, table, summary


def build_ui(default_df: Optional[pd.DataFrame], default_report: str):
    """Собрать интерфейс Gradio.

    Параметры
    ---------
    default_df : pd.DataFrame | None
        Очищенная таблица по умолчанию (датасет с Kaggle) или None, если скачать
        не удалось; тогда пользователь должен загрузить свой файл.
    default_report : str
        Текст отчёта о предобработке таблицы по умолчанию (или сообщение об ошибке).

    Возвращает
    ----------
    demo : gradio.Blocks
        Готовый интерфейс; запускается методом launch().
    """
    import gradio as gr

    def numeric_of(df: Optional[pd.DataFrame]) -> List[str]:
        return [] if df is None else list(df.select_dtypes("number").columns)

    def dropdowns(df: Optional[pd.DataFrame]):
        if df is None:
            return gr.Dropdown(choices=[], value=None), gr.Dropdown(choices=[], value=None)
        x, y = default_features(df)
        return gr.Dropdown(choices=numeric_of(df), value=x), gr.Dropdown(choices=numeric_of(df), value=y)

    def on_file(file):
        """Загрузка CSV: предобработка, обновление списков признаков и отчёта."""
        if file is None:                                         # файл убрали - возвращаемся к данным по умолчанию
            return (default_df, *dropdowns(default_df), default_report)
        path = file if isinstance(file, str) else file.name
        try:
            df, report = preprocess(read_csv_any(path))
        except Exception as e:
            raise gr.Error(f"Не удалось обработать файл: {e}")
        return (df, *dropdowns(df), report)

    def run(df, x_feat, y_feat, c, m, eps, max_iter):
        if df is None:
            raise gr.Error("Сначала загрузите CSV-файл")
        try:
            return cluster_fuzzy(df, x_feat, y_feat, int(c), float(m), float(eps),
                                 int(max_iter), N_INIT, SEED, BORDER)
        except ValueError as e:
            raise gr.Error(str(e))

    dx, dy = default_features(default_df) if default_df is not None else (None, None)

    with gr.Blocks(title="Нечёткие k-средние") as demo:
        gr.Markdown("# Нечёткая кластеризация пациентов\n"
                    "Алгоритм нечётких k-средних (fuzzy c-means), собственная реализация.")
        state = gr.State(default_df)
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(label="Свой CSV-файл (без него - датасет с Kaggle)",
                                 file_types=[".csv"], type="filepath")
                x_feat = gr.Dropdown(numeric_of(default_df), value=dx, label="Признак по оси X")
                y_feat = gr.Dropdown(numeric_of(default_df), value=dy, label="Признак по оси Y")
                c = gr.Slider(2, 8, value=3, step=1, label="Число кластеров c")
                m = gr.Slider(1.1, 4.0, value=2.0, step=0.1, label="Экспоненциальный вес m")
                eps = gr.Number(value=1e-6, label="Параметр останова eps")
                max_iter = gr.Number(value=500, precision=0, label="Максимум итераций")
                btn = gr.Button("Кластеризовать", variant="primary")
            with gr.Column(scale=2):
                prep = gr.Markdown(default_report)
                plot = gr.Plot(label="Разбиение")
                summary = gr.Markdown()
                table = gr.Dataframe(label="Кластеры", interactive=False, wrap=True)
        upload.change(on_file, upload, [state, x_feat, y_feat, prep])
        btn.click(run, [state, x_feat, y_feat, c, m, eps, max_iter],
                  [plot, table, summary])
    return demo


if __name__ == "__main__":
    try:
        data, info = preprocess(load_dataframe())
    except Exception as err:                                     # нет интернета или файла: пользователь загрузит свой
        data, info = None, f"Не удалось получить датасет по умолчанию ({err}). Загрузите CSV-файл."
    build_ui(data, info).launch()