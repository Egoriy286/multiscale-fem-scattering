"""Generate numerical paragraphs from the verified frequency-wise errors."""

import csv
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
study = json.loads((P / "summary.json").read_text())
m = study["chosen"]
names = {m: "MS-" + m.upper() + "-SNO", "fno": "FNO"}
data = study["results"]
with (P / "errors.csv").open() as f:
    rows = list(csv.DictReader(f))
with (P / "projections.csv").open() as f:
    projs = list(csv.DictReader(f))


def errors(model, K):
    d = [
        r
        for r in rows
        if int(r["K"]) == K and r["method"] == model and r["split"] == "test"
    ]
    return np.array(sorted((float(r["k"]), float(r["error_pct"])) for r in d)).T


def pct(x, d=2):
    return "$" + f"{x:.{d}f}".replace(".", "{,}") + r"\%$"


def proj(model, K, rank, split="validation"):
    return float(
        next(
            r["mean_pct"]
            for r in projs
            if r["method"] == model
            and int(r["K"]) == K
            and int(r["rank"]) == rank
            and r["split"] == split
        )
    )


def val(model, K, key="mean"):
    return pct(data[model + str(K)][key])


def numbers():
    title = names[m]
    t = []

    def command(name, value):
        t.append("\\newcommand{\\" + name + "}{" + value + "}")

    command(
        "abstractresult",
        f"Средняя погрешность {title} на тестовых частотах составила {val(m, 6)} и {val(m, 20)}, для нейрооператора Фурье получено {val('fno', 6)} и {val('fno', 20)} соответственно.",
    )
    command(
        "rankresult",
        r"На рис.~\ref{fig:ranks} показано, как ранг ограничивает точность представления поля. Для $K=6$ при переходе от 20 к 48 модам средняя ошибка проекции уменьшается с "
        + pct(proj(m, 6, 20))
        + " до "
        + pct(proj(m, 6, 48), 4)
        + ". Для $K=20$ увеличение ранга с 20 до 160 уменьшает её с "
        + pct(proj(m, 20, 20))
        + " до "
        + pct(proj(m, 20, 160))
        + ". При вычислении этих величин проверочные решения проектировались на базисы, построенные по обучающим полям.",
    )
    k, e = errors(m, 20)
    _, g = errors("fno", 20)
    command(
        "profiletext",
        r"При $K=6$ средняя ошибка "
        + title
        + " равна "
        + val(m, 6)
        + ", медиана составляет "
        + val(m, 6, "median")
        + r". Разброс виден на рис.~\ref{fig:profiles}. Для модели, обученной на всём диапазоне до 20, средняя ошибка на 150 частотах из $[0{,}1;6]$ составляет "
        + pct(e[k <= 6].mean())
        + r", а на 150 частотах из $(6;20]$ --- "
        + pct(e[k > 6].mean())
        + ". Для FNO соответствующие величины равны "
        + pct(g[k <= 6].mean())
        + " и "
        + pct(g[k > 6].mean())
        + ".",
    )
    command(
        "fieldtext",
        r"При $k=5{,}990$ ошибки "
        + title
        + " и FNO составляют соответственно "
        + pct(errors(m, 6)[1, -1])
        + " и "
        + pct(errors("fno", 6)[1, -1])
        + r", а при $k=19{,}939$ --- "
        + pct(e[-1])
        + " и "
        + pct(g[-1])
        + ". На рисунке показана действительная часть поля, тогда как при вычислении ошибок учтены обе компоненты.",
    )
    command(
        "conclusiontext",
        "При переходе от диапазона до 6 к диапазону до 20 средняя тестовая ошибка "
        + title
        + " увеличилась с "
        + val(m, 6)
        + " до "
        + val(m, 20)
        + ". На широком диапазоне ошибка проекции составила "
        + pct(proj(m, 20, 160, "test"))
        + r". Различие между этой величиной и ошибкой прогноза показывает, что дальнейшее увеличение ранга решает лишь часть задачи. Необходимо также точнее определять зависимость коэффициентов от волнового числа. Сравнение с FNO относится к выбранной сетке $40\times40$ и включает влияние пространственной интерполяции.",
    )
    (P / "numbers.tex").write_text("\n".join(t) + "\n")
    (P / "basis_text.tex").write_text((P / f"{m}.tex").read_text())


def table():
    lines = [
        r"\begin{table}[!htb]\centering",
        r"\caption{Относительные погрешности на тестовых частотах, \%}\label{tab:accuracy}",
        r"\small\begin{tabular}{clrrrr}\hline",
        r"$K$ & Метод & Проекция & Среднее & Медиана & 95-й процентиль\\\hline",
    ]
    for K, rank in [(6, 48), (20, 160)]:
        for model, name in names.items():
            rec = data[model + str(K)]
            p = proj(model, K, rank if model == m else 0, "test")
            fields = [f"{p:.4f}" if p < 0.01 else f"{p:.2f}"] + [
                f"{rec[key]:.2f}" for key in ["mean", "median", "p95"]
            ]
            lines.append(
                " & ".join([str(K), name] + [x.replace(".", ",") for x in fields])
                + r"\\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}\end{table}")
    (P / "accuracy.tex").write_text("\n".join(lines) + "\n")


numbers()
table()
