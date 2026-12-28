import csv
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Run:
    number: int
    experiment: str
    alpha: Decimal | None
    ndcg: Decimal | None

    def describe(self):
        return f"[{self.number}] α={fmt(self.alpha)}, NDCG@10={fmt(self.ndcg)}"


def fmt(value):
    return "нет данных" if value is None else format(value, "f").replace(".", ",")


def number(text, line):
    if not text:
        return None
    if not re.fullmatch(r"[01](?:[.,]\d{1,12})?", text):
        raise ValueError(f"Строка {line}. Ожидается число от 0 до 1 или пустое поле.")
    value = Decimal(text.replace(",", "."))
    if value > 1:
        raise ValueError(f"Строка {line}. Значение больше 1.")
    return value


def load_csv(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        header = file.readline()
        separator = ";" if ";" in header else ","
        fields = [field.strip().lower() for field in header.strip().split(separator)]
        if fields != ["experiment", "alpha", "ndcg10"]:
            raise ValueError("Ожидаются столбцы experiment, alpha, ndcg10.")
        for line, raw in enumerate(csv.reader(file, delimiter=separator, strict=True), 2):
            if not raw:
                continue
            if len(raw) != 3:
                raise ValueError(f"Строка {line}. Ожидаются три поля.")
            name, weight, score = (cell.strip() for cell in raw)
            name = name.upper()
            if not re.fullmatch(r"R[0-9]{1,9}", name):
                raise ValueError(f"Строка {line}. Номер эксперимента должен иметь вид R5.")
            rows.append(Run(len(rows) + 1, name, number(weight, line), number(score, line)))
    if not rows:
        raise ValueError("В журнале нет замеров.")
    return tuple(rows)


@dataclass(frozen=True)
class Ranking:
    rows: tuple[Run, ...]
    leaders: tuple[Run, ...] = ()
    gap: Decimal | None = None
    problem: str = ""


def rank_runs(journal, experiment):
    rows = tuple(r for r in journal if r.experiment == experiment)
    if not rows:
        return Ranking(rows, problem="Нет записей для выбранного эксперимента.")
    missing = [f"[{r.number}] α={fmt(r.alpha)}" for r in rows if r.ndcg is None]
    if missing:
        return Ranking(rows, problem="Не хватает NDCG@10 для " + ", ".join(missing) + ".")
    by_alpha = {}
    for r in rows:
        if r.alpha is None:
            continue
        previous = by_alpha.setdefault(r.alpha, r)
        if previous.ndcg != r.ndcg:
            reason = (f"Для α={fmt(r.alpha)} расходятся оценки в записях "
                      f"[{previous.number}] и [{r.number}]. Нужна сверка условий.")
            return Ranking(rows, problem=reason)
    top = max(r.ndcg for r in rows)
    leaders = tuple(r for r in rows if r.ndcg == top)
    unknown = [f"[{r.number}]" for r in leaders if r.alpha is None]
    if unknown:
        reason = f"Максимум NDCG@10={fmt(top)}. Неизвестен α в " + ", ".join(unknown) + "."
        return Ranking(rows, leaders, problem=reason)
    scores = sorted((r.ndcg for r in by_alpha.values()), reverse=True)
    gap = scores[0] - scores[1] if len(scores) > 1 else None
    return Ranking(rows, leaders, gap)
