import re
from dataclasses import dataclass, asdict
from decimal import Decimal

from journal import fmt, rank_runs


@dataclass(frozen=True)
class Task:
    intent: str
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Reply:
    action: str
    message: str
    candidates: tuple[str, ...] = ()


@dataclass
class Memory:
    selected: str | None = None
    pending: Task | None = None


ACTIONS = {
    "BEST": "Выбрать лучший коэффициент",
    "GAP": "Вычислить отрыв от второго места",
    "LIST": "Показать записи журнала",
}


class Analyst:
    def __init__(self, journal):
        self.journal = journal
        self.names = tuple(dict.fromkeys(r.experiment for r in journal))

    def handle(self, task, trace):
        targets = task.targets or self.names
        invalid = [name for name in targets if name not in self.names]
        trace.append("Поиск экспериментов - " + ", ".join(self.names))
        if invalid:
            return Reply("clarify", "Нет записей для " + ", ".join(invalid) + ".", self.names)
        if len(targets) != 1:
            return Reply("clarify", "В журнале несколько экспериментов. Нужен один из них - " + ", ".join(targets) + ".", targets)

        name = targets[0]
        result = rank_runs(self.journal, name)
        trace.append(f"rank_runs({name}) - " + " | ".join(r.describe() for r in result.rows))
        if task.intent == "LIST":
            text = "\n".join(r.describe() for r in result.rows)
            return Reply("list", f"{name}\n{text}", targets)
        if result.problem:
            return Reply("stop", f"{name}. {result.problem} Выбор приостановлен.", targets)

        best = result.leaders[0]
        weights = list(dict.fromkeys(r.alpha for r in result.leaders))
        ids = ", ".join(f"[{r.number}]" for r in result.leaders)
        trace.append(f"Максимум {fmt(best.ndcg)} в {ids}. Отрыв - {fmt(result.gap)}.")
        if len(weights) == 1:
            text = (f"{name}. α={fmt(best.alpha)}, NDCG@10={fmt(best.ndcg)} {ids}. "
                    f"Вес BPR-MF - {fmt(best.alpha)}, вес профиля - {fmt(1 - best.alpha)}.")
        else:
            values = " и ".join(map(fmt, weights))
            text = f"{name}. Максимум NDCG@10={fmt(best.ndcg)} при α={values} {ids}."
        if task.intent == "GAP":
            if any(r.alpha is None for r in result.rows):
                text += " Для сравнения нужны коэффициенты всех вариантов."
            elif result.gap is None:
                text += " Для сравнения нужен второй известный коэффициент."
            elif result.gap == Decimal(0):
                text += " Отрыв равен нулю."
            else:
                second = next(r for r in result.rows if r.alpha is not None
                              and r.ndcg == best.ndcg - result.gap)
                text += (f" Второе место - α={fmt(second.alpha)} [{second.number}]. "
                         f"Отрыв по NDCG@10 равен {fmt(best.ndcg)} - "
                         f"{fmt(second.ndcg)} = {fmt(result.gap)}.")
        return Reply("answer", text, targets)


class Coordinator:
    def __init__(self, router, analyst):
        self.router = router
        self.analyst = analyst
        self.memory = Memory()
        self.history = []

    def ask(self, question):
        question = question.strip()
        if not question or len(question) > 300 or "<|" in question:
            raise ValueError("Запрос должен содержать от 1 до 300 символов без служебных меток.")
        trace = []
        entry = {"question": question, "before": asdict(self.memory), "trace": trace}
        if question == "/сброс":
            self.memory = Memory()
            answer = "Контекст выбора очищен."
        else:
            answer = self._decide(question, trace)
        entry.update(answer=answer, after=asdict(self.memory))
        self.history.append(entry)
        return answer

    def _decide(self, question, trace):
        names = tuple(dict.fromkeys(re.findall(r"\bR[0-9]+\b", question.upper())))
        pending = self.memory.pending
        short = re.fullmatch(r"(?:для\s+)?(?:эксперимент[а]?\s+)?R[0-9]+[.!?]?",
                             question, re.I)
        if pending and short:
            if names[0] not in pending.targets:
                return "Ожидается один из экспериментов " + ", ".join(pending.targets) + "."
            intent = pending.intent
            trace.append(f"Из памяти - {intent}, варианты " + ", ".join(pending.targets) + ".")
        elif short:
            intent = "BEST"
            trace.append("Выбор по номеру эксперимента - BEST.")
        else:
            intent = self.router(question)
            trace.append(f"Решение LLM - {intent}.")
            if intent not in ACTIONS:
                return "Доступны подбор веса, сравнение двух лучших вариантов и просмотр записей."
            if not names and self.memory.selected and not pending:
                names = (self.memory.selected,)
                trace.append("Из памяти - эксперимент " + names[0] + ".")
        task = Task(intent, names)
        scope = ", ".join(names) if names else "эксперимент не указан"
        trace.append(f"Координатор -> Аналитик. {ACTIONS[intent]}, {scope}.")
        result = self.analyst.handle(task, trace)
        trace.append("Аналитик -> Координатор. " + result.message)
        if result.action == "clarify":
            self.memory.pending = Task(intent, result.candidates)
            options = " или ".join(result.candidates)
            prefix = result.message + " " if result.message.startswith("Нет записей") else ""
            return f"{prefix}Какой эксперимент выбрать - {options}?"
        self.memory = Memory(selected=result.candidates[0])
        return result.message
