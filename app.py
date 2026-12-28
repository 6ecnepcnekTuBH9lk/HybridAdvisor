import argparse
import csv
import json
from pathlib import Path

from agents import Analyst, Coordinator
from journal import load_csv
from router import MODEL, MODEL_PATH, Router

BASE = Path(__file__).resolve().parent
EXAMPLE = BASE / "examples" / "questions.txt"


def main():
    parser = argparse.ArgumentParser(description="Подбор веса BPR-MF по журналу экспериментов")
    parser.add_argument("csv", type=Path, nargs="?", default=BASE / "data" / "experiments.csv")
    parser.add_argument("--demo", action="store_true", help="Вопросы из examples/questions.txt")
    parser.add_argument("--trace", action="store_true", help="Сообщения агентов и расчёты")
    parser.add_argument("--save", type=Path, help="Новый файл журнала сеанса в JSON")
    args = parser.parse_args()
    journal = load_csv(args.csv)
    if args.save and args.save.exists():
        raise ValueError("Файл для записи уже существует.")
    if not MODEL_PATH.is_file():
        raise ValueError("Нет модели. Команда загрузки - python download_model.py")
    print("HybridAdvisor | Подбор веса BPR-MF")
    print("Журнал", args.csv.name, "- число записей", len(journal))
    print("Модель", MODEL, flush=True)
    session = Coordinator(Router(), Analyst(journal))
    if args.demo:
        queries = iter(EXAMPLE.read_text(encoding="utf-8").splitlines())
    else:
        print("Доступны выбор α, сравнение лидеров и просмотр записей.")
        print("Команды /сброс, /выход")
        queries = None
    while True:
        try:
            if queries is None:
                question = input("\nЗапрос > ").strip()
            else:
                question = next(queries)
                print("\nЗапрос >", question)
        except (StopIteration, EOFError, KeyboardInterrupt):
            break
        if question == "/выход":
            break
        if not question:
            continue
        try:
            answer = session.ask(question)
        except ValueError as error:
            if args.demo:
                raise
            print(error)
            continue
        print("Ответ >", answer, flush=True)
        if args.trace:
            for line in session.history[-1]["trace"]:
                print("  " + line)
    if args.save:
        data = {"model": MODEL, "journal": args.csv.name, "turns": session.history}
        with args.save.open("x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, csv.Error, ImportError) as error:
        raise SystemExit(f"Ошибка. {error}")
