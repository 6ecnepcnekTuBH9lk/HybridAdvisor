from pathlib import Path

MODEL = "Qwen2.5-0.5B-Instruct Q5_K_M"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "qwen2.5-0.5b-instruct-q5_k_m.gguf"

PROMPT = """Классифицируй вопрос о подборе коэффициента гибридной модели. Выбери только один код.
BEST - выбор лучшего коэффициента, наибольшей метрики или веса.
GAP - сравнение лидера со вторым местом, разница, отрыв, преимущество.
LIST - вывод всех вариантов, строк или полной таблицы.
OTHER - посторонний вопрос."""
EXAMPLES = [
    ("Какой вес лучше?", "BEST"),
    ("Покажи все результаты.", "LIST"),
    ("Насколько лидер опережает второй вариант?", "GAP"),
    ("Какая погода?", "OTHER"),
    ("Выбери оптимальный коэффициент для R1", "BEST"),
    ("Покажи таблицу замеров", "LIST"),
    ("В чём преимущество первого места над вторым?", "GAP"),
    ("Насколько лучше лидер?", "GAP"),
    ("Сравни две лучшие настройки", "GAP"),
    ("Какая разница между двумя первыми?", "GAP"),
    ("Сравни первый и второй варианты.", "GAP"),
    ("Сравни два лучших варианта.", "GAP"),
    ("Сколько времени?", "OTHER"),
    ("Какой отрыв от второго места?", "GAP"),
]


class Router:
    def __init__(self, path=MODEL_PATH):
        from llama_cpp import Llama, LlamaGrammar
        self.llm = Llama(model_path=str(path), n_ctx=2048, n_threads=4,
                         n_threads_batch=4, seed=42, verbose=False)
        self.grammar = LlamaGrammar.from_string(
            'root ::= "BEST" | "GAP" | "LIST" | "OTHER"', verbose=False)

    def __call__(self, question):
        messages = [{"role": "system", "content": PROMPT}]
        for query, label in EXAMPLES:
            messages.extend([{"role": "user", "content": query},
                             {"role": "assistant", "content": label}])
        messages.append({"role": "user", "content": question})
        response = self.llm.create_chat_completion(
            messages=messages, temperature=0, grammar=self.grammar, max_tokens=8)
        choice = response["choices"][0]
        label = choice["message"]["content"].strip()
        if choice["finish_reason"] != "stop" or label not in {"BEST", "GAP", "LIST", "OTHER"}:
            raise ValueError("Модель не выбрала действие.")
        return label
