"""Проверки работы формы на примерах. Запуск из папки проекта: python tests.py"""
import math
from pathlib import Path

import pandas as pd
import app

city, family, work = app.EXAMPLES.values()
# Для каждого валидного ввода проверяю и прогноз, и один ожидаемый признак.
CASES = [
    ("Обычный", "Городской отель", city, "nights", 3),
    ("Обычный", "Семья с двумя детьми", family, "guests", 4),
    ("Обычный", "Командировка", work, "is_repeated_guest", 1),
    ("Обычный", "Заезд в день брони", dict(city, lead_time=0), "lead_time", 0),
    ("Обычный", "Цена 95,50 €", dict(city, adr="95,50"), "adr", 95.5),
    ("Сложный", "Без ночёвки", dict(city, nights=0, adr=0), "stays_in_week_nights", 0),
    ("Сложный", "Страна неизвестна", dict(city, country="-"), "country", "Нет данных"),
    ("Сложный", "Раньше только отмены", dict(city, previous_cancellations=3), "only_cancellations", 1),
    ("Некорректный", "Пустая цена", dict(city, adr=""), None, "Заполните поле"),
    ("Некорректный", "Цена «abc»", dict(city, adr="abc"), None, "Введите число")
]


def run():
    rows = []
    for i, (kind, name, data, key, expected) in enumerate(CASES, 1):
        if key:
            actual = app.features(data).at[0, key]
            assert actual == expected, (name, actual)
            result = app.predict(data)
            p = result["probability"]
            assert 0 <= p <= 1 and result["prediction"] == int(p >= app.THRESHOLD)
            factors = result["factors"]
            assert len(factors) == 5 and all(math.isfinite(f["impact"]) for f in factors)
            target = f"{app.LABELS[key]} = {expected}".replace(".", ",")
            answer = f"{actual} · {p:.1%} · класс {result['prediction']}".replace(".", ",")
        else:
            target = expected
            try:
                app.predict(data)
            except ValueError as error:
                answer = str(error)
                assert answer.startswith(expected), answer
            else:
                raise AssertionError(f"Пропущена ошибка в сценарии «{name}»")
        rows.append([i, kind, name, target, answer, "OK"])

    # В браузере запрашиваю прогноз без поля даты.
    for name, example in app.EXAMPLES.items():
        fields = {k: v for k, v in example.items() if k != "arrival"}
        web = app.predict(dict(fields, example=name), web=True)
        assert web["probability"] == app.predict(example)["probability"]
        assert len(web["factors"]) == 5
        assert all(not f["feature"].startswith("arrival_date_") for f in web["factors"])

    # Дополнительные проверки отказа при ошибочном вводе.
    for bad in [{"adr": "NaN"}, {"lead_time": -1}, {"adults": 0}, {"agent": "9"*50},
                {"arrival": "2016-02-31"}, {"nights": 3.5}, {"country": "12"}]:
        try:
            app.predict(dict(city, **bad))
        except ValueError:
            continue
        raise AssertionError(bad)

    table = pd.DataFrame(rows, columns=["№", "Тип", "Вход", "Ожидание", "Результат", "Статус"])
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "scenarios.csv", index=False)
    return table


if __name__ == "__main__":
    print(run().to_string(index=False))
