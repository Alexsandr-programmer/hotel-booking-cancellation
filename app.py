"""Локальная демонстрация. Запуск из папки проекта: python app.py"""
import json
import math
import re
import sys
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parent
MODEL = CatBoostClassifier().load_model(str(ROOT / "models/catboost_final.cbm"))
PREP = joblib.load(ROOT / "data/final_preprocessing.joblib")
THRESHOLD = float(PREP["threshold"])
MONTHS = "January February March April May June July August September October November December".split()
MONTHS_RU = "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()

LABELS = {
    "hotel": "Тип отеля", "arrival": "Дата заезда", "lead_time": "Дней до заезда",
    "nights": "Ночей", "adr": "Тариф за ночь, €", "country": "Страна (код)",
    "adults": "Взрослых", "children": "Детей", "babies": "Младенцев",
    "market_segment": "Сегмент", "agent": "Код агентства", "total_of_special_requests": "Пожеланий",
    "meal": "Питание", "reserved_room_type": "Тип номера", "distribution_channel": "Канал продаж",
    "customer_type": "Тип клиента", "company": "Код компании", "is_repeated_guest": "Повторный гость",
    "previous_cancellations": "Отмен в прошлом", "previous_bookings_not_canceled": "Броней без отмены",
    "guests": "Всего гостей", "stays_in_weekend_nights": "Ночей в выходные",
    "stays_in_week_nights": "Ночей в будни", "arrival_date_month": "Месяц заезда",
    "arrival_date_year": "Год заезда", "arrival_date_day_of_month": "День месяца",
    "arrival_date_week_number": "Неделя заезда", "only_cancellations": "Ранее только отмены"
}
CHOICES = {
    "hotel": {"City Hotel": "Городской", "Resort Hotel": "Курортный"},
    "meal": {"BB": "Завтрак", "SC": "Без питания", "HB": "Полупансион", "FB": "Полный пансион"},
    "reserved_room_type": {c: c for c in "ABCDEFGHL"},
    "customer_type": {"Transient": "Индивидуальный", "Transient-Party": "Связанные брони",
                      "Group": "Группа", "Contract": "По контракту"},
    "is_repeated_guest": {"0": "Нет", "1": "Да"},
    "market_segment": {"Direct": "Напрямую", "Corporate": "Корпоративный", "Online TA": "Онлайн-агент",
                       "Offline TA/TO": "Туроператор", "Groups": "Группы", "Aviation": "Экипаж",
                       "Complementary": "Бесплатно", "Undefined": "Не указан"},
    "distribution_channel": {"Direct": "Напрямую", "TA/TO": "Посредник", "Corporate": "Корпоративный",
                             "GDS": "GDS", "Undefined": "Не указан"}
}
# Границы ввода для демонстрации.
LIMITS = {"lead_time": 3650, "nights": 365, "adr": 100000, "adults": 100, "children": 50,
          "babies": 50, "total_of_special_requests": 5, "previous_cancellations": 1000,
          "previous_bookings_not_canceled": 1000, "agent": 999999, "company": 999999}

CITY = dict(hotel="City Hotel", arrival="2016-08-08", lead_time=120, nights=3, adr=145,
            country="DEU", adults=2, children=0, babies=0, market_segment="Online TA",
            agent=9, total_of_special_requests=0, meal="BB", reserved_room_type="A",
            distribution_channel="TA/TO", customer_type="Transient", company=0,
            is_repeated_guest=0, previous_cancellations=0, previous_bookings_not_canceled=0)
EXAMPLES = {
    "Городской отель": CITY,
    "Семейный отдых": dict(CITY, hotel="Resort Hotel", arrival="2017-07-07", nights=7, children=2,
                           country="GBR", adr=185, agent=240, reserved_room_type="D", total_of_special_requests=2),
    "Командировка": dict(CITY, country="PRT", lead_time=3, nights=2, adults=1, adr=90, agent=0, company=40,
                         distribution_channel="Corporate", market_segment="Corporate", is_repeated_guest=1,
                         previous_bookings_not_canceled=4, total_of_special_requests=1)
}


def features(data):
    """Проверка одной брони и расчёт 27 признаков в порядке обучения."""
    if not isinstance(data, dict):
        raise ValueError("Ожидались данные одной брони.")
    row = {}
    for key in CITY:
        value = str(data.get(key, "")).strip()
        label = LABELS[key]
        if not value or data[key] is None:
            raise ValueError(f"Заполните поле «{label}».")
        if len(value) > 40:
            raise ValueError(f"Слишком длинное значение в поле «{label}».")
        if key in CHOICES:
            if value not in CHOICES[key]:
                raise ValueError(f"Выберите значение из списка «{label}».")
            row[key] = int(value) if key == "is_repeated_guest" else value
        elif key in LIMITS:
            try:
                number = float(value.replace(",", ".")) if key == "adr" else int(value)
            except ValueError:
                raise ValueError(f"Введите число в поле «{label}».") from None
            if not math.isfinite(number) or not 0 <= number <= LIMITS[key]:
                raise ValueError(f"«{label}» должно быть от 0 до {LIMITS[key]}.")
            row[key] = str(number) if key in ("agent", "company") else number
        elif key == "country":
            value = "Нет данных" if value == "-" else value.upper()
            if value == "NAN" or (value != "Нет данных" and not re.fullmatch("[A-Z]{3}|CN", value)):
                raise ValueError("Введите код страны из трёх латинских букв или дефис.")
            row[key] = value
        elif key == "arrival":
            try:
                arrival = date.fromisoformat(value)
            except ValueError:
                raise ValueError("Укажите корректную дату заезда.") from None
            if not date(2015, 7, 1) <= arrival <= date(2017, 8, 31):
                raise ValueError("Выберите дату заезда с 01.07.2015 по 31.08.2017.")

    row["guests"] = row["adults"] + row["children"] + row["babies"]
    if not row["guests"]:
        raise ValueError("Укажите хотя бы одного гостя.")
    row["only_cancellations"] = int(row["previous_cancellations"] > 0 and
                                    row["previous_bookings_not_canceled"] == 0)
    row["arrival_date_year"] = arrival.year
    row["arrival_date_month"] = MONTHS[arrival.month - 1]
    row["arrival_date_day_of_month"] = arrival.day
    jan1 = date(arrival.year, 1, 1)
    row["arrival_date_week_number"] = 1 + ((arrival - jan1).days + jan1.isoweekday() % 7) // 7
    # В исходных данных выходные считаются по дню окончания ночи.
    # Ночи с субботы и воскресенья соответствуют воскресенью и понедельнику.
    weekend = sum((arrival.weekday() + i) % 7 in (6, 0) for i in range(row["nights"]))
    row["stays_in_weekend_nights"] = weekend
    row["stays_in_week_nights"] = row["nights"] - weekend
    return pd.DataFrame([row], columns=PREP["columns"])


def predict(data, *, web=False):
    # Веб-форма берёт календарные признаки из выбранного примера.
    if web and isinstance(data, dict):
        name = data.get("example", "Городской отель")
        if not isinstance(name, str) or name not in EXAMPLES:
            raise ValueError("Выберите пример бронирования.")
        data = dict(data, arrival=EXAMPLES[name]["arrival"])
    x = features(data)
    pool = Pool(x, cat_features=PREP["categories"])
    p = float(MODEL.predict_proba(pool)[0, 1])
    shap = MODEL.get_feature_importance(pool, type="ShapValues")[0]
    factors = []
    order = abs(shap[:-1]).argsort()[::-1]
    if web:
        order = [i for i in order if not x.columns[i].startswith("arrival_date_")]
    for i in order[:5]:
        key = x.columns[i]
        value = str(x.at[0, key])
        if key == "arrival_date_month":
            value = MONTHS_RU[MONTHS.index(value)]
        elif key == "only_cancellations":
            value = "Да" if value == "1" else "Нет"
        value = CHOICES.get(key, {}).get(value, value)
        factors.append(dict(feature=key, label=LABELS[key], value=value, impact=float(shap[i])))
    return dict(probability=p, threshold=THRESHOLD, prediction=int(p >= THRESHOLD), factors=factors)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply((ROOT / "index.html").read_bytes(), mime="text/html")
        elif path == "/config":
            examples = {name: {k: v for k, v in row.items() if k != "arrival"}
                        for name, row in EXAMPLES.items()}
            labels = {k: LABELS[k] for k in examples["Городской отель"]}
            self.reply(dict(labels=labels, choices=CHOICES, examples=examples, threshold=THRESHOLD))
        else:
            self.reply({"error": "Страница не найдена."}, 404)

    def do_POST(self):
        if self.path != "/predict":
            return self.reply({"error": "Адрес не найден."}, 404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size < 16384 or self.headers.get_content_type() != "application/json":
                raise ValueError("Проверьте формат и объём данных.")
            result = predict(json.loads(self.rfile.read(size)), web=True)
        except (json.JSONDecodeError, UnicodeError):
            return self.reply({"error": "Не удалось прочитать данные брони."}, 400)
        except ValueError as error:
            return self.reply({"error": str(error)}, 400)
        self.reply(result)


def make_server(port=8765):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    with make_server() as server:
        print("Проверка брони — http://127.0.0.1:8765/  •  Ctrl+C для выхода")
        if "--open" in sys.argv:
            import webbrowser
            webbrowser.open("http://127.0.0.1:8765/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

