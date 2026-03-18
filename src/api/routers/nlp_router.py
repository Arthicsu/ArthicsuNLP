from fastapi import APIRouter, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import tensorflow as tf

import re, pickle

from keras.src.utils import pad_sequences

router = APIRouter()
templates = Jinja2Templates(directory="templates")

MODEL_PATH = "models/nlp_model.keras"
TOKENIZER_PATH = "models/tokenizer.pickle"
MAX_LEN = 200

def clean_russian_text(text):
    """
    Очистка русского текста от лишних символов

    Параметры:
    - remove_stopwords: удалять ли стоп-слова
    - min_word_length: минимальная длина слова
    """
    if not isinstance(text, str):
        text = str(text)
    # 1. Замена спецсимволов на пробелы
    text = re.sub(r'\xa0', ' ', text)  # неразрывный пробел
    text = re.sub(r'\\[ntr]', ' ', text)  # \n, \t, \r
    text = re.sub(r'\\x[0-9a-f]{2}', ' ', text)  # hex-символы типа \x97
    # 2. Приведение к нижнему регистру и замена ё на е
    text = text.lower().replace('ё', 'е')
    # 3. Удаление всего, кроме русских букв и базовых знаков препинания
    # (если хотите сохранить знаки препинания для анализа тональности,
    # можно добавить !?. в разрешенные символы)
    text = re.sub(r'[^а-я\s]', ' ', text)
    # 4. Удаление лишних пробелов
    text = re.sub(r'\s+', ' ', text).strip()
    return text

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("Модель и токенизатор успешно загружены")
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")


@router.get("/", response_class=HTMLResponse)
async def show_form(request: Request):
    return templates.TemplateResponse("nlp_form.html", {
        "request": request,
        "title": "Распознавание спутниковых снимков"
    })

detection_history = []
@router.post("/predict", response_class=HTMLResponse)
async def predict_display(
        request: Request,
        review_text_from_user: str = Form(...),
    ):
    try:
        cleaned_text = clean_russian_text(review_text_from_user)
        sequence = tokenizer.texts_to_sequences([cleaned_text])
        padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post', truncating='post')

        prediction = model.predict(padded)[0][0]

        is_good = prediction > 0.5
        confidence = prediction if is_good else (1 - prediction)

        return templates.TemplateResponse("nlp_result.html", {
            "request": request,
            "original_text": review_text_from_user,
            "class": "Положительный 👍" if is_good else "Отрицательный 👎",
            "class_css": "success" if is_good else "danger",
            "confidence": round(float(confidence) * 100, 2)
        })
    except Exception as e:
        return templates.TemplateResponse("error.html", {"request": request, "error": str(e), "status_code": 500})