import pickle

import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense, Dropout
import nltk
from nltk.corpus import stopwords
# ЗАГРУЗКА ДАННЫХ

df = pd.read_json("hf://datasets/blinoff/kinopoisk/kinopoisk.jsonl", lines=True)
print(f"Всего записей: {len(df)}")
# Загрузка стоп-слов для русского языка
nltk.download('stopwords')
russian_stopwords = set(stopwords.words('russian'))
# ФУНКЦИЯ ОЧИСТКИ РУССКОГО ТЕКСТА
def clean_russian_text(text, remove_stopwords=True, min_word_length=3):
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

    # 2. Приведение к нижнему регистру
    text = text.lower()

    # 3. Замена ё на е
    text = text.replace('ё', 'е')

    # 4. Удаление всего, кроме русских букв и базовых знаков препинания
    # (если хотите сохранить знаки препинания для анализа тональности,
    # можно добавить !?. в разрешенные символы)
    text = re.sub(r'[^а-я\s]', ' ', text)

    # 5. Удаление лишних пробелов
    text = re.sub(r'\s+', ' ', text).strip()

    # 6. Токенизация и фильтрация
    tokens = text.split()

    # Удаление стоп-слов (опционально)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in russian_stopwords]

    # Удаление слишком коротких слов
    tokens = [t for t in tokens if len(t) >= min_word_length]

    return ' '.join(tokens)
# ПРИМЕНЕНИЕ ОЧИСТКИ

df['clean_content'] = df['content'].apply(clean_russian_text)

# Проверка результата
print("\nПример очистки:")
print(f"Оригинал: {df['content'].iloc[0][:200]}...")
print(f"Очищенный: {df['clean_content'].iloc[0][:200]}...")
# ПОДГОТОВКА ДАННЫХ ДЛЯ БИНАРНОЙ КЛАССИФИКАЦИИ
df_binary = df[df['grade3'].isin(['Good', 'Bad'])].copy()
df_binary['sentiment'] = (df_binary['grade3'] == 'Good').astype(int)

print(f"\nРаспределение по классам:")
print(df_binary['sentiment'].value_counts())
# РАЗДЕЛЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ
x_train, x_test, y_train, y_test = train_test_split(
    df_binary['clean_content'].values,
    df_binary['sentiment'].values,
    test_size=0.2,
    random_state=42,
    stratify=df_binary['sentiment'].values  # сохраняем пропорции классов
)

print(f"\nРазмер обучающей выборки: {len(x_train)}")
print(f"Размер тестовой выборки: {len(x_test)}")
# СОЗДАНИЕ ТОКЕНИЗАТОРА
max_words = 10000  # максимальный размер словаря
max_len = 200      # максимальная длина отзыва
tokenizer = Tokenizer(
    num_words=max_words,
    oov_token="<OOV>",
    filters='',  # ничего не фильтруем, текст уже чистый
    lower=False,  # уже привели к нижнему регистру
    split=' ',
    char_level=False
)
# char_level=False (значение по умолчанию) - токенизация на уровне слов. Текст разбивается по пробелам, и каждый токен - это целое слово.
# char_level=True - токенизация на уровне символов. Каждый отдельный символ становится отдельным токеном.

print("\nОбучение токенизатора...")
tokenizer.fit_on_texts(x_train)
with open('src/models/tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print(f"Размер словаря до ограничения: {len(tokenizer.word_index)}")
print(f"Используем топ-{max_words} слов")
# ПРЕОБРАЗОВАНИЕ ТЕКСТОВ В ПОСЛЕДОВАТЕЛЬНОСТИ
x_train_seq = tokenizer.texts_to_sequences(x_train)
x_test_seq = tokenizer.texts_to_sequences(x_test)

# Проверка длин отзывов
train_lengths = [len(seq) for seq in x_train_seq]
print(f"\nСтатистика длин отзывов:")
print(f"Средняя длина: {np.mean(train_lengths):.1f}")
print(f"Медианная длина: {np.median(train_lengths):.1f}")
print(f"Максимальная длина: {np.max(train_lengths)}")
print(f"Доля отзывов длиннее {max_len}: {sum(l > max_len for l in train_lengths) / len(train_lengths):.2%}")
# ПАДДИНГ (ВЫРАВНИВАНИЕ ДЛИНЫ)
x_train_pad = pad_sequences(x_train_seq, maxlen=max_len, padding='post', truncating='post')
x_test_pad = pad_sequences(x_test_seq, maxlen=max_len, padding='post', truncating='post')

print(f"\nФорма обучающих данных: {x_train_pad.shape}")
print(f"Форма тестовых данных: {x_test_pad.shape}")
# СОЗДАНИЕ МОДЕЛИ
model = Sequential()
model.add(Embedding(max_words, 2, input_length=max_len))
model.add(Dropout(0.25))
model.add(Flatten())
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['acc'])

print("\n" + "="*50)
print("Архитектура модели:")
print("="*50)
model.summary()
# ОБУЧЕНИЕ
history = model.fit(x_train_pad, y_train,
                    epochs=15,
                    batch_size=128,
                    validation_split=0.1,
                    verbose=1)

model.save('src/models/nlp_model.keras')
print("Модель сохранена как 'nlp_model.keras'")

# ОЦЕНКА
scores = model.evaluate(x_test_pad, y_test, verbose=1)
print(f"\nТочность на тестовых данных: {scores[1]:.4f}")





# АНАЛИЗ ЭМБЕДДИНГОВ
embedding_matrix = model.layers[0].get_weights()[0]
print(f"\nФорма матрицы эмбеддингов: {embedding_matrix.shape}")

# Создаем реверсивный словарь
reverse_word_index = {v: k for k, v in tokenizer.word_index.items()}

# Проверяем эмбеддинги для эмоционально окрашенных слов
emotion_words = ['хороший', 'отличный', 'прекрасный', 'шедевр', 'восторг',
                 'плохой', 'ужасный', 'скучный', 'провал', 'разочарование',]

print("\nЭмбеддинги для эмоционально окрашенных слов:")
print("-" * 60)
print(f"{'Слово':<15} {'Измерение 1':>12} {'Измерение 2':>12}")
print("-" * 60)

available_vectors = []
available_words_list = []

for word in emotion_words:
    if word in tokenizer.word_index:
        word_num = tokenizer.word_index[word]
        if word_num < max_words:
            vec = embedding_matrix[word_num]
            print(f"{word:<15} {vec[0]:12.4f} {vec[1]:12.4f}")
            available_vectors.append(vec)
            available_words_list.append(word)
        else:
            print(f"{word:<15} {'не в словаре':>25}")
    else:
        print(f"{word:<15} {'не в словаре':>25}")


# ФУНКЦИЯ ДЛЯ ПРЕДСКАЗАНИЯ НОВЫХ ОТЗЫВОВ
def predict_review(text, model, tokenizer, max_len=200):
    """
    Предсказание тональности нового отзыва
    """
    # Очистка текста
    cleaned = clean_russian_text(text)

    # Преобразование в последовательность
    seq = tokenizer.texts_to_sequences([cleaned])

    # Паддинг
    padded = pad_sequences(seq, maxlen=max_len, padding='post')

    # Предсказание
    prob = model.predict(padded, verbose=0)[0][0]

    if prob > 0.5:
        sentiment = "положительный 👍"
        confidence = prob
    else:
        sentiment = "отрицательный 👎"
        confidence = 1 - prob

    print(f"Отзыв: {text[:150]}...")
    print(f"Тональность: {sentiment} (уверенность: {confidence:.3f})")
    return prob
# ТЕСТИРОВАНИЕ НА ПРИМЕРАХ
print("\n" + "="*60)
print("ТЕСТИРОВАНИЕ НА НОВЫХ ОТЗЫВАХ")
print("="*60)

test_reviews = [
    "Этот фильм просто великолепен! Отличная игра актеров и захватывающий сюжет. Обязательно посмотрите!",
    "Ужасный фильм, потраченное время зря. Скучно, предсказуемо и совершенно неинтересно.",
    "Неплохо, но могло быть и лучше. Есть интересные моменты, но в целом посредственно.",
    "Шедевр! Лучший фильм, который я видел за последние годы. Актерская игра на высоте.",
    "Полный провал. Слабый сценарий, ужасная режиссура и никакой динамики."
]

for i, review in enumerate(test_reviews, 1):
    print(f"\nПример {i}:")
    predict_review(review, model, tokenizer)
    print("-" * 60)