# NLP-Kinopoisk - Оценка тональности отзывов
[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-red)]()
<br>
[![FastAPI](https://img.shields.io/badge/FastAPI-0.119%2B-green)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

## Краткое описание
NLP-Kinopoisk — это высокопроизводительное веб-приложение для оценки тональности отзывов на основе полносвязной модели.

## Особенности
- **Датасет [blinoff's kinopoisk](https://huggingface.co/datasets/blinoff/kinopoisk)**

## Установка
> Для работы приложения требуется Python 3.12
- Клонируйте репозиторий в вашу среду разработки:
	```
	git clone https://github.com/Arthicsu/ArthicsuNLP.git
	```
- Установите все необходимые модули и библиотеки:
	```
	pip install -r requirements.txt
	```
- Скачайте последнюю версию SSD модели. Выше ссылка в разделе **Особенности**

- Запустите приложение:
	```
	uvicorn src.main:app --reload
	```

## Использование
1. Перейдите по адресу `http://localhost:8000`.
2. Напишите отзыв и нажмите "Проверить тональность".

## Лицензия
- Этот проект распространяется под лицензией MIT.