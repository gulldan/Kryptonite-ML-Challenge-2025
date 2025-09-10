#!/bin/bash

# Проверяем, передан ли путь к данным
if [ -z "$1" ]; then
  DATA_PATH="$(pwd)/data"
  echo "Путь к данным не указан, используем по умолчанию: $DATA_PATH"
else
  DATA_PATH="$1"
  echo "Используем указанный путь к данным: $DATA_PATH"
fi

# Собираем образ для обучения
echo "Собираем Docker образ для обучения..."
docker build -t face-recognition-train -f Dockerfile.train .

# Запускаем контейнер с монтированием директории данных и выходной директории
echo "Запускаем контейнер для обучения..."
docker run --gpus all -it --rm \
  -v "$DATA_PATH:/app/data" \
  -v "$(pwd)/checkpoints:/app/checkpoints" \
  face-recognition-train \
  --data_dir=/app/data \
  $2

echo "Обучение завершено. Модель сохранена в директории checkpoints." 