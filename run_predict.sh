#!/bin/bash

# Проверяем, передан ли путь к данным
if [ -z "$1" ]; then
  DATA_PATH="$(pwd)/data"
  echo "Путь к данным не указан, используем по умолчанию: $DATA_PATH"
else
  DATA_PATH="$1"
  echo "Используем указанный путь к данным: $DATA_PATH"
fi

# Проверяем, передан ли путь к модели
if [ -z "$2" ]; then
  MODEL_PATH="checkpoints/trained_model.onnx"
  echo "Путь к модели не указан, используем по умолчанию: $MODEL_PATH"
else
  MODEL_PATH="$2"
  echo "Используем указанный путь к модели: $MODEL_PATH"
fi

# Проверка наличия CUDA
if command -v nvidia-smi &> /dev/null; then
  DOCKER_GPU_PARAM="--gpus all"
  echo "Используем GPU для инференса"
else
  DOCKER_GPU_PARAM=""
  echo "GPU не обнаружен, используем CPU для инференса"
fi

# Собираем образ для предсказаний
echo "Собираем Docker образ для инференса..."
docker build -t face-recognition-predict -f Dockerfile.predict .

# Запускаем контейнер с монтированием директории данных, модели и выходной директории
echo "Запускаем контейнер для инференса..."
docker run $DOCKER_GPU_PARAM -it --rm \
  -v "$DATA_PATH:/app/data" \
  -v "$(pwd)/$(dirname $MODEL_PATH):/app/$(dirname $MODEL_PATH)" \
  -v "$(pwd)/results:/app/results" \
  face-recognition-predict \
  --model="/app/$MODEL_PATH" \
  --test_path="/app/data/test.csv" \
  --output="/app/results/submission.csv" \
  $3

echo "Инференс завершен. Результаты сохранены в директории results." 