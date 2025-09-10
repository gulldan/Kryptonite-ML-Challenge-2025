import argparse
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as torch_func
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Настройка логгера
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

def fix_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

fix_seed()

# Определение устройства
if torch.cuda.is_available():
    logger.info(f"CUDA is available. Found {torch.cuda.device_count()} devices.")
    for i in range(torch.cuda.device_count()):
        logger.info(f"Device {i}: {torch.cuda.get_device_name(i)}")
    device = torch.device("cuda:0")
    ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
else:
    logger.info("CUDA is not available. Using CPU.")
    device = torch.device("cpu")
    ort_providers = ["CPUExecutionProvider"]

# Трансформации изображений, идентичные тем, что используются при тренировке
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class SimpleDataset(Dataset):
    """Датасет для загрузки и обработки тестовых изображений."""
    def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
        """Инициализация датасета.

        Args:
            df: DataFrame с путями к изображениям и метками
            transform: Преобразования изображений
        """
        self.df = df
        self.transform = transform

    def __len__(self) -> int:
        """Возвращает количество элементов в датасете."""
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Возвращает элемент датасета по индексу.

        Args:
            idx: Индекс элемента

        Returns:
            Словарь с изображением и меткой
        """
        row = self.df.iloc[idx]
        img_path = row["path"]
        label = row["label"]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {"image": image, "label": label}

def predict(onnx_model_path: str, test_csv_path: str = "test.csv", output_file: str = "submission.csv") -> None:
    """Функция для создания предсказаний с использованием ONNX модели.

    Args:
        onnx_model_path: Путь к ONNX модели
        test_csv_path: Путь к CSV файлу с тестовыми данными
        output_file: Путь для сохранения результатов
    """
    logger.info(f"Loading ONNX model from: {onnx_model_path}")

    # Настройка ONNX Runtime сессии
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Создание сессии
    ort_session = ort.InferenceSession(
        onnx_model_path,
        sess_options=session_options,
        providers=ort_providers
    )
    input_name = ort_session.get_inputs()[0].name

    # Загрузка тестовых данных
    logger.info(f"Loading test data from: {test_csv_path}")
    df_test = pd.read_csv(test_csv_path)
    test_dataset = SimpleDataset(df_test, transform=transform)

    # Выбираем оптимальный размер батча в зависимости от доступной памяти
    batch_size = 64 if device.type == "cuda" else 32
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4 if device.type == "cuda" else 2
    )

    logger.info("Starting inference...")
    all_embeddings = []
    all_labels = []

    # Проходим по всем батчам
    for batch in test_loader:
        images = batch["image"].numpy()  # Преобразуем в numpy для ONNX Runtime
        labels = batch["label"]

        # Выполняем inference с ONNX моделью
        outputs = ort_session.run(None, {input_name: images})
        embeddings = outputs[0]

        # Сохраняем результаты
        all_embeddings.append(embeddings)
        all_labels.extend(labels.numpy())

    # Объединяем все полученные эмбеддинги
    all_embeddings_array = np.vstack(all_embeddings)
    logger.info(f"Generated embeddings shape: {all_embeddings_array.shape}")

    # Преобразуем в тензор для использования PyTorch функций
    all_embeddings_tensor = torch.tensor(all_embeddings_array)

    # Разделяем на пары и вычисляем сходство
    e1 = all_embeddings_tensor[::2]
    e2 = all_embeddings_tensor[1::2]
    sim_scores = torch_func.cosine_similarity(e1, e2).numpy()

    # Формируем submission файл
    pair_ids = df_test["label"].apply(lambda x: f"{x:08d}").to_list()[::2]
    sub_df = pd.DataFrame({"pair_id": pair_ids, "similarity": sim_scores})

    # Сохраняем результаты
    output_path = Path(output_file)
    if output_path.parent and not output_path.parent.exists():
        output_path.parent.mkdir(parents=True)

    sub_df.to_csv(output_file, index=False)
    logger.info(f"Results saved to: {output_file}")

    # Выводим статистику для контроля
    logger.info("Similarity statistics:")
    logger.info(f"  Min: {sim_scores.min():.4f}")
    logger.info(f"  Max: {sim_scores.max():.4f}")
    logger.info(f"  Mean: {sim_scores.mean():.4f}")
    logger.info(f"  Std: {sim_scores.std():.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Предсказания с использованием ONNX модели")
    parser.add_argument("--model", type=str, default="checkpoints/trained_model.onnx",
                        help="Путь к файлу ONNX модели")
    parser.add_argument("--test_path", type=str, default="test.csv",
                        help="Путь к CSV файлу с тестовыми данными")
    parser.add_argument("--output", type=str, default="submission.csv",
                        help="Путь для сохранения результатов")

    args = parser.parse_args()
    predict(args.model, args.test_path, args.output)
