import logging
import random
import time
from typing import Any

import numpy as np
import onnx
import pandas as pd
import torch
from onnxsim import simplify
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from train import MobileFaceNet

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
# Configure logger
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

# Device setup
if torch.cuda.is_available():
    logger.info(f"CUDA is available. Found {torch.cuda.device_count()} devices.")
    for i in range(torch.cuda.device_count()):
        logger.info(f"Device {i}: {torch.cuda.get_device_name(i)}")
    device = torch.device("cuda:0")
else:
    logger.info("CUDA is not available. Using CPU.")
    device = torch.device("cpu")


def get_submission_batch(test_csv_path: str, batch_size: int = 64) -> torch.Tensor:
    """Загружает данные из файла test.csv, используя те же преобразования (transform),
    что и для сабмита, и возвращает батч изображений (тензор размера (batch_size, 3, 224, 224)).
    """
    df_test = pd.read_csv(test_csv_path)

    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
            self.df = df
            self.transform = transform

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            row = self.df.iloc[idx]
            img_path = row["path"]
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return {"image": image}

    dataset = SimpleDataset(df_test, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batch = next(iter(dataloader))
    return batch["image"]  # Тензор размера (batch_size, 3, 224, 224)

def export_trained_model_to_onnx(checkpoint_path: str, num_classes: int, onnx_file: str, batch_size: int = 64) -> None:
    """Загружает обученную модель из чекпоинта, экспортирует её в формат ONNX с dummy-входом размера (batch_size, 3, 224, 224).

    Предполагается, что класс MobileFaceNet, переменная device и logger уже определены.
    """
    model = MobileFaceNet(embedding_size=128, num_classes=num_classes).to(device)
    state_dict = torch.load(checkpoint_path)
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(batch_size, 3, 224, 224, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=20
    )
    logger.info(f"Model exported to ONNX format at: {onnx_file}")

def test_onnx_model_speed_and_compare(
    onnx_file: str,
    pytorch_model: nn.Module,
    test_input_or_csv: torch.Tensor | str,
    batch_size: int = 64
) -> None:
    """Загружает экспортированную ONNX модель, измеряет её скорость инференса (с учетом переноса данных на GPU)
    и сравнивает её выходы с результатами обученной PyTorch модели.

    Если test_input_or_csv является строкой, данные загружаются из файла (submission);
    если передан тензор – он используется напрямую.

    Функция:
      - Использует onnxruntime с оптимизацией графа (GraphOptimizationLevel.ORT_ENABLE_ALL).
      - Измеряет среднее время инференса за несколько итераций, вычисляет FPS.
      - Измеряет также нативную скорость инференса PyTorch модели (с копированием данных на GPU).
      - Сравнивает выходы ONNX модели с PyTorch моделью (среднюю абсолютную разницу).
    """
    try:
        import onnxruntime as ort
    except ImportError:
        logger.error("onnxruntime not installed. Cannot test ONNX model speed.")
        return

    # Определяем входные данные
    if isinstance(test_input_or_csv, str):
        # Это путь к CSV файлу с данными для сабмита
        test_input = get_submission_batch(test_input_or_csv, batch_size)
    else:
        # Уже готовый тензор
        test_input = test_input_or_csv

    logger.info(f"Input test data shape: {test_input.shape}")

    # Настраиваем ONNX Runtime сессию
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]

    # Инициализируем сессию ONNXRuntime для ONNX модели
    ort_session = ort.InferenceSession(onnx_file, sess_options, providers=providers)
    input_name = ort_session.get_inputs()[0].name

    # Подготовка входных данных
    numpy_input = test_input.cpu().numpy()

    # Тестирование времени инференса ONNX модели
    logger.info("Testing ONNX model inference speed...")
    num_iterations = 100
    total_time = 0

    # Разминка
    for _ in range(10):
        _ = ort_session.run(None, {input_name: numpy_input})

    # Измерение времени
    for _ in range(num_iterations):
        start_time = time.perf_counter()
        ort_outputs = ort_session.run(None, {input_name: numpy_input})
        end_time = time.perf_counter()
        total_time += (end_time - start_time)

    avg_time_onnx = total_time / num_iterations
    fps = 1.0 / avg_time_onnx * batch_size

    logger.info(f"ONNX Model - Average Inference Time: {avg_time_onnx*1000:.2f} ms, FPS: {fps:.2f}")

    # Тестирование времени инференса PyTorch модели
    logger.info("Testing PyTorch model inference speed...")
    pytorch_model.eval()
    pytorch_total_time = 0

    # Разминка
    with torch.no_grad():
        for _ in range(10):
            _ = pytorch_model(test_input.to(device))

    # Измерение времени
    with torch.no_grad():
        for _ in range(num_iterations):
            start_time = time.perf_counter()
            pytorch_output = pytorch_model(test_input.to(device))
            torch.cuda.synchronize()  # Ожидание завершения всех операций на GPU
            end_time = time.perf_counter()
            pytorch_total_time += (end_time - start_time)

    avg_time_pytorch = pytorch_total_time / num_iterations
    fps_pytorch = 1.0 / avg_time_pytorch * batch_size

    logger.info(f"PyTorch Model - Average Inference Time: {avg_time_pytorch*1000:.2f} ms, FPS: {fps_pytorch:.2f}")

    # Сравнение выходов ONNX и PyTorch моделей
    pytorch_output = pytorch_output.cpu().numpy()
    onnx_output = ort_outputs[0]

    # Расчет средней абсолютной разницы
    abs_diff = np.abs(pytorch_output - onnx_output).mean()
    logger.info(f"Average absolute difference between ONNX and PyTorch outputs: {abs_diff}")

    # Константы для порогов скорости
    FPS_THRESHOLD_GOOD = 250
    FPS_THRESHOLD_EXCELLENT = 5000

    # Подсчет бонусных баллов за скорость для ONNX модели
    points = 0
    if fps >= FPS_THRESHOLD_GOOD:
        points += 5
    if fps >= FPS_THRESHOLD_EXCELLENT:
        points += 5
    logger.info(f"Score points for ONNX speed thresholds: {points}")

def simplify_onnx_model(input_onnx_path: str, output_onnx_path: str) -> None:
    """Упрощает ONNX модель с помощью onnxsim для ускорения инференса.

    Args:
        input_onnx_path: Путь к исходной ONNX модели.
        output_onnx_path: Путь для сохранения упрощенной модели.
    """
    logger.info(f"Simplifying ONNX model: {input_onnx_path}")

    # Загрузка ONNX модели
    onnx_model = onnx.load(input_onnx_path)

    # Упрощение модели
    model_simp, check = simplify(onnx_model)

    # Проверка корректности упрощенной модели
    if not check:
        logger.warning("Упрощенная ONNX модель не прошла проверку")

    # Сохранение упрощенной модели
    onnx.save(model_simp, output_onnx_path)

    logger.info(f"Simplified model saved to: {output_onnx_path}")
    logger.info("You can use test_onnx_model_speed_and_compare() to verify the accuracy and performance of the simplified model.")
