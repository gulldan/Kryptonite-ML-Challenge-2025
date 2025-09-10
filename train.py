import logging
import math
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn.functional as F
from onnxsim import simplify
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import models, transforms
from tqdm import tqdm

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

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class FaceDataset(Dataset):
    """Датасет для загрузки и обработки изображений лиц."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
        """Инициализирует датасет.

        Args:
            df: DataFrame с данными об изображениях
            transform: Преобразования для применения к изображениям
        """
        self.df = df
        self.transform = transform
        self.label_to_indices = {}

        for idx, row in self.df.iterrows():
            label = row["label"]
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(int(idx))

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
        return {
            "image": image,
            "label": label
        }

class TripletBatchSampler(Sampler[list[int]]):
    """Сэмплер для формирования батчей с учетом триплетных ограничений."""

    def __init__(self, dataset: FaceDataset, n_classes: int, batch_size: int) -> None:
        """Инициализирует сэмплер.

        Args:
            dataset: Датасет с изображениями
            n_classes: Количество классов в батче
            batch_size: Размер батча
        """
        self.dataset = dataset
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.valid_labels = [label for label, indices in dataset.label_to_indices.items() if len(indices) >= 2]

        self.n_classes = min(self.n_classes, len(self.valid_labels))

    def __iter__(self) -> Iterator[list[int]]:
        """Возвращает итератор по индексам элементов батчей."""
        n_samples_per_class = self.batch_size // self.n_classes
        for _ in range(len(self)):
            batch_indices = []
            selected_classes = random.sample(self.valid_labels, self.n_classes)

            for label in selected_classes:
                indices = self.dataset.label_to_indices[label]
                if len(indices) < 2:
                    continue
                samples_for_class = []
                anchor_idx = random.choice(indices)
                positive_indices = [idx for idx in indices if idx != anchor_idx]
                positive_idx = random.choice(positive_indices)
                samples_for_class.extend([anchor_idx, positive_idx])
                negatives_needed = n_samples_per_class - 2

                if negatives_needed > 0:
                    other_classes = [c for c in self.valid_labels if c != label]
                    for _ in range(negatives_needed):
                        neg_class = random.choice(other_classes)
                        neg_idx = random.choice(self.dataset.label_to_indices[neg_class])
                        samples_for_class.append(neg_idx)

                batch_indices.extend(samples_for_class)

            yield batch_indices

    def __len__(self) -> int:
        """Возвращает количество батчей в датасете."""
        min_samples_per_class = min(len(idxs) for idxs in self.dataset.label_to_indices.values())
        return (min_samples_per_class // 2) * len(self.valid_labels) // self.batch_size

class AdaFaceLayer(nn.Module):
    """Слой AdaFace для улучшенной дискриминации лиц."""

    def __init__(self, in_features: int, out_features: int, s: float = 64.0, margin: float = 0.5) -> None:
        """Инициализирует слой AdaFace.

        Args:
            in_features: Размерность входных признаков
            out_features: Размерность выходных признаков (число классов)
            s: Масштабирующий фактор
            margin: Отступ между классами
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.margin = margin
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Прямой проход через слой AdaFace.

        Args:
            features: Признаки изображений
            labels: Метки классов

        Returns:
            Выходные логиты
        """
        cosine = F.linear(F.normalize(features), F.normalize(self.weight))
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        norms = features.norm(dim=1, keepdim=True)
        adaptive_margin = self.margin * (1 + 0.1 * (norms - 1))
        cos_m = torch.cos(adaptive_margin)
        sin_m = torch.sin(adaptive_margin)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * cos_m - sine * sin_m
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        return output * self.s

class ArcFaceLayer(nn.Module):
    """Слой ArcFace для улучшенной дискриминации лиц."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        s: float = 30.0,
        m: float = 0.5,
        easy_margin: bool = False
    ) -> None:
        """Инициализирует слой ArcFace.

        Args:
            in_features: Размерность входных признаков
            out_features: Размерность выходных признаков (число классов)
            s: Масштабирующий фактор
            m: Отступ между классами
            easy_margin: Использовать ли упрощенный margin
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Прямой проход через слой ArcFace.

        Args:
            features: Признаки изображений
            labels: Метки классов

        Returns:
            Выходные логиты
        """
        cosine = F.linear(F.normalize(features), F.normalize(self.weight))
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * self.cos_m - sine * self.sin_m
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        if not self.easy_margin:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        else:
            phi = torch.where(cosine > 0, phi, cosine)
        output = one_hot * phi + ((1.0 - one_hot) * cosine)
        return output * self.s

class MobileFaceNet(nn.Module):
    """Архитектура модели MobileFaceNet для распознавания лиц."""

    def __init__(self, embedding_size: int = 128, num_classes: int = 1000) -> None:
        """Инициализирует модель MobileFaceNet.

        Args:
            embedding_size: Размерность эмбеддингов
            num_classes: Количество классов
        """
        super().__init__()
        backbone = models.mobilenet_v3_small(weights="DEFAULT").features
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        in_features = 576  # MobileNetV3_small последний слой имеет 576 каналов
        self.embedding = nn.Linear(in_features, embedding_size)
        # Используем AdaFace для классификации
        self.adaface = AdaFaceLayer(embedding_size, num_classes, s=64.0, margin=0.5)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor | None = None,
        return_feature_map: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Прямой проход через модель.

        Args:
            x: Входные изображения
            labels: Метки классов (если None, возвращаются только эмбеддинги)
            return_feature_map: Возвращать ли карту признаков

        Returns:
            Эмбеддинги или кортеж из эмбеддингов и логитов (и опционально карты признаков)
        """
        feature_map = self.backbone(x)  # shape: (batch, 576, H, W)
        pooled = self.pool(feature_map)
        pooled = pooled.view(pooled.size(0), -1)
        embeddings = self.embedding(pooled)
        if labels is None:
            return embeddings
        logits = self.adaface(embeddings, labels)
        if return_feature_map:
            return embeddings, logits, feature_map
        return embeddings, logits

class TripletLoss(nn.Module):
    """Функция потерь Triplet Loss для создания различимых эмбеддингов."""

    def __init__(self, margin: float = 0.3) -> None:
        """Инициализирует функцию потерь TripletLoss.

        Args:
            margin: Отступ между положительными и отрицательными парами
        """
        super().__init__()
        self.margin = margin

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        """Вычисляет значение функции потерь.

        Args:
            anchor: Якорный образец
            positive: Положительный образец (того же класса, что и якорь)
            negative: Отрицательный образец (другого класса)

        Returns:
            Значение функции потерь
        """
        distance_positive = (anchor - positive).pow(2).sum(1)
        distance_negative = (anchor - negative).pow(2).sum(1)
        losses = F.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

def train(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int = 10,
    checkpoint_dir: str = "checkpoints",
    symmetry_loss_weight: float = 0.1,  # вес симметричной функции потерь
    p_split: float = 0.3               # вероятность разбиения изображения
) -> None:
    """Обучает модель на данных из dataloader.

    Args:
        model: Модель для обучения
        dataloader: DataLoader с данными
        optimizer: Оптимизатор
        epochs: Количество эпох обучения
        checkpoint_dir: Директория для сохранения чекпойнтов
        symmetry_loss_weight: Вес симметричной функции потерь
        p_split: Вероятность разбиения изображения
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        checkpoint_path.mkdir(parents=True)

    criterion = nn.CrossEntropyLoss()
    triplet_criterion = TripletLoss(margin=0.3)

    best_loss = float("inf")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            batch_size, channels, height, width = images.shape

            rand_vals = torch.rand(batch_size, device=device)
            split_mask = rand_vals < p_split
            non_split_mask = ~split_mask

            loss_sum = 0.0
            total_samples = 0

            # Обработка полных изображений (без split)
            if non_split_mask.sum() > 0:
                images_full = images[non_split_mask]
                labels_full = labels[non_split_mask]
                _, logits_full = model(images_full, labels_full)
                loss_full = criterion(logits_full, labels_full)
                n_full = images_full.size(0)
                loss_sum += loss_full * n_full
                total_samples += n_full

            # Обработка split изображений
            if split_mask.sum() > 0:
                images_split = images[split_mask]
                labels_split = labels[split_mask]
                n_split = images_split.size(0)
                # Разбиваем изображение вертикально
                left_images = images_split[:, :, :, :width//2]
                right_images = images_split[:, :, :, width//2:]
                left_images_padded = F.pad(left_images, (0, width - left_images.size(3)), "constant", 0)
                right_images_padded = F.pad(right_images, (width - right_images.size(3), 0), "constant", 0)

                emb_left, logits_left = model(left_images_padded, labels_split)
                emb_right, logits_right = model(right_images_padded, labels_split)
                loss_left = criterion(logits_left, labels_split)
                loss_right = criterion(logits_right, labels_split)
                loss_split = loss_left + loss_right
                total_samples += 2 * n_split
                loss_sum += loss_split * n_split

                # Симметричная потеря
                diff = emb_left - emb_right
                sq_dist = diff.pow(2).sum(dim=1)
                sym_loss = sq_dist.mean() / (2.0 * p_split)
            else:
                sym_loss = 0.0

            # Убедитесь, что все компоненты лосса - тензоры
            arcface_loss = criterion(logits_full, labels_full)
            triplet_loss = triplet_criterion(emb_left, emb_right, diff)
            symmetry_loss = sym_loss

            # Объединение лоссов через операции с тензорами
            total_loss = arcface_loss + triplet_loss + symmetry_loss_weight * symmetry_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            running_loss += total_loss.item()

        epoch_loss = running_loss / len(dataloader)
        logger.info(f"Epoch {epoch+1}/{epochs} Loss: {epoch_loss:.4f}")

        checkpoint_file = checkpoint_path / f"checkpoint_epoch_{epoch+1}.pth"
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": epoch_loss,
        }, checkpoint_file)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model_path = checkpoint_path / "best_model.pth"
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best model saved with loss: {best_loss:.4f}")

        # В цикле обучения:
        scheduler.step()

def create_submission(model_path: str, test_csv_path: str = "test.csv") -> None:
    """Создает файл с предсказаниями для соревнования.

    Args:
        model_path: Путь к файлу с моделью
        test_csv_path: Путь к CSV файлу с тестовыми данными
    """
    model = MobileFaceNet(embedding_size=128, num_classes=10000).to(device)
    checkpoint = torch.load(model_path)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    df_test = pd.read_csv(test_csv_path)

    class SimpleDataset(Dataset):
        """Датасет для тестовых данных."""

        def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
            """Инициализирует датасет.

            Args:
                df: DataFrame с данными
                transform: Преобразования для изображений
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

    test_dataset = SimpleDataset(df_test, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False, num_workers=34)

    all_embeddings: list[torch.Tensor] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels = batch["label"]
            embeddings = model(images)
            all_embeddings.append(embeddings.cpu())
            all_labels.extend(labels.numpy())

    all_embeddings_tensor = torch.cat(all_embeddings, dim=0)
    e1 = all_embeddings_tensor[::2]
    e2 = all_embeddings_tensor[1::2]
    sim_scores = F.cosine_similarity(e1, e2).numpy()
    pair_ids = df_test["label"].apply(lambda x: f"{x:08d}").to_list()[::2]
    sub_df = pd.DataFrame({"pair_id": pair_ids, "similarity": sim_scores})

    data_path = Path("data")
    if not data_path.exists():
        data_path.mkdir(parents=True)
    sub_df.to_csv("submission.csv", index=False)

def get_submission_batch(test_csv_path: str, batch_size: int = 64) -> torch.Tensor:
    """Загружает данные из файла test.csv, используя те же преобразования (transform),
    что и для сабмита, и возвращает батч изображений (тензор размера (batch_size, 3, 224, 224)).
    """
    df_test = pd.read_csv(test_csv_path)

    class SimpleDataset(torch.utils.data.Dataset):
        """Датасет для загрузки тестовых изображений."""

        def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
            """Инициализирует датасет.

            Args:
                df: DataFrame с данными
                transform: Преобразования для изображений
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
                Словарь с изображением
            """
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

    Args:
        checkpoint_path: Путь к чекпоинту модели
        num_classes: Количество классов
        onnx_file: Путь для сохранения ONNX модели
        batch_size: Размер батча для экспорта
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
        logger.error("onnxruntime не установлен. Пожалуйста, установите его для тестирования ONNX модели.")
        return

    test_input = get_submission_batch(test_input_or_csv, batch_size) if isinstance(test_input_or_csv, str) else test_input_or_csv

    logger.info(f"Input test data shape: {test_input.shape}")

    FPS_THRESHOLD_GOOD = 250
    FPS_THRESHOLD_EXCELLENT = 5000

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]

    ort_session = ort.InferenceSession(onnx_file, sess_options, providers=providers)
    input_name = ort_session.get_inputs()[0].name

    numpy_input = test_input.cpu().numpy()

    logger.info("Testing ONNX model inference speed...")
    num_iterations = 100
    total_time = 0

    for _ in range(10):
        _ = ort_session.run(None, {input_name: numpy_input})

    for _ in range(num_iterations):
        start_time = time.perf_counter()
        ort_outputs = ort_session.run(None, {input_name: numpy_input})
        end_time = time.perf_counter()
        total_time += (end_time - start_time)

    avg_time_onnx = total_time / num_iterations
    fps = 1.0 / avg_time_onnx * batch_size

    logger.info(f"ONNX Model - Average Inference Time: {avg_time_onnx*1000:.2f} ms, FPS: {fps:.2f}")

    logger.info("Testing PyTorch model inference speed...")
    pytorch_total_time = 0

    for _ in range(10):
        _ = pytorch_model(test_input.to(device))

    with torch.no_grad():
        for _ in range(num_iterations):
            start_time = time.perf_counter()
            pytorch_output = pytorch_model(test_input.to(device))
            torch.cuda.synchronize()
            end_time = time.perf_counter()
            pytorch_total_time += (end_time - start_time)

    avg_time_pytorch = pytorch_total_time / num_iterations
    fps_pytorch = 1.0 / avg_time_pytorch * batch_size

    logger.info(f"PyTorch Model - Average Inference Time: {avg_time_pytorch*1000:.2f} ms, FPS: {fps_pytorch:.2f}")

    pytorch_output = pytorch_output.cpu().numpy()
    onnx_output = ort_outputs[0]

    abs_diff = np.abs(pytorch_output - onnx_output).mean()
    logger.info(f"Average absolute difference between ONNX and PyTorch outputs: {abs_diff}")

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

    onnx_model = onnx.load(input_onnx_path)

    model_simp, check = simplify(onnx_model)

    if not check:
        logger.warning("Упрощенная ONNX модель не прошла проверку")

    onnx.save(model_simp, output_onnx_path)

    logger.info(f"Simplified model saved to: {output_onnx_path}")
    logger.info("You can use test_onnx_model_speed_and_compare() to verify the accuracy and performance of the simplified model.")

if __name__ == "__main__":
    checkpoint_path = "checkpoints/best_model.pth"
    test_csv_path = "test.csv"

    onnx_file = "checkpoints.trained_model.onnx"
    simplified_onnx_file = "model_simplified.onnx"

    batch_size = 64
    df_train = pd.read_csv(test_csv_path)

    dataset = FaceDataset(df_train, transform=transform)
    num_classes = len(dataset.label_to_indices)

    batch_sampler = TripletBatchSampler(dataset, n_classes=64, batch_size=64)
    dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=64,
        prefetch_factor=5,
        pin_memory=True,
        persistent_workers=True
    )

    model = MobileFaceNet(embedding_size=128, num_classes=num_classes).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)

    train(model, dataloader, optimizer, epochs=50, checkpoint_dir="checkpoints")
    create_submission(checkpoint_path)

    export_trained_model_to_onnx(checkpoint_path, num_classes, onnx_file, batch_size)
    simplify_onnx_model(onnx_file, simplified_onnx_file)

    test_input = torch.randn(batch_size, 3, 224, 224)

    trained_model = MobileFaceNet(embedding_size=128, num_classes=num_classes).to(device)
    trained_model.load_state_dict(torch.load(checkpoint_path))
    trained_model.eval()

    test_onnx_model_speed_and_compare(onnx_file, trained_model, test_input, batch_size)

    logger.info("Тестирование упрощенной ONNX модели:")
    test_onnx_model_speed_and_compare(simplified_onnx_file, trained_model, test_input, batch_size)
