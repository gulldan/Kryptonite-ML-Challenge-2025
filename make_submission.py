import logging
import os
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train import MobileFaceNet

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
    np.random.seed(seed)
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

def create_submission(model_path: str, test_csv_path: str = "test.csv") -> None:
    model = MobileFaceNet(embedding_size=128, num_classes=10000).to(device)
    checkpoint = torch.load(model_path)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    df_test = pd.read_csv(test_csv_path)

    class SimpleDataset(Dataset):
        def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
            self.df = df
            self.transform = transform

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int) -> dict[str, Any]:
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
    if not os.path.exists("data"):
        os.makedirs("data")
    sub_df.to_csv("submission.csv", index=False)
