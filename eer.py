import csv
import sys

import numpy as np
from sklearn.metrics import roc_curve


def compute_eer(y_true: list[int], y_score: list[float]) -> float:
    """Вычисление Equal Error Rate (EER).

    Args:
        y_true: Список истинных меток (0 или 1)
        y_score: Список предсказанных вероятностей или сходств

    Returns:
        Значение Equal Error Rate (EER)
    """
    fpr, tpr, threshold = roc_curve(y_true, y_score)

    # заменяем np.inf на max + eps
    eps = 1e-3
    threshold[0] = max(threshold[1:]) + eps

    fnr = 1 - tpr
    eer_index = np.nanargmin(np.absolute(fnr - fpr))
    return fnr[eer_index]


def main(private_test_url: str, private_prediction_url: str) -> float:
    """Основная функция для подсчета метрики EER на тестовых данных.

    Args:
        private_test_url: Путь к файлу с истинными метками
        private_prediction_url: Путь к файлу с предсказаниями

    Returns:
        Значение метрики Equal Error Rate (EER)
    """
    gt_label_column = "label"
    sub_sim_column = "similarity"

    # Загружаем true labels из файла private_test.csv
    # Пример строки: <path>,<pair_id>,<gt_label>,<is_same>
    # где <gt_label> это 0 или 1. 1 means both images in the pair are same person
    with open(private_test_url) as f:
        reader = csv.DictReader(f)
        gt_dict = {row["pair_id"]: int(row[gt_label_column]) for row in reader}

    # Загружаем предсказания из файла. Формат: <pair_id>,<similarity>
    # где <similarity> это мера сходства
    with open(private_prediction_url) as f:
        reader = csv.DictReader(f)
        pred_dict = {row["pair_id"]: float(row[sub_sim_column]) for row in reader}

    gt_pairs_set = set(gt_dict.keys())
    pred_pairs_set = set(pred_dict.keys())
    eval_pairs = gt_pairs_set.intersection(pred_pairs_set)

    # Собираем ground truth и предсказания
    y_true = []
    y_score = []
    for pair_id in eval_pairs:
        y_true.append(gt_dict[pair_id])
        y_score.append(pred_dict[pair_id])

    eer = compute_eer(y_true, y_score)
    return eer


if __name__ == "__main__":
    private_test_url = sys.argv[1]
    private_prediction_url = sys.argv[2]
    main(private_test_url, private_prediction_url)

