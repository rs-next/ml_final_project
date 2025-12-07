"""
유틸리티 함수들 - 메트릭, 로깅, 시각화 등
"""
import torch
import numpy as np
from typing import Dict, List, Tuple
import json
import os
from datetime import datetime
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    preds: np.ndarray, labels: np.ndarray, label_names: List[str] = None
) -> Dict[str, float]:
    """
    분류 메트릭 계산

    Args:
        preds: 예측 레이블 배열
        labels: 정답 레이블 배열
        label_names: 레이블 이름 리스트

    Returns:
        메트릭 딕셔너리
    """
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_micro": f1_score(labels, preds, average="micro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
        "precision_macro": precision_score(labels, preds, average="macro"),
        "recall_macro": recall_score(labels, preds, average="macro"),
    }

    return metrics


def get_classification_report(
    preds: np.ndarray, labels: np.ndarray, label_names: List[str]
) -> str:
    """sklearn classification report 생성"""
    return classification_report(labels, preds, target_names=label_names)


def get_confusion_matrix(preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Confusion matrix 생성"""
    return confusion_matrix(labels, preds)


class AverageMeter:
    """평균값 추적"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping 구현"""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
        verbose: bool = True,
    ):
        """
        Args:
            patience: 개선 없이 기다릴 에폭 수
            min_delta: 개선으로 인정할 최소 변화량
            mode: 'max' (높을수록 좋음) 또는 'min' (낮을수록 좋음)
            verbose: 로그 출력 여부
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    filepath: str,
    **kwargs,
):
    """체크포인트 저장"""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        **kwargs,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: torch.device = None,
) -> Tuple[torch.nn.Module, torch.optim.Optimizer, int, Dict]:
    """체크포인트 로드"""
    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    metrics = checkpoint.get("metrics", {})

    print(f"Checkpoint loaded: {filepath} (epoch {epoch})")
    return model, optimizer, epoch, metrics


def save_experiment_config(config: Dict, save_dir: str):
    """실험 설정 저장"""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, "config.json")

    # datetime 객체 처리
    config_copy = {}
    for k, v in config.items():
        if isinstance(v, datetime):
            config_copy[k] = v.isoformat()
        else:
            config_copy[k] = v

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config_copy, f, indent=2, ensure_ascii=False)

    print(f"Config saved: {filepath}")


def save_training_history(history: Dict[str, List], save_dir: str):
    """학습 히스토리 저장"""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, "training_history.json")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training history saved: {filepath}")


def set_seed(seed: int = 42):
    """재현성을 위한 시드 설정"""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> int:
    """학습 가능한 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """사용 가능한 디바이스 반환"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device
