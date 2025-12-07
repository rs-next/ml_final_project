"""
학습 및 평가 루프
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import numpy as np

from .utils import AverageMeter, compute_metrics


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scheduler: Optional[_LRScheduler] = None,
    max_grad_norm: float = 1.0,
) -> Tuple[float, float]:
    """
    1 에폭 학습

    Args:
        model: 모델
        train_loader: 학습 데이터로더
        optimizer: 옵티마이저
        criterion: 손실 함수
        device: 디바이스
        scheduler: 학습률 스케줄러 (step-level)
        max_grad_norm: gradient clipping 임계값

    Returns:
        (평균 손실, 정확도)
    """
    model.train()

    loss_meter = AverageMeter()
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        # Forward
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        # Backward
        loss.backward()

        # Gradient clipping
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        # Metrics
        loss_meter.update(loss.item(), input_ids.size(0))
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}", "acc": f"{correct/total:.4f}"})

    accuracy = correct / total
    return loss_meter.avg, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """
    모델 평가

    Args:
        model: 모델
        val_loader: 검증 데이터로더
        criterion: 손실 함수
        device: 디바이스

    Returns:
        (평균 손실, 메트릭 딕셔너리, 예측 배열, 정답 배열)
    """
    model.eval()

    loss_meter = AverageMeter()
    all_preds = []
    all_labels = []

    pbar = tqdm(val_loader, desc="Evaluating", leave=False)
    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        loss_meter.update(loss.item(), input_ids.size(0))
        preds = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    preds_array = np.array(all_preds)
    labels_array = np.array(all_labels)

    metrics = compute_metrics(preds_array, labels_array)
    metrics["loss"] = loss_meter.avg

    return loss_meter.avg, metrics, preds_array, labels_array


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_epochs: int = 10,
    scheduler: Optional[_LRScheduler] = None,
    early_stopping=None,
    checkpoint_dir: str = None,
    max_grad_norm: float = 1.0,
) -> Dict[str, List]:
    """
    전체 학습 루프

    Args:
        model: 모델
        train_loader: 학습 데이터로더
        val_loader: 검증 데이터로더
        optimizer: 옵티마이저
        criterion: 손실 함수
        device: 디바이스
        num_epochs: 에폭 수
        scheduler: 학습률 스케줄러 (epoch-level)
        early_stopping: EarlyStopping 인스턴스
        checkpoint_dir: 체크포인트 저장 디렉토리
        max_grad_norm: gradient clipping 임계값

    Returns:
        학습 히스토리 딕셔너리
    """
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "learning_rate": [],
    }

    best_f1 = 0.0
    best_epoch = 0

    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*50}")

        # 현재 학습률
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Learning rate: {current_lr:.6f}")

        # Training
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, max_grad_norm=max_grad_norm
        )
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # Validation
        val_loss, val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, Val F1: {val_metrics['f1_macro']:.4f}")

        # History 업데이트
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_macro"])
        history["learning_rate"].append(current_lr)

        # Scheduler step (epoch-level)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["f1_macro"])
            else:
                scheduler.step()

        # Best model 저장
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            print(f"New best F1! {best_f1:.4f}")

            if checkpoint_dir:
                import os
                from .utils import save_checkpoint

                os.makedirs(checkpoint_dir, exist_ok=True)
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    val_metrics,
                    os.path.join(checkpoint_dir, "best_model.pt"),
                )

        # Early stopping
        if early_stopping is not None:
            if early_stopping(val_metrics["f1_macro"]):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break

    print(f"\nTraining completed!")
    print(f"Best F1: {best_f1:.4f} at epoch {best_epoch}")

    return history
