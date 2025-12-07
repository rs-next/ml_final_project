"""
KLUE-TC 텍스트 분류 메인 실행 스크립트
"""
import os
import sys
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR

# 프로젝트 루트를 path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import create_dataloaders, ID_TO_LABEL, NUM_CLASSES
from src.models import get_model
from src.train import train, evaluate
from src.utils import (
    set_seed,
    get_device,
    count_parameters,
    EarlyStopping,
    save_experiment_config,
    save_training_history,
    get_classification_report,
)
from src.config import ExperimentConfig, get_config_from_args


def run_experiment(config: ExperimentConfig = None):
    """실험 실행"""

    if config is None:
        config = get_config_from_args()

    # 시드 설정
    set_seed(config.seed)

    # 디바이스 설정
    device = get_device()

    # 실험 디렉토리 생성
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config.experiment_name}_{config.model.model_name}_{timestamp}"
    exp_dir = os.path.join(config.results_dir, exp_name)
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"\nExperiment: {exp_name}")
    print(f"Results directory: {exp_dir}")

    # 데이터 로드
    print("\nLoading data...")
    train_loader, val_loader, vocab = create_dataloaders(
        batch_size=config.data.batch_size,
        max_length=config.data.max_length,
        tokenizer_name=config.data.tokenizer_name,
        use_simple_tokenizer=config.data.use_simple_tokenizer,
        num_workers=config.data.num_workers,
        cache_dir=config.data.cache_dir,
    )

    vocab_size = vocab.vocab_size if vocab else 30000  # BERT vocab size
    print(f"Vocab size: {vocab_size}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # 모델 생성
    print(f"\nCreating model: {config.model.model_name}")
    model = get_model(
        model_name=config.model.model_name,
        vocab_size=vocab_size,
        embedding_dim=config.model.embedding_dim,
        hidden_dim=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        num_classes=NUM_CLASSES,
        dropout=config.model.dropout,
    )
    model = model.to(device)

    num_params = count_parameters(model)
    print(f"Trainable parameters: {num_params:,}")

    # 손실 함수 및 옵티마이저
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    # 스케줄러
    if config.training.scheduler_type == "reduce_on_plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=config.training.scheduler_patience,
            factor=config.training.scheduler_factor,
        )
    elif config.training.scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.training.num_epochs,
        )
    else:
        scheduler = None

    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.training.early_stopping_patience,
        min_delta=config.training.early_stopping_min_delta,
        mode="max",
    )

    # 설정 저장
    config_dict = {
        "model": config.model.__dict__,
        "data": config.data.__dict__,
        "training": config.training.__dict__,
        "seed": config.seed,
        "experiment_name": exp_name,
        "vocab_size": vocab_size,
        "num_params": num_params,
        "timestamp": timestamp,
    }
    save_experiment_config(config_dict, exp_dir)

    # 학습
    print("\nStarting training...")
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_epochs=config.training.num_epochs,
        scheduler=scheduler,
        early_stopping=early_stopping,
        checkpoint_dir=checkpoint_dir,
        max_grad_norm=config.training.max_grad_norm,
    )

    # 히스토리 저장
    save_training_history(history, exp_dir)

    # 최종 평가
    print("\nFinal evaluation on validation set...")
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best model from epoch {checkpoint['epoch']}")

    val_loss, metrics, preds, labels = evaluate(model, val_loader, criterion, device)

    print("\n" + "=" * 50)
    print("Final Results")
    print("=" * 50)
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted): {metrics['f1_weighted']:.4f}")

    # Classification report
    label_names = [ID_TO_LABEL[i] for i in range(NUM_CLASSES)]
    report = get_classification_report(preds, labels, label_names)
    print("\nClassification Report:")
    print(report)

    # Report 저장
    with open(os.path.join(exp_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nExperiment completed! Results saved to: {exp_dir}")

    return history, metrics


def quick_test():
    """빠른 테스트 (1 에폭)"""
    config = ExperimentConfig()
    config.training.num_epochs = 1
    config.data.batch_size = 32
    config.experiment_name = "quick_test"

    return run_experiment(config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Quick test with 1 epoch")
    args, remaining = parser.parse_known_args()

    if args.quick:
        quick_test()
    else:
        # 나머지 인자로 전체 실험 실행
        sys.argv = [sys.argv[0]] + remaining
        run_experiment()
