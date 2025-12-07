"""
LSTM 재학습 테스트
- 학습률 낮춤 (0.001 → 0.0005)
- dropout 낮춤 (0.5 → 0.3)
- patience 늘림 (5 → 7)
- epochs 늘림 (10 → 20)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.optim import Adam

from src.data import create_dataloaders, NUM_CLASSES
from src.models import get_model
from src.train import train, evaluate
from src.utils import set_seed, get_device, count_parameters, EarlyStopping


def main():
    device = get_device()
    set_seed(42)

    # 데이터 로드
    print("데이터 로딩...")
    train_loader, val_loader, vocab = create_dataloaders(
        batch_size=64,
        max_length=64,
        use_simple_tokenizer=True,
        preprocess_config="basic",
        num_workers=4,
    )
    print(f"Vocab size: {vocab.vocab_size}")

    # LSTM 모델
    model = get_model(
        model_name="lstm",
        vocab_size=vocab.vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.3,  # 기존 0.5 → 0.3
    ).to(device)

    print(f"Parameters: {count_parameters(model):,}")

    # 학습 설정
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.0005)  # 기존 0.001 → 0.0005
    early_stopping = EarlyStopping(patience=7, min_delta=0.001, mode='max')

    # 학습
    print("\n" + "=" * 50)
    print("LSTM 재학습 시작 (lr=0.0005, dropout=0.3, epochs=20)")
    print("=" * 50)

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_epochs=20,
        early_stopping=early_stopping,
    )

    # 최종 평가
    val_loss, metrics, _, _ = evaluate(model, val_loader, criterion, device)

    print("\n" + "=" * 50)
    print("LSTM 재학습 결과")
    print("=" * 50)
    print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"F1 Score: {metrics['f1_macro']*100:.2f}%")
    print(f"Epochs trained: {len(history['val_f1'])}")
    print(f"Best F1: {max(history['val_f1'])*100:.2f}%")

    return metrics


if __name__ == "__main__":
    main()
