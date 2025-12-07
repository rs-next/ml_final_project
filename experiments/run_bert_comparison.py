"""
실험 4: 최고 성능 BiLSTM vs BERT 비교
- BiLSTM: 실험 2+3에서 찾은 최적 설정
- BERT: 4개 조합 (lr × epochs)
"""
import os
import sys
import json
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import create_dataloaders, NUM_CLASSES
from src.models import get_model
from src.train import train, evaluate
from src.utils import set_seed, get_device, count_parameters, EarlyStopping


def run_bilstm_best():
    """최고 성능 BiLSTM 실행"""
    print("\n" + "=" * 60)
    print("BiLSTM (Best: hidden=256, layers=2, dropout=0.5, lr=0.001)")
    print("=" * 60)

    device = get_device()
    set_seed(42)

    train_loader, val_loader, vocab = create_dataloaders(
        batch_size=128,
        max_length=64,
        use_simple_tokenizer=True,
        preprocess_config="basic",
    )

    model = get_model(
        model_name="bilstm",
        vocab_size=vocab.vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.5,
    ).to(device)

    print(f"Parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)
    early_stopping = EarlyStopping(patience=5, min_delta=0.001, mode='max')

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_epochs=15,
        scheduler=scheduler,
        early_stopping=early_stopping,
    )

    val_loss, metrics, _, _ = evaluate(model, val_loader, criterion, device)

    return {
        "model": "BiLSTM",
        "config": "hidden=256, layers=2, dropout=0.5, lr=0.001",
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "num_params": count_parameters(model),
    }


def run_bert(learning_rate, num_epochs):
    """BERT Fine-tuning 실행"""
    print("\n" + "=" * 60)
    print(f"BERT (lr={learning_rate}, epochs={num_epochs})")
    print("=" * 60)

    device = get_device()
    set_seed(42)

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=64,          # 또는 128까지 도전
        max_length=64,
        use_simple_tokenizer=False,
        tokenizer_name="klue/bert-base",
        num_workers=4,
    )

    model = get_model(
        model_name="bert",
        num_classes=NUM_CLASSES,
        dropout=0.1,
        bert_model_name="klue/bert-base",
    ).to(device)

    print(f"Parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=1, factor=0.5)
    early_stopping = EarlyStopping(patience=3, min_delta=0.001, mode='max')

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_epochs=num_epochs,
        scheduler=scheduler,
        early_stopping=early_stopping,
    )

    val_loss, metrics, _, _ = evaluate(model, val_loader, criterion, device)

    return {
        "model": "BERT",
        "config": f"lr={learning_rate}, epochs={num_epochs}",
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "num_params": count_parameters(model),
    }


def main():
    results = []

    # 1. BiLSTM (Best)
    print("\n" + "#" * 60)
    print("# Part 1: BiLSTM (Best Config)")
    print("#" * 60)
    # bilstm_result = run_bilstm_best()
    # 이미 실험2+3에서 얻은 결과를 하드코딩
    bilstm_result = {
        "model": "BiLSTM",
        "config": "hidden=256, layers=2, dropout=0.5, lr=0.001",
        "accuracy": 0.7138,
        "f1_macro": 0.7107,
    }

    results.append(bilstm_result)
    print(f"\n>>> BiLSTM - Acc: {bilstm_result['accuracy']*100:.2f}%, F1: {bilstm_result['f1_macro']*100:.2f}%")

    # 2. BERT (4개 조합)
    print("\n" + "#" * 60)
    print("# Part 2: BERT Fine-tuning (4 combinations)")
    print("#" * 60)

    bert_configs = [
        {"lr": 2e-5, "epochs": 3},
        {"lr": 3e-5, "epochs": 3},
    ]

    best_bert = None
    for i, cfg in enumerate(bert_configs, 1):
        print(f"\n[BERT {i}/4] lr={cfg['lr']}, epochs={cfg['epochs']}")
        bert_result = run_bert(cfg["lr"], cfg["epochs"])
        results.append(bert_result)
        print(f">>> BERT - Acc: {bert_result['accuracy']*100:.2f}%, F1: {bert_result['f1_macro']*100:.2f}%")

        if best_bert is None or bert_result['f1_macro'] > best_bert['f1_macro']:
            best_bert = bert_result

    # 결과 저장
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(os.path.dirname(__file__), f"bert_comparison_{timestamp}.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n결과 저장: {save_path}")

    # 최종 비교
    print("\n" + "=" * 70)
    print("최종 결과")
    print("=" * 70)
    print(f"{'모델':<10} {'설정':<35} {'Accuracy':>10} {'F1':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r['model']:<10} {r['config']:<35} {r['accuracy']*100:>9.2f}% {r['f1_macro']*100:>9.2f}%")

    print("\n" + "=" * 70)
    print("BiLSTM vs BERT (Best) 비교")
    print("=" * 70)
    print(f"BiLSTM (Best): Acc={bilstm_result['accuracy']*100:.2f}%, F1={bilstm_result['f1_macro']*100:.2f}%")
    print(f"BERT (Best):   Acc={best_bert['accuracy']*100:.2f}%, F1={best_bert['f1_macro']*100:.2f}%")

    improvement = (best_bert['f1_macro'] - bilstm_result['f1_macro']) * 100
    print(f"\n>>> BERT가 BiLSTM 대비 F1 {improvement:+.2f}%p {'향상' if improvement > 0 else '하락'}")


if __name__ == "__main__":
    main()
