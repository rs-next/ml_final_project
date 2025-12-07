"""
하이퍼파라미터 및 전처리 실험 스크립트
"""
import os
import sys
import json
import itertools
from datetime import datetime
from typing import Dict, List, Any

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 프로젝트 루트 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import create_dataloaders, NUM_CLASSES
from src.models import get_model
from src.train import train, evaluate
from src.utils import set_seed, get_device, count_parameters, EarlyStopping


def run_single_experiment(
    model_name: str = "bilstm",
    embedding_dim: int = 128,
    hidden_dim: int = 256,
    num_layers: int = 2,
    dropout: float = 0.5,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    max_length: int = 64,
    num_epochs: int = 15,
    preprocess_config: str = "basic",
    seed: int = 42,
    device: torch.device = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """단일 실험 실행"""

    set_seed(seed)

    if device is None:
        device = get_device()

    # 데이터 로드
    train_loader, val_loader, vocab = create_dataloaders(
        batch_size=batch_size,
        max_length=max_length,
        use_simple_tokenizer=True,
        preprocess_config=preprocess_config,
    )

    # 모델 생성
    model = get_model(
        model_name=model_name,
        vocab_size=vocab.vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=NUM_CLASSES,
        dropout=dropout,
    ).to(device)

    num_params = count_parameters(model)

    # 손실 함수 및 옵티마이저
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)  # PyTorch 2.9+ removed verbose
    early_stopping = EarlyStopping(patience=5, min_delta=0.001, mode='max', verbose=verbose)

    # 학습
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

    # 최종 평가
    val_loss, metrics, preds, labels = evaluate(model, val_loader, criterion, device)

    # 결과 정리
    result = {
        "config": {
            "model_name": model_name,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_length": max_length,
            "preprocess_config": preprocess_config,
            "num_params": num_params,
            "vocab_size": vocab.vocab_size,
        },
        "metrics": {
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "val_loss": val_loss,
        },
        "history": {
            "best_f1": max(history["val_f1"]),
            "best_acc": max(history["val_acc"]),
            "epochs_trained": len(history["val_f1"]),
        },
    }

    return result


def run_preprocessing_comparison(device: torch.device = None):
    """전처리 비교 실험"""

    preprocess_configs = ["none", "basic", "stopwords"]
    # "morpheme", "full"은 KoNLPy 설치 후 추가

    results = []

    print("\n" + "=" * 60)
    print("전처리 비교 실험")
    print("=" * 60)

    for config_name in preprocess_configs:
        print(f"\n{'='*40}")
        print(f"전처리: {config_name}")
        print(f"{'='*40}")

        result = run_single_experiment(
            model_name="bilstm",
            preprocess_config=config_name,
            num_epochs=10,
            device=device,
        )
        result["preprocess_config"] = config_name
        results.append(result)

        print(f"Accuracy: {result['metrics']['accuracy']:.4f}")
        print(f"F1 (macro): {result['metrics']['f1_macro']:.4f}")

    return results


def run_hyperparameter_search(device: torch.device = None):
    """하이퍼파라미터 탐색 실험"""

    # 탐색할 하이퍼파라미터
    search_space = {
        "model_name": ["lstm", "bilstm", "bilstm_attention"],
        "hidden_dim": [128, 256],
        "num_layers": [1, 2],
        "learning_rate": [1e-3, 5e-4],
        "dropout": [0.3, 0.5],
    }

    # 고정 파라미터
    fixed_params = {
        "embedding_dim": 128,
        "batch_size": 64,
        "max_length": 64,
        "num_epochs": 10,
        "preprocess_config": "basic",
    }

    results = []

    # 모든 조합 생성
    keys = list(search_space.keys())
    values = list(search_space.values())
    combinations = list(itertools.product(*values))

    print(f"\n총 {len(combinations)}개의 실험 조합")

    for i, combo in enumerate(combinations, 1):
        params = dict(zip(keys, combo))
        params.update(fixed_params)

        print(f"\n{'='*60}")
        print(f"실험 {i}/{len(combinations)}")
        print(f"파라미터: {params}")
        print(f"{'='*60}")

        try:
            result = run_single_experiment(**params, device=device)
            results.append(result)

            print(f"Accuracy: {result['metrics']['accuracy']:.4f}")
            print(f"F1 (macro): {result['metrics']['f1_macro']:.4f}")
        except Exception as e:
            print(f"Error: {e}")
            continue

    return results


def save_results(results: List[Dict], filename: str):
    """결과 저장"""
    save_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(save_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {filepath}")


def print_results_table(results: List[Dict]):
    """결과 테이블 출력"""
    print("\n" + "=" * 80)
    print("실험 결과 요약")
    print("=" * 80)
    print(f"{'Model':<15} {'Hidden':<8} {'Layers':<8} {'LR':<10} {'Acc':<10} {'F1':<10}")
    print("-" * 80)

    # F1 점수 기준 정렬
    sorted_results = sorted(results, key=lambda x: x["metrics"]["f1_macro"], reverse=True)

    for r in sorted_results:
        cfg = r["config"]
        met = r["metrics"]
        print(f"{cfg['model_name']:<15} {cfg['hidden_dim']:<8} {cfg['num_layers']:<8} "
              f"{cfg['learning_rate']:<10.4f} {met['accuracy']:<10.4f} {met['f1_macro']:<10.4f}")

    # 최고 성능
    best = sorted_results[0]
    print("\n" + "=" * 80)
    print("최고 성능 모델:")
    print(f"  Model: {best['config']['model_name']}")
    print(f"  Hidden: {best['config']['hidden_dim']}")
    print(f"  Layers: {best['config']['num_layers']}")
    print(f"  Accuracy: {best['metrics']['accuracy']:.4f}")
    print(f"  F1 (macro): {best['metrics']['f1_macro']:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default="single",
                        choices=["single", "preprocess", "hyperparam"])
    parser.add_argument("--model", type=str, default="bilstm")
    parser.add_argument("--preprocess", type=str, default="basic")
    args = parser.parse_args()

    device = get_device()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.experiment == "single":
        # 단일 실험
        result = run_single_experiment(
            model_name=args.model,
            preprocess_config=args.preprocess,
            device=device,
        )
        print(f"\nFinal Accuracy: {result['metrics']['accuracy']:.4f}")
        print(f"Final F1: {result['metrics']['f1_macro']:.4f}")

    elif args.experiment == "preprocess":
        # 전처리 비교 실험
        results = run_preprocessing_comparison(device=device)
        save_results(results, f"preprocess_comparison_{timestamp}.json")
        print_results_table(results)

    elif args.experiment == "hyperparam":
        # 하이퍼파라미터 탐색
        results = run_hyperparameter_search(device=device)
        save_results(results, f"hyperparam_search_{timestamp}.json")
        print_results_table(results)
