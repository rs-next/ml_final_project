"""
결과 시각화 모듈
- 학습 곡선
- 혼동 행렬
- 하이퍼파라미터 비교
"""
import os
from typing import Dict, List, Optional
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 한글 폰트 설정 (시스템에 따라 조정 필요)
def setup_korean_font():
    """한글 폰트 설정"""
    # 사용 가능한 한글 폰트 찾기
    font_list = [
        "NanumGothic",
        "Malgun Gothic",
        "AppleGothic",
        "DejaVu Sans",
    ]

    for font_name in font_list:
        try:
            fm.findfont(font_name, fallback_to_default=False)
            plt.rcParams["font.family"] = font_name
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:
            continue

    # 폰트를 찾지 못하면 기본값 사용
    plt.rcParams["axes.unicode_minus"] = False


setup_korean_font()


def plot_training_history(
    history: Dict[str, List],
    save_path: Optional[str] = None,
    title: str = "Training History",
):
    """
    학습 곡선 시각화

    Args:
        history: train/evaluate에서 반환된 히스토리 딕셔너리
        save_path: 저장 경로 (None이면 화면에 표시)
        title: 그래프 제목
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-", label="Train", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], "r-", label="Validation", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-", label="Train", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], "r-", label="Validation", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # F1 Score
    axes[2].plot(epochs, history["val_f1"], "g-", label="Validation F1 (macro)", linewidth=2)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("F1 Score")
    axes[2].set_title("F1 Score (macro)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix",
    normalize: bool = True,
):
    """
    혼동 행렬 시각화

    Args:
        y_true: 정답 레이블
        y_pred: 예측 레이블
        label_names: 레이블 이름 리스트
        save_path: 저장 경로
        title: 그래프 제목
        normalize: 정규화 여부
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        square=True,
        linewidths=0.5,
    )
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("Actual", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_hyperparameter_comparison(
    results: List[Dict],
    metric: str = "f1_macro",
    param_name: str = "hidden_dim",
    save_path: Optional[str] = None,
):
    """
    하이퍼파라미터별 성능 비교

    Args:
        results: 실험 결과 리스트
        metric: 비교할 메트릭
        param_name: 비교할 파라미터
        save_path: 저장 경로
    """
    # 데이터 추출
    param_values = [r["config"][param_name] for r in results]
    metric_values = [r["metrics"][metric] for r in results]

    # 고유값별로 그룹화
    unique_params = sorted(set(param_values))

    fig, ax = plt.subplots(figsize=(10, 6))

    # 바 차트
    x = range(len(unique_params))
    heights = []
    for param in unique_params:
        values = [m for p, m in zip(param_values, metric_values) if p == param]
        heights.append(np.mean(values))

    bars = ax.bar(x, heights, color="steelblue", alpha=0.8, edgecolor="black")

    # 값 표시
    for bar, height in zip(bars, heights):
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.005,
                f"{height:.4f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(unique_params)
    ax.set_xlabel(param_name, fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f"{metric} by {param_name}", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_model_comparison(
    results: List[Dict],
    save_path: Optional[str] = None,
):
    """
    모델별 성능 비교

    Args:
        results: 실험 결과 리스트
        save_path: 저장 경로
    """
    # 모델별 최고 성능 추출
    model_best = {}
    for r in results:
        model = r["config"]["model_name"]
        f1 = r["metrics"]["f1_macro"]
        acc = r["metrics"]["accuracy"]

        if model not in model_best or f1 > model_best[model]["f1"]:
            model_best[model] = {"f1": f1, "acc": acc}

    models = list(model_best.keys())
    f1_scores = [model_best[m]["f1"] for m in models]
    acc_scores = [model_best[m]["acc"] for m in models]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, acc_scores, width, label="Accuracy", color="steelblue", alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_scores, width, label="F1 (macro)", color="coral", alpha=0.8)

    # 값 표시
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_preprocessing_comparison(
    results: List[Dict],
    save_path: Optional[str] = None,
):
    """
    전처리 방법별 성능 비교

    Args:
        results: 실험 결과 리스트
        save_path: 저장 경로
    """
    configs = [r["config"]["preprocess_config"] for r in results]
    f1_scores = [r["metrics"]["f1_macro"] for r in results]
    acc_scores = [r["metrics"]["accuracy"] for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(configs))
    width = 0.35

    bars1 = ax.bar(x - width/2, acc_scores, width, label="Accuracy", color="steelblue", alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_scores, width, label="F1 (macro)", color="coral", alpha=0.8)

    # 값 표시
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_xlabel("Preprocessing Config", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Preprocessing Method Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_final_comparison(
    lstm_results: Dict,
    bert_results: Dict,
    save_path: Optional[str] = None,
):
    """
    LSTM 최고 성능 vs BERT 최종 비교

    Args:
        lstm_results: LSTM 계열 최고 성능 결과
        bert_results: BERT 결과
        save_path: 저장 경로
    """
    models = ["LSTM", "BiLSTM", "BiLSTM+Att", "BERT"]

    # 결과에서 값 추출 (없으면 0)
    f1_scores = [
        lstm_results.get("lstm", {}).get("f1", 0),
        lstm_results.get("bilstm", {}).get("f1", 0),
        lstm_results.get("bilstm_attention", {}).get("f1", 0),
        bert_results.get("f1", 0),
    ]
    acc_scores = [
        lstm_results.get("lstm", {}).get("acc", 0),
        lstm_results.get("bilstm", {}).get("acc", 0),
        lstm_results.get("bilstm_attention", {}).get("acc", 0),
        bert_results.get("acc", 0),
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, acc_scores, width, label="Accuracy", color="steelblue", alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_scores, width, label="F1 (macro)", color="coral", alpha=0.8)

    # 값 표시
    for bar in bars1:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for bar in bars2:
        if bar.get_height() > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance: LSTM vs BERT", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.0)

    # BERT 강조 표시
    ax.axvline(x=2.5, color="gray", linestyle="--", alpha=0.5)
    ax.text(1.0, 0.95, "LSTM 계열", ha="center", fontsize=11, color="gray")
    ax.text(3.0, 0.95, "사전학습", ha="center", fontsize=11, color="gray")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_hyperparameter_heatmap(
    results: List[Dict],
    param1: str = "hidden_dim",
    param2: str = "num_layers",
    metric: str = "f1_macro",
    save_path: Optional[str] = None,
):
    """
    하이퍼파라미터 조합별 성능 히트맵

    Args:
        results: 실험 결과 리스트
        param1: x축 파라미터
        param2: y축 파라미터
        metric: 비교할 메트릭
        save_path: 저장 경로
    """
    # 고유값 추출
    p1_values = sorted(set(r["config"][param1] for r in results))
    p2_values = sorted(set(r["config"][param2] for r in results))

    # 히트맵 데이터 생성
    heatmap_data = np.zeros((len(p2_values), len(p1_values)))

    for r in results:
        i = p2_values.index(r["config"][param2])
        j = p1_values.index(r["config"][param1])
        heatmap_data[i, j] = max(heatmap_data[i, j], r["metrics"][metric])

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        xticklabels=p1_values,
        yticklabels=p2_values,
        ax=ax,
    )

    ax.set_xlabel(param1, fontsize=12)
    ax.set_ylabel(param2, fontsize=12)
    ax.set_title(f"{metric} by {param1} & {param2}", fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {save_path}")
    else:
        plt.show()

    plt.close()


if __name__ == "__main__":
    # 테스트 데이터로 시각화 테스트
    import numpy as np

    # 더미 히스토리
    dummy_history = {
        "train_loss": [2.0, 1.5, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        "val_loss": [2.1, 1.6, 1.3, 1.1, 1.0, 0.95, 0.9, 0.88, 0.87, 0.86],
        "train_acc": [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9],
        "val_acc": [0.28, 0.38, 0.48, 0.55, 0.6, 0.63, 0.65, 0.67, 0.68, 0.69],
        "val_f1": [0.25, 0.35, 0.45, 0.52, 0.57, 0.6, 0.62, 0.64, 0.65, 0.66],
    }

    print("Testing training history plot...")
    plot_training_history(dummy_history, title="Test Training Curves")

    # 더미 혼동 행렬 데이터
    y_true = np.random.randint(0, 7, 100)
    y_pred = np.random.randint(0, 7, 100)
    label_names = ["정치", "경제", "사회", "생활문화", "세계", "IT과학", "스포츠"]

    print("Testing confusion matrix plot...")
    plot_confusion_matrix(y_true, y_pred, label_names, title="Test Confusion Matrix")
