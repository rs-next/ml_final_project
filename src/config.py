"""
하이퍼파라미터 설정
"""
from dataclasses import dataclass, field
from typing import Optional, List
import argparse


@dataclass
class ModelConfig:
    """모델 설정"""

    model_name: str = "bilstm"  # lstm, gru, bilstm, bilstm_attention
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    num_classes: int = 7
    dropout: float = 0.5


@dataclass
class DataConfig:
    """데이터 설정"""

    max_length: int = 64
    batch_size: int = 64
    num_workers: int = 0
    use_simple_tokenizer: bool = True  # True: 간단한 토크나이저, False: BERT 토크나이저
    tokenizer_name: str = "klue/bert-base"
    cache_dir: Optional[str] = None


@dataclass
class TrainingConfig:
    """학습 설정"""

    num_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0

    # Scheduler
    scheduler_type: str = "reduce_on_plateau"  # reduce_on_plateau, cosine, step
    scheduler_patience: int = 3
    scheduler_factor: float = 0.5

    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.001

    # Checkpoint
    checkpoint_dir: str = "checkpoints"
    save_best_only: bool = True


@dataclass
class ExperimentConfig:
    """전체 실험 설정"""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 42
    experiment_name: str = "baseline"
    results_dir: str = "results"


def get_config_from_args() -> ExperimentConfig:
    """커맨드라인 인자로부터 설정 생성"""
    parser = argparse.ArgumentParser(description="KLUE-TC Training")

    # Model
    parser.add_argument("--model_name", type=str, default="bilstm",
                        choices=["lstm", "gru", "bilstm", "bilstm_attention"])
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)

    # Data
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--use_simple_tokenizer", action="store_true", default=True)

    # Training
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--early_stopping_patience", type=int, default=5)

    # Experiment
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment_name", type=str, default="baseline")

    args = parser.parse_args()

    config = ExperimentConfig(
        model=ModelConfig(
            model_name=args.model_name,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
        ),
        data=DataConfig(
            max_length=args.max_length,
            batch_size=args.batch_size,
            use_simple_tokenizer=args.use_simple_tokenizer,
        ),
        training=TrainingConfig(
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            early_stopping_patience=args.early_stopping_patience,
        ),
        seed=args.seed,
        experiment_name=args.experiment_name,
    )

    return config


# 하이퍼파라미터 서치를 위한 설정
HYPERPARAMETER_GRID = {
    "embedding_dim": [64, 128, 256],
    "hidden_dim": [128, 256, 512],
    "num_layers": [1, 2, 3],
    "dropout": [0.3, 0.5, 0.7],
    "learning_rate": [1e-2, 1e-3, 1e-4],
    "batch_size": [32, 64, 128],
}


def get_default_config() -> ExperimentConfig:
    """기본 설정 반환"""
    return ExperimentConfig()
