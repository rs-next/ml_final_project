"""
KLUE-TC Baseline 모델들 - LSTM, GRU, BiLSTM
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple


class LSTMClassifier(nn.Module):
    """단방향 LSTM 분류기"""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 7,
        dropout: float = 0.5,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = True  # Fine-tune 가능

        # LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,
        )

        # Fully connected with 2 layers + ReLU
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)  # 첫 번째 Dense
        self.relu = nn.ReLU()                               # ReLU 활성화
        self.fc2 = nn.Linear(hidden_dim // 2, num_classes)  # 두 번째 Dense (출력층)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]

        Returns:
            logits: [batch_size, num_classes]
        """
        # Embedding: [batch, seq_len] -> [batch, seq_len, emb_dim]
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # LSTM: [batch, seq_len, emb_dim] -> [batch, seq_len, hidden]
        lstm_out, (hidden, cell) = self.lstm(embedded)

        # 실제 시퀀스 길이의 마지막 hidden state 사용 (패딩 제외)
        if attention_mask is not None:
            # attention_mask에서 각 샘플의 실제 길이 계산
            lengths = attention_mask.sum(dim=1) - 1  # 0-indexed
            lengths = lengths.clamp(min=0)  # 음수 방지
            batch_size = lstm_out.size(0)
            # 각 샘플의 마지막 유효 토큰의 출력 추출
            final_hidden = lstm_out[torch.arange(batch_size, device=lstm_out.device), lengths]
        else:
            # attention_mask가 없으면 기존 방식
            final_hidden = hidden[-1]

        # Classification (Dense + ReLU + Dropout + Dense)
        x = self.dropout(final_hidden)
        x = self.relu(self.fc1(x))    # 첫 번째 Dense + ReLU
        x = self.dropout(x)            # Dropout 추가
        logits = self.fc2(x)           # 두 번째 Dense (출력)

        return logits


class GRUClassifier(nn.Module):
    """단방향 GRU 분류기"""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 7,
        dropout: float = 0.5,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        # GRU
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,
        )

        # Fully connected with 2 layers + ReLU
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)  # 첫 번째 Dense
        self.relu = nn.ReLU()                               # ReLU 활성화
        self.fc2 = nn.Linear(hidden_dim // 2, num_classes)  # 두 번째 Dense (출력층)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Embedding
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # GRU
        gru_out, hidden = self.gru(embedded)

        # 마지막 hidden state
        final_hidden = hidden[-1]

        # Classification (Dense + ReLU + Dropout + Dense)
        x = self.dropout(final_hidden)
        x = self.relu(self.fc1(x))    # 첫 번째 Dense + ReLU
        x = self.dropout(x)            # Dropout 추가
        logits = self.fc2(x)           # 두 번째 Dense (출력)

        return logits


class BiLSTMClassifier(nn.Module):
    """양방향 LSTM 분류기"""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 7,
        dropout: float = 0.5,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )

        # Fully connected with 2 layers + ReLU (hidden_dim * 2 for bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)  # 첫 번째 Dense
        self.relu = nn.ReLU()                              # ReLU 활성화
        self.fc2 = nn.Linear(hidden_dim, num_classes)      # 두 번째 Dense (출력층)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Embedding
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)

        # 양방향 마지막 hidden state 결합
        # hidden: [num_layers*2, batch, hidden]
        hidden_fwd = hidden[-2]  # Forward 마지막 레이어
        hidden_bwd = hidden[-1]  # Backward 마지막 레이어
        hidden_concat = torch.cat([hidden_fwd, hidden_bwd], dim=1)

        # Classification (Dense + ReLU + Dropout + Dense)
        x = self.dropout(hidden_concat)
        x = self.relu(self.fc1(x))    # 첫 번째 Dense + ReLU
        x = self.dropout(x)            # Dropout 추가
        logits = self.fc2(x)           # 두 번째 Dense (출력)

        return logits


class BiLSTMWithAttention(nn.Module):
    """Self-Attention이 적용된 양방향 LSTM 분류기"""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 7,
        dropout: float = 0.5,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )

        # Attention
        self.attention = nn.Linear(hidden_dim * 2, 1)

        # Fully connected with 2 layers + ReLU
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)  # 첫 번째 Dense
        self.relu = nn.ReLU()                              # ReLU 활성화
        self.fc2 = nn.Linear(hidden_dim, num_classes)      # 두 번째 Dense (출력층)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Embedding
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # LSTM: [batch, seq_len, hidden*2]
        lstm_out, _ = self.lstm(embedded)

        # Attention scores: [batch, seq_len, 1]
        attn_scores = self.attention(lstm_out)

        # attention_mask 적용
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)  # [batch, seq_len, 1]
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        # Softmax & weighted sum
        attn_weights = torch.softmax(attn_scores, dim=1)  # [batch, seq_len, 1]
        context = torch.sum(attn_weights * lstm_out, dim=1)  # [batch, hidden*2]

        # Classification (Dense + ReLU + Dropout + Dense)
        x = self.dropout(context)
        x = self.relu(self.fc1(x))    # 첫 번째 Dense + ReLU
        x = self.dropout(x)            # Dropout 추가
        logits = self.fc2(x)           # 두 번째 Dense (출력)

        return logits


class BERTClassifier(nn.Module):
    """BERT 기반 분류기 (Fine-tuning)"""

    def __init__(
        self,
        model_name: str = "klue/bert-base",
        num_classes: int = 7,
        dropout: float = 0.1,
        freeze_bert: bool = False,
    ):
        super().__init__()

        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size  # 768

        # BERT 파라미터 고정 여부
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # 분류기
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.hidden_size, num_classes)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]

        Returns:
            logits: [batch_size, num_classes]
        """
        # BERT 출력
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # [CLS] 토큰의 출력 사용 (첫 번째 토큰)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [batch, hidden_size]

        # 분류
        x = self.dropout(pooled_output)
        logits = self.fc(x)

        return logits


def get_model(
    model_name: str,
    vocab_size: int = None,
    embedding_dim: int = 128,
    hidden_dim: int = 256,
    num_layers: int = 2,
    num_classes: int = 7,
    dropout: float = 0.5,
    pretrained_embeddings: Optional[torch.Tensor] = None,
    bert_model_name: str = "klue/bert-base",
) -> nn.Module:
    """
    모델 팩토리 함수

    Args:
        model_name: 'lstm', 'bilstm', 'bilstm_attention', 'bert'
        ... 기타 하이퍼파라미터

    Returns:
        nn.Module 인스턴스
    """
    # BERT 모델
    if model_name == "bert":
        return BERTClassifier(
            model_name=bert_model_name,
            num_classes=num_classes,
            dropout=dropout,
        )

    # LSTM 계열 모델
    lstm_models = {
        "lstm": LSTMClassifier,
        "gru": GRUClassifier,
        "bilstm": BiLSTMClassifier,
        "bilstm_attention": BiLSTMWithAttention,
    }

    if model_name not in lstm_models:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(lstm_models.keys()) + ['bert']}")

    return lstm_models[model_name](
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
        pretrained_embeddings=pretrained_embeddings,
    )


if __name__ == "__main__":
    # 테스트
    batch_size = 4
    seq_len = 64
    vocab_size = 10000

    # 랜덤 입력
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)

    for model_name in ["lstm", "gru", "bilstm", "bilstm_attention"]:
        print(f"\nTesting {model_name}...")
        model = get_model(model_name, vocab_size=vocab_size)
        output = model(input_ids, attention_mask)
        print(f"  Output shape: {output.shape}")  # [batch_size, 7]

        # 파라미터 수
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Parameters: {num_params:,}")
