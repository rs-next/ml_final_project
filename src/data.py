"""
KLUE-TC 데이터 전처리 모듈
"""
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np

from .preprocessing import TextPreprocessor, get_preprocessor, PREPROCESS_CONFIGS


# KLUE-TC 레이블 매핑
LABEL_MAP = {
    "정치": 0,
    "경제": 1,
    "사회": 2,
    "생활문화": 3,
    "세계": 4,
    "IT과학": 5,
    "스포츠": 6,
}

ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = len(LABEL_MAP)
LABEL_NAMES = [ID_TO_LABEL[i] for i in range(NUM_CLASSES)]  # 순서대로 레이블 이름 리스트


class KLUETCDataset(Dataset):
    """KLUE-TC 데이터셋 클래스"""

    def __init__(
        self,
        split: str = "train",
        tokenizer_name: str = "klue/bert-base",
        max_length: int = 128,
        cache_dir: Optional[str] = None,
    ):
        """
        Args:
            split: 'train' 또는 'validation'
            tokenizer_name: 토크나이저 이름
            max_length: 최대 토큰 길이
            cache_dir: 캐시 디렉토리
        """
        self.split = split
        self.max_length = max_length

        # 데이터셋 로드
        dataset = load_dataset("klue", "ynat", split=split, cache_dir=cache_dir)
        self.texts = dataset["title"]
        self.labels = dataset["label"]

        # 토크나이저 로드
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        # 토크나이징
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


class SimpleVocab:
    """간단한 어휘 사전 클래스 (토크나이저 없이 사용 가능)"""

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word: Dict[int, str] = {0: "<PAD>", 1: "<UNK>"}
        self.word_freq: Dict[str, int] = {}

    def build_vocab(self, texts: List[str]):
        """텍스트로부터 어휘 사전 구축"""
        # 단어 빈도 계산
        for text in texts:
            for word in text.split():
                self.word_freq[word] = self.word_freq.get(word, 0) + 1

        # 빈도 기준 필터링 후 사전 구축
        idx = len(self.word2idx)
        for word, freq in self.word_freq.items():
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

    def encode(self, text: str, max_length: int) -> List[int]:
        """텍스트를 인덱스 리스트로 변환"""
        tokens = text.split()[:max_length]
        ids = [self.word2idx.get(w, 1) for w in tokens]  # UNK = 1

        # 패딩
        if len(ids) < max_length:
            ids.extend([0] * (max_length - len(ids)))

        return ids

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)


class KLUETCSimpleDataset(Dataset):
    """간단한 토크나이징을 사용하는 KLUE-TC 데이터셋 (전처리 지원)"""

    def __init__(
        self,
        split: str = "train",
        max_length: int = 64,
        vocab: Optional[SimpleVocab] = None,
        cache_dir: Optional[str] = None,
        preprocess_config: str = "basic",  # none, basic, stopwords, morpheme, full
    ):
        """
        Args:
            split: 'train' 또는 'validation'
            max_length: 최대 토큰 길이
            vocab: 사전에 구축된 어휘 사전 (None이면 새로 구축)
            cache_dir: 캐시 디렉토리
            preprocess_config: 전처리 설정 이름 (none, basic, stopwords, morpheme, full)
        """
        self.split = split
        self.max_length = max_length
        self.preprocess_config = preprocess_config

        # 전처리기 초기화
        self.preprocessor = get_preprocessor(preprocess_config)

        # 데이터셋 로드
        dataset = load_dataset("klue", "ynat", split=split, cache_dir=cache_dir)
        raw_texts = dataset["title"]
        self.labels = dataset["label"]

        # 전처리 적용
        print(f"Applying '{preprocess_config}' preprocessing to {split} data...")
        self.texts = [self.preprocessor.preprocess(text) for text in raw_texts]

        # 어휘 사전 구축 또는 사용
        if vocab is None:
            self.vocab = SimpleVocab(min_freq=2)
            self.vocab.build_vocab(self.texts)
        else:
            self.vocab = vocab

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        # 인코딩
        input_ids = self.vocab.encode(text, self.max_length)

        # attention mask 생성 (0이 아닌 토큰에 1)
        attention_mask = [1 if x != 0 else 0 for x in input_ids]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
        }


def create_dataloaders(
    batch_size: int = 32,
    max_length: int = 128,
    tokenizer_name: str = "klue/bert-base",
    use_simple_tokenizer: bool = False,
    num_workers: int = 4,
    cache_dir: Optional[str] = None,
    preprocess_config: str = "basic",  # 전처리 설정 추가
) -> Tuple[DataLoader, DataLoader, Optional[SimpleVocab]]:
    """
    데이터로더 생성

    Args:
        batch_size: 배치 크기
        max_length: 최대 토큰 길이
        tokenizer_name: 토크나이저 이름 (use_simple_tokenizer=False일 때)
        use_simple_tokenizer: 간단한 토크나이저 사용 여부
        num_workers: 데이터로더 워커 수
        cache_dir: 캐시 디렉토리
        preprocess_config: 전처리 설정 (none, basic, stopwords, morpheme, full)

    Returns:
        train_loader, val_loader, vocab (use_simple_tokenizer=True일 때만)
    """
    vocab = None

    if use_simple_tokenizer:
        train_dataset = KLUETCSimpleDataset(
            split="train",
            max_length=max_length,
            vocab=None,
            cache_dir=cache_dir,
            preprocess_config=preprocess_config,
        )
        vocab = train_dataset.vocab

        val_dataset = KLUETCSimpleDataset(
            split="validation",
            max_length=max_length,
            vocab=vocab,  # train에서 구축한 vocab 사용
            cache_dir=cache_dir,
            preprocess_config=preprocess_config,
        )
    else:
        train_dataset = KLUETCDataset(
            split="train",
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            cache_dir=cache_dir,
        )
        val_dataset = KLUETCDataset(
            split="validation",
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            cache_dir=cache_dir,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, vocab


if __name__ == "__main__":
    # 테스트
    print("Testing KLUETCSimpleDataset...")
    train_loader, val_loader, vocab = create_dataloaders(
        batch_size=4,
        max_length=64,
        use_simple_tokenizer=True,
    )

    print(f"Vocab size: {vocab.vocab_size}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    batch = next(iter(train_loader))
    print(f"Batch input_ids shape: {batch['input_ids'].shape}")
    print(f"Batch labels: {batch['label']}")
