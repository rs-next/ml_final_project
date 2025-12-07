"""
한국어 텍스트 전처리 모듈
- 불용어 제거
- 특수문자 제거
- 형태소 분석 (KoNLPy)
- 정규화 (숫자, 영어)
- 길이 필터링
"""
import re
from typing import List, Optional, Callable
from dataclasses import dataclass, field

# KoNLPy는 선택적 import
try:
    from konlpy.tag import Okt, Mecab
    KONLPY_AVAILABLE = True
except ImportError:
    KONLPY_AVAILABLE = False
    print("Warning: KoNLPy not installed. Morphological analysis disabled.")


# 한국어 불용어 리스트
KOREAN_STOPWORDS = {
    # 조사
    "은", "는", "이", "가", "을", "를", "의", "에", "에서", "로", "으로",
    "와", "과", "도", "만", "부터", "까지", "에게", "한테", "께",
    # 어미
    "다", "고", "며", "면", "니", "라", "자", "요", "죠",
    # 접속사
    "그리고", "그러나", "그래서", "하지만", "또한", "및", "혹은", "또는",
    # 대명사
    "것", "수", "등", "들", "때", "곳", "중", "내", "외",
    # 기타
    "위", "아래", "앞", "뒤", "속", "안", "밖", "사이",
}


@dataclass
class PreprocessConfig:
    """전처리 설정"""
    remove_special_chars: bool = True      # 특수문자 제거
    remove_stopwords: bool = False         # 불용어 제거
    use_morpheme_analysis: bool = False    # 형태소 분석 사용
    morpheme_analyzer: str = "okt"         # okt 또는 mecab
    extract_pos_tags: List[str] = field(default_factory=lambda: ["Noun", "Verb", "Adjective"])  # 추출할 품사
    normalize_numbers: bool = True         # 숫자 정규화 (<NUM>)
    normalize_english: bool = True         # 영어 소문자 통일
    min_length: int = 2                    # 최소 토큰 길이
    max_length: int = 100                  # 최대 문장 길이 (단어 수)


class TextPreprocessor:
    """텍스트 전처리기"""

    def __init__(self, config: PreprocessConfig = None):
        self.config = config or PreprocessConfig()
        self.morpheme_analyzer = None

        # 형태소 분석기 초기화
        if self.config.use_morpheme_analysis and KONLPY_AVAILABLE:
            self._init_morpheme_analyzer()

    def _init_morpheme_analyzer(self):
        """형태소 분석기 초기화"""
        if self.config.morpheme_analyzer == "mecab":
            try:
                self.morpheme_analyzer = Mecab()
            except Exception:
                print("Mecab not available, falling back to Okt")
                self.morpheme_analyzer = Okt()
        else:
            self.morpheme_analyzer = Okt()

    def remove_special_characters(self, text: str) -> str:
        """특수문자 제거 (한글, 영어, 숫자, 공백만 유지)"""
        # 한글, 영어, 숫자, 공백만 유지
        text = re.sub(r"[^가-힣a-zA-Z0-9\s]", " ", text)
        # 연속 공백 제거
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def normalize_numbers(self, text: str) -> str:
        """숫자를 <NUM> 토큰으로 대체"""
        # 연속된 숫자를 <NUM>으로 대체
        text = re.sub(r"\d+", "<NUM>", text)
        return text

    def normalize_english(self, text: str) -> str:
        """영어를 소문자로 통일"""
        # 영어 부분만 소문자로
        def lower_english(match):
            return match.group().lower()
        text = re.sub(r"[a-zA-Z]+", lower_english, text)
        return text

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """불용어 제거"""
        return [t for t in tokens if t not in KOREAN_STOPWORDS]

    def morpheme_analysis(self, text: str) -> List[str]:
        """형태소 분석하여 특정 품사만 추출"""
        if self.morpheme_analyzer is None:
            return text.split()

        # 품사 태깅
        pos_tagged = self.morpheme_analyzer.pos(text)

        # 지정된 품사만 추출
        tokens = []
        for word, pos in pos_tagged:
            if pos in self.config.extract_pos_tags:
                tokens.append(word)

        return tokens

    def filter_by_length(self, tokens: List[str]) -> List[str]:
        """토큰 길이로 필터링"""
        return [t for t in tokens if len(t) >= self.config.min_length]

    def preprocess(self, text: str) -> str:
        """전체 전처리 파이프라인"""
        if not text or not isinstance(text, str):
            return ""

        # 1. 특수문자 제거
        if self.config.remove_special_chars:
            text = self.remove_special_characters(text)

        # 2. 숫자 정규화
        if self.config.normalize_numbers:
            text = self.normalize_numbers(text)

        # 3. 영어 소문자화
        if self.config.normalize_english:
            text = self.normalize_english(text)

        # 4. 형태소 분석 또는 단순 토큰화
        if self.config.use_morpheme_analysis and self.morpheme_analyzer:
            tokens = self.morpheme_analysis(text)
        else:
            tokens = text.split()

        # 5. 불용어 제거
        if self.config.remove_stopwords:
            tokens = self.remove_stopwords(tokens)

        # 6. 길이 필터링
        tokens = self.filter_by_length(tokens)

        # 7. 최대 길이 제한
        tokens = tokens[:self.config.max_length]

        return " ".join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """배치 전처리"""
        return [self.preprocess(text) for text in texts]


# 미리 정의된 전처리 설정들
PREPROCESS_CONFIGS = {
    "none": PreprocessConfig(
        remove_special_chars=False,
        remove_stopwords=False,
        use_morpheme_analysis=False,
        normalize_numbers=False,
        normalize_english=False,
    ),
    "basic": PreprocessConfig(
        remove_special_chars=True,
        remove_stopwords=False,
        use_morpheme_analysis=False,
        normalize_numbers=True,
        normalize_english=True,
    ),
    "stopwords": PreprocessConfig(
        remove_special_chars=True,
        remove_stopwords=True,
        use_morpheme_analysis=False,
        normalize_numbers=True,
        normalize_english=True,
    ),
    "morpheme": PreprocessConfig(
        remove_special_chars=True,
        remove_stopwords=False,
        use_morpheme_analysis=True,
        morpheme_analyzer="okt",
        extract_pos_tags=["Noun", "Verb", "Adjective"],
        normalize_numbers=True,
        normalize_english=True,
    ),
    "full": PreprocessConfig(
        remove_special_chars=True,
        remove_stopwords=True,
        use_morpheme_analysis=True,
        morpheme_analyzer="okt",
        extract_pos_tags=["Noun", "Verb", "Adjective"],
        normalize_numbers=True,
        normalize_english=True,
    ),
}


def get_preprocessor(config_name: str = "basic") -> TextPreprocessor:
    """전처리기 팩토리 함수"""
    if config_name not in PREPROCESS_CONFIGS:
        raise ValueError(f"Unknown config: {config_name}. Choose from {list(PREPROCESS_CONFIGS.keys())}")
    return TextPreprocessor(PREPROCESS_CONFIGS[config_name])


if __name__ == "__main__":
    # 테스트
    sample_texts = [
        "삼성전자, 2분기 영업이익 14조원 전망...시장 예상치 상회",
        "대통령 '한미동맹 강화' 강조...바이든과 정상회담",
        "손흥민 시즌 20호골! EPL 득점왕 경쟁 치열",
        "AI 반도체 시장 규모 2025년 100억 달러 전망",
    ]

    print("=" * 60)
    print("전처리 비교 테스트")
    print("=" * 60)

    for config_name in ["none", "basic", "stopwords"]:
        print(f"\n[{config_name}]")
        preprocessor = get_preprocessor(config_name)
        for text in sample_texts[:2]:
            processed = preprocessor.preprocess(text)
            print(f"  원본: {text}")
            print(f"  처리: {processed}")
            print()
