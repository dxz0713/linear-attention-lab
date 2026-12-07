"""数据管道：确定性分词、词表、句子级划分与定长 token 块打包。

数据划分方案（对照实验前已锁定）：
  1. 语料为 `data/tiny_corpus.txt`（与课程实验 lab8 同一文件，40 行句子）。
  2. 词表在**全部**句子上构建，视为固定分词器；特殊 token 顺序为
     ``[PAD] [UNK] [CLS] [SEP] [MASK] <bos> <eos>``，常规 token 按 (频次降序, 字典序) 排列。
  3. **句子级划分先于任何 repeat**：用 ``torch.Generator().manual_seed(seed)`` 生成确定性
     随机排列，按 80/20 划分为训练句 / 验证句；验证句子绝不出现在训练块中，
     避免 repeat 后再划分造成的训练/验证泄漏。
  4. 每句按 lab8 GPT 约定编码为 ``[<bos>, *tokens, <eos>]``，按句子顺序拼接成 token 流。
  5. 对每个划分，把句子流整体重复 R 次（``R = ceil(目标块数 * T // 每轮 token 数)``），
     拼接后截断为固定长度 T 的块，丢弃末尾不足一块的余料。块内无 padding。
     训练集固定 128 块（= 8 个 batch × 16），验证集固定 16 块；smoke 模式取语料前 8 句，
     块数缩小为 32 / 8。

已知局限（不要在报告中掩盖）：验证集只有 8 句、靠 repeat 填充，长 T 的验证块内含大量重复内容，
验证 loss 只是一个弱泛化指标，不能等同于真实 held-out 困惑度。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

__all__ = [
    "SPECIAL_TOKENS",
    "DatasetBundle",
    "Vocabulary",
    "build_dataset",
    "encode_sentences",
    "gpt_inputs_and_labels",
    "load_corpus",
    "pack_blocks",
    "simple_tokenize",
    "split_sentences",
]

SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<bos>", "<eos>")
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

# 固定块数：训练 128 块 = 8 个 batch × 16；验证 16 块。smoke 模式缩小块数。
TRAIN_BLOCKS = 128
VAL_BLOCKS = 16
SMOKE_TRAIN_BLOCKS = 32
SMOKE_VAL_BLOCKS = 8
SMOKE_SENTENCES = 8


def simple_tokenize(text: str) -> list[str]:
    """小写化并用 ``\\w+|[^\\w\\s]`` 切分出单词/数字与标点（与 lab8 等价）。"""

    return _TOKEN_PATTERN.findall(text.lower())


class Vocabulary:
    """与 lab8 等价的确定性词表：特殊 token ID 固定，常规 token 按频次降序、字典序排列。"""

    def __init__(self, texts: Iterable[str], min_frequency: int = 1):
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be a positive integer")
        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive")

        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(simple_tokenize(text))
        regular = sorted(
            (token for token, freq in counts.items() if freq >= min_frequency),
            key=lambda token: (-counts[token], token),
        )
        self.itos: list[str] = list(SPECIAL_TOKENS) + regular
        self.stoi: dict[str, int] = {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def token_id(self, token: str) -> int:
        """返回 token 的 ID；不在词表中的 token 映射到 ``[UNK]``。"""

        return self.stoi.get(token, self.unk_id)

    def token(self, index: int) -> str:
        if not 0 <= index < len(self.itos):
            raise IndexError(f"token id {index} out of range")
        return self.itos[index]

    @property
    def pad_id(self) -> int:
        return self.stoi["[PAD]"]

    @property
    def unk_id(self) -> int:
        return self.stoi["[UNK]"]

    @property
    def cls_id(self) -> int:
        return self.stoi["[CLS]"]

    @property
    def sep_id(self) -> int:
        return self.stoi["[SEP]"]

    @property
    def mask_id(self) -> int:
        return self.stoi["[MASK]"]

    @property
    def bos_id(self) -> int:
        return self.stoi["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.stoi["<eos>"]

    @property
    def special_ids(self) -> tuple[int, ...]:
        return tuple(self.stoi[token] for token in SPECIAL_TOKENS)

    def encode(self, text: str, *, add_gpt_special_tokens: bool = False) -> list[int]:
        """把文本编码为 ID；``add_gpt_special_tokens=True`` 时加 ``<bos>``/``<eos>``。"""

        ids = [self.token_id(token) for token in simple_tokenize(text)]
        if add_gpt_special_tokens:
            ids = [self.bos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """把 ID 解码回文本；默认跳过特殊 token，并把标点前的空格去掉。"""

        tokens = [self.token(index) for index in ids]
        if skip_special_tokens:
            tokens = [token for token in tokens if token not in SPECIAL_TOKENS]
        text = " ".join(tokens)
        for punctuation in ".,!?;:":
            text = text.replace(" " + punctuation, punctuation)
        return text.strip()


def load_corpus(corpus_path: str | Path) -> list[str]:
    """读取语料：每行一句，去掉空行与首尾空白。"""

    lines = [
        line.strip()
        for line in Path(corpus_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"corpus is empty: {corpus_path}")
    return lines


def split_sentences(
    sentences: Sequence[str], seed: int = 42, val_fraction: float = 0.2
) -> tuple[list[str], list[str]]:
    """句子级 80/20 划分（在任何 repeat 之前执行）。

    用 ``torch.Generator().manual_seed(seed)`` 生成随机排列，前 ``round(n * val_fraction)``
    个索引作为验证句，其余为训练句；两边各自按原语料顺序排列。同一 seed 结果唯一。
    """

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    total = len(sentences)
    if total < 2:
        raise ValueError("need at least two sentences to split")
    num_val = min(total - 1, max(1, round(total * val_fraction)))
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(total, generator=generator).tolist()
    val_indices = set(permutation[:num_val])
    train = [sentence for index, sentence in enumerate(sentences) if index not in val_indices]
    val = [sentence for index, sentence in enumerate(sentences) if index in val_indices]
    return train, val


def encode_sentences(sentences: Sequence[str], vocab: Vocabulary) -> list[list[int]]:
    """每句编码为 ``[<bos>, *tokens, <eos>]``（lab8 GPT 约定）。"""

    return [vocab.encode(sentence, add_gpt_special_tokens=True) for sentence in sentences]


def pack_blocks(
    sentence_ids: Sequence[Sequence[int]], block_length: int, num_blocks: int
) -> Tensor:
    """把句子 ID 流整体重复后切成 ``(num_blocks, block_length)`` 的 long 张量。

    重复次数 ``R = ceil(num_blocks * block_length // 每轮 token 数)``；不足一块的余料被丢弃，
    因此块内没有 padding，块边界可能落在句子中间。
    """

    if isinstance(block_length, bool) or not isinstance(block_length, int) or block_length <= 0:
        raise ValueError("block_length must be a positive integer")
    if isinstance(num_blocks, bool) or not isinstance(num_blocks, int) or num_blocks <= 0:
        raise ValueError("num_blocks must be a positive integer")
    stream = [token_id for ids in sentence_ids for token_id in ids]
    if not stream:
        raise ValueError("cannot pack an empty token stream")
    target = num_blocks * block_length
    repeats = math.ceil(target / len(stream))
    tokens = (stream * repeats)[:target]
    return torch.tensor(tokens, dtype=torch.long).reshape(num_blocks, block_length)


@dataclass(frozen=True, eq=False)
class DatasetBundle:
    """一次数据构建的全部产物。"""

    train_blocks: Tensor  # (train_num_blocks, T) long
    val_blocks: Tensor  # (val_num_blocks, T) long
    vocab: Vocabulary
    train_sentences: tuple[str, ...]
    val_sentences: tuple[str, ...]


def build_dataset(
    corpus_path: str | Path,
    max_length: int,
    seed: int = 42,
    smoke: bool = False,
) -> DatasetBundle:
    """构建训练/验证 token 块，返回 :class:`DatasetBundle`。

    词表始终在全部句子上构建（固定分词器）；``smoke=True`` 时只取语料前
    ``SMOKE_SENTENCES`` 句参与划分与打包，并把块数缩小为 32 / 8。默认块数为
    训练 128、验证 16，块长度 ``T = max_length``。
    """

    sentences = load_corpus(corpus_path)
    vocab = Vocabulary(sentences)
    if smoke:
        sentences = sentences[:SMOKE_SENTENCES]
    train_sentences, val_sentences = split_sentences(sentences, seed=seed)
    train_blocks = pack_blocks(
        encode_sentences(train_sentences, vocab),
        max_length,
        SMOKE_TRAIN_BLOCKS if smoke else TRAIN_BLOCKS,
    )
    val_blocks = pack_blocks(
        encode_sentences(val_sentences, vocab),
        max_length,
        SMOKE_VAL_BLOCKS if smoke else VAL_BLOCKS,
    )
    return DatasetBundle(
        train_blocks=train_blocks,
        val_blocks=val_blocks,
        vocab=vocab,
        train_sentences=tuple(train_sentences),
        val_sentences=tuple(val_sentences),
    )


def gpt_inputs_and_labels(input_ids: Tensor, pad_id: int) -> tuple[Tensor, Tensor, Tensor]:
    """整体右移一位得到因果 LM 的输入、标签与有效掩码（对齐 lab8）。

    ``inputs = input_ids[:, :-1]``，``labels = input_ids[:, 1:]``，标签中的 pad 置为 ``-100``，
    ``valid = inputs != pad_id``（布尔，True 表示有效）。
    """

    if input_ids.ndim != 2:
        raise ValueError("input_ids must be (N, T)")
    if input_ids.size(-1) < 2:
        raise ValueError("input_ids needs T >= 2 for next-token targets")

    inputs = input_ids[:, :-1].clone()
    labels = input_ids[:, 1:].clone()
    labels = labels.masked_fill(labels == pad_id, -100)
    valid = inputs.ne(pad_id)
    return inputs, labels, valid
