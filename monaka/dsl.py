# -*- coding: utf-8 -*-
"""spaCy ライクに短単位・長単位・文節係り受け解析を行うためのパイプライン DSL

Monaka の各解析器(短単位解析・長単位/文節境界解析・文節係り受け解析・長単位語彙素推定)を
パイプラインとして組み合わせ、解析結果を :py:class:`Doc` / :py:class:`Token` /
:py:class:`Span` オブジェクトとして扱えるようにする。

Example:

    >>> import monaka.dsl as monaka
    >>> nlp = monaka.load("bccwj_core_bigbird", dic="gendai")
    >>> doc = nlp("今日はいい天気ですね")
    >>> [t.text for t in doc]                    # 短単位
    ['今日', 'は', 'いい', '天気', 'です', 'ね']
    >>> [(l.text, l.pos) for l in doc.luws]      # 長単位
    [('今日', '名詞-普通名詞-一般'), ('は', '助詞-係助詞'), ...]
    >>> [b.text for b in doc.bunsetsu]           # 文節
    ['今日は', 'いい', '天気ですね']

係り受け解析モデルを追加する場合:

    >>> nlp.add_pipe("dependency", model="/path/to/dep_model")
    >>> doc = nlp("今日はいい天気ですね")
    >>> for b in doc.bunsetsu:
    ...     print(b.text, b.dep, b.head.text if b.head else "ROOT")

UD 形式に変換すると (cabocha2ud を使う)、短単位・長単位の係り受けも参照できる:

    >>> nlp.add_pipe("ud")                       # "dependency" の後に置く
    >>> doc = nlp("今日はいい天気ですね")
    >>> [(t.text, t.upos, t.dep, t.head.text if t.head else "ROOT") for t in doc]     # 短単位
    >>> [(l.text, l.upos, l.dep, l.head.text if l.head else "ROOT") for l in doc.luws]  # 長単位

独自のコンポーネント(Doc を受け取って Doc を返す関数)も追加できる:

    >>> @monaka.component("count_luw")
    ... def count_luw(doc):
    ...     doc.user_data["n_luw"] = len(doc.luws)
    ...     return doc
    >>> nlp.add_pipe("count_luw")
"""

import copy
import json
import contextlib

from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from monaka.predictor import Encoder, DepEncoder, SUWTokenizer
from monaka.mylogging import logger


__all__ = [
    "Doc", "Token", "Span", "Bunsetsu",
    "Pipeline", "Component", "SUWTokenizerComponent", "LUWChunker", "DependencyParser", "LUWLemmatizer", "UDConverter",
    "component", "load", "to_conllu", "UNIDIC_FIELDS",
]

#: 係り受け解析の結果を出力する形式 (:py:class:`~monaka.predictor.DepEncoder` の名前)
DEP_FORMATS = ("conllu", "ud", "cabocha", "excabocha", "tree")


#: UniDic (MeCab 用) の素性の並び。 :py:meth:`Token.feat` などで名前から素性を引く際に用いる。
UNIDIC_FIELDS = (
    "pos1", "pos2", "pos3", "pos4", "cType", "cForm", "lForm", "lemma", "orth", "pron",
    "orthBase", "pronBase", "goshu", "iType", "iForm", "fType", "fForm", "iConType", "fConType",
    "type", "kana", "kanaBase", "form", "formBase", "aType", "aConType", "aModType", "lid", "lemma_id",
)


# ---------------------------------------------------------------------------
# 内部用: 予測器の結果を Python の辞書のまま受け取るためのエンコーダ
# ---------------------------------------------------------------------------

_DICT_ENCODER = "monaka-dsl-dict"

if not Encoder.is_registered(_DICT_ENCODER):
    @Encoder.register(_DICT_ENCODER)
    class _DictEncoder(Encoder):
        def encode(self, **kwargs) -> Dict:
            return kwargs

if not DepEncoder.is_registered(_DICT_ENCODER):
    @DepEncoder.register(_DICT_ENCODER)
    class _DepDictEncoder(DepEncoder):
        def encode(self, original, **kwargs) -> Dict:
            return original


# ---------------------------------------------------------------------------
# Doc / Token / Span
# ---------------------------------------------------------------------------

class Token:
    """短単位語 (:py:class:`Doc` の1要素へのビュー)

    ``doc`` は所属する Doc、 ``i`` は文頭からの短単位の番号。
    """

    __slots__ = ("doc", "i")

    def __init__(self, doc: "Doc", i: int) -> None:
        self.doc = doc
        self.i = i

    # --- 基本情報 ---
    @property
    def text(self) -> str:
        """表層形"""
        return self.doc._words[self.i]

    @property
    def pos(self) -> str:
        """短単位品詞 (Monaka が解析に用いる "名詞-普通名詞-一般" 形式)"""
        return self.doc._pos[self.i]

    @property
    def feature(self) -> Tuple[str, ...]:
        """短単位解析器 (MeCab) の素性そのもの"""
        f = self.doc._features[self.i] if self.doc._features else None
        return tuple(f) if f is not None else tuple()

    def feat(self, name_or_index: Union[str, int], default: Optional[str] = None) -> Optional[str]:
        """素性を名前 (:py:data:`UNIDIC_FIELDS`) か位置で取得する。値がない・"*" の場合は default"""
        idx = UNIDIC_FIELDS.index(name_or_index) if isinstance(name_or_index, str) else name_or_index
        f = self.feature
        if idx < len(f) and f[idx] not in ("", "*"):
            return f[idx]
        return default

    @property
    def lemma(self) -> str:
        """短単位の語彙素 (UniDic の lemma。なければ表層形)"""
        return self.feat("lemma", self.text)

    @property
    def reading(self) -> Optional[str]:
        """語彙素読み (UniDic の lForm)"""
        return self.feat("lForm")

    @property
    def pron(self) -> Optional[str]:
        """発音形 (UniDic の pron)"""
        return self.feat("pron")

    @property
    def orth_base(self) -> Optional[str]:
        """書字形基本形 (UniDic の orthBase)"""
        return self.feat("orthBase")

    @property
    def ctype(self) -> Optional[str]:
        """活用型"""
        return self.feat("cType")

    @property
    def cform(self) -> Optional[str]:
        """活用形"""
        return self.feat("cForm")

    @property
    def goshu(self) -> Optional[str]:
        """語種"""
        return self.feat("goshu")

    @property
    def idx(self) -> int:
        """文頭からの文字オフセット"""
        return self.doc._offsets()[self.i]

    # --- 長単位・文節 ---
    @property
    def luw(self) -> Optional["Span"]:
        """この短単位を含む長単位 (長単位解析前は None)"""
        idx = self.doc._luw_index()
        return self.doc.luws[idx[self.i]] if idx is not None else None

    @property
    def bunsetsu(self) -> Optional["Bunsetsu"]:
        """この短単位を含む文節 (文節境界解析前は None)"""
        idx = self.doc._chunk_index()
        return self.doc.bunsetsu[idx[self.i]] if idx is not None else None

    @property
    def is_luw_start(self) -> bool:
        return self.doc._luw is not None and "*" not in self.doc._luw[self.i]

    @property
    def is_bunsetsu_start(self) -> bool:
        return self.doc._chunk is not None and "I" not in self.doc._chunk[self.i]

    @property
    def rel(self) -> Optional[str]:
        """係り受け解析で付与される単語単位のラベル ("shead" は文節の主辞)"""
        return self.doc._rel[self.i] if self.doc._rel is not None else None

    @property
    def is_bunsetsu_head(self) -> bool:
        b = self.bunsetsu
        return b is not None and b.head_token is not None and b.head_token.i == self.i

    # --- UD (短単位) の係り受け ("ud" コンポーネントで付与) ---
    def _ud_node(self) -> Optional[Dict]:
        return self.doc._ud_node("suw", self.i)

    @property
    def dep(self) -> Optional[str]:
        """短単位の UD の依存関係ラベル (nsubj, obj, case, root など。UD 変換前・空白は None)"""
        n = self._ud_node()
        return n["deprel"] if n is not None else None

    dep_ = dep

    @property
    def head(self) -> Optional["Token"]:
        """短単位の UD での係り先の短単位 (根・UD 変換前・空白は None)"""
        h = self.doc._ud_head("suw", self.i)
        return Token(self.doc, h) if h is not None else None

    @property
    def children(self) -> List["Token"]:
        """UD でこの短単位に係る短単位"""
        return [Token(self.doc, k) for k in self.doc._ud_children("suw", self.i)]

    @property
    def lefts(self) -> List["Token"]:
        """UD でこの短単位に係る、左側の短単位"""
        return [t for t in self.children if t.i < self.i]

    @property
    def rights(self) -> List["Token"]:
        """UD でこの短単位に係る、右側の短単位"""
        return [t for t in self.children if t.i > self.i]

    @property
    def ancestors(self) -> List["Token"]:
        """UD での係り先をたどった短単位 (近い順)"""
        return [Token(self.doc, k) for k in self.doc._ud_ancestors("suw", self.i)]

    @property
    def subtree(self) -> List["Token"]:
        """UD でこの短単位を根とする部分木の短単位 (自身を含む、文中の順)"""
        return [Token(self.doc, k) for k in self.doc._ud_subtree("suw", self.i)]

    @property
    def is_root(self) -> bool:
        """UD の根か"""
        return self.dep == "root"

    @property
    def upos(self) -> Optional[str]:
        """短単位の UD の品詞 (UPOS)"""
        n = self._ud_node()
        return n["upos"] if n is not None else None

    @property
    def xpos(self) -> Optional[str]:
        """短単位の UD の XPOS"""
        n = self._ud_node()
        return n["xpos"] if n is not None else None

    @property
    def feats(self) -> Optional[str]:
        """短単位の UD の素性 (FEATS)"""
        n = self._ud_node()
        return n["feats"] if n is not None else None

    morph = feats

    def nbor(self, offset: int = 1) -> "Token":
        return self.doc[self.i + offset]

    def __len__(self) -> int:
        return len(self.text)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text

    def __eq__(self, other) -> bool:
        return isinstance(other, Token) and other.doc is self.doc and other.i == self.i

    def __hash__(self) -> int:
        return hash((id(self.doc), self.i))


class Span:
    """短単位の連続した範囲 (:py:class:`Doc` へのビュー)

    長単位 (:py:attr:`Doc.luws`) などに用いる。

    Attributes:
        doc (Doc): 所属する Doc
        start (int): 開始短単位番号
        end (int): 終了短単位番号 (含まない)
        label (str): ラベル (長単位の場合は長単位品詞)
        i (int): Doc 内での番号 (長単位・文節の場合。それ以外は -1)
    """

    def __init__(self, doc: "Doc", start: int, end: int, label: str = "", i: int = -1) -> None:
        self.doc = doc
        self.start = start
        self.end = end
        self.label = label
        self.i = i

    @property
    def text(self) -> str:
        return "".join(self.doc._words[self.start:self.end])

    @property
    def pos(self) -> str:
        """ラベル (長単位の場合は長単位品詞)"""
        return self.label

    @property
    def tokens(self) -> List[Token]:
        """含まれる短単位"""
        return [Token(self.doc, i) for i in range(self.start, self.end)]

    suws = tokens

    @property
    def start_char(self) -> int:
        return self.doc._offsets()[self.start]

    @property
    def end_char(self) -> int:
        return self.start_char + len(self.text)

    @property
    def lemma(self) -> str:
        """語彙素。長単位語彙素推定 (luw_lemma) を行っていればその結果、なければ短単位語彙素の連結"""
        if self.i >= 0 and self.doc._luw_lemma is not None and isinstance(self, Span) and not isinstance(self, Bunsetsu):
            return self.doc._luw_lemma[self.i]
        return "".join(t.lemma for t in self.tokens)

    # --- UD の係り受け ("ud" コンポーネントで付与) ---
    @property
    def is_luw(self) -> bool:
        """長単位 (:py:attr:`Doc.luws` の要素) か"""
        return self.i >= 0 and type(self) is Span

    @property
    def root(self) -> Optional[Token]:
        """範囲の根の短単位 (短単位の UD で、係り先が範囲外か根である最初の短単位。UD 変換前は None)"""
        if self.doc._ud_nodes("suw") is None:
            return None
        for t in self.tokens:
            if t._ud_node() is None:
                continue
            h = t.head
            if h is None or not self.start <= h.i < self.end:
                return t
        return None

    def _luw_node(self) -> Optional[Dict]:
        return self.doc._ud_node("luw", self.i) if self.is_luw else None

    @property
    def dep(self) -> Optional[str]:
        """UD の依存関係ラベル

        長単位は長単位の UD のラベル、それ以外の範囲は根の短単位 (:py:attr:`root`) の短単位の UD のラベル。
        UD 変換前は None。
        """
        if self.is_luw:
            n = self._luw_node()
            return n["deprel"] if n is not None else None
        r = self.root
        return r.dep if r is not None else None

    dep_ = dep

    @property
    def head(self) -> Union["Span", Token, None]:
        """UD での係り先

        長単位は係り先の長単位 (長単位の UD)、それ以外の範囲は根の短単位の係り先の短単位。根・UD 変換前は None。
        """
        if self.is_luw:
            h = self.doc._ud_head("luw", self.i)
            return self.doc.luws[h] if h is not None else None
        r = self.root
        return r.head if r is not None else None

    @property
    def children(self) -> List[Union["Span", Token]]:
        """UD でこの範囲に係るもの

        長単位はこの長単位に係る長単位、それ以外の範囲は範囲外からこの範囲の短単位に係る短単位。
        """
        if self.is_luw:
            luws = self.doc.luws
            return [luws[k] for k in self.doc._ud_children("luw", self.i)]
        return [c for t in self.tokens for c in t.children if not self.start <= c.i < self.end]

    @property
    def ancestors(self) -> List[Union["Span", Token]]:
        """UD での係り先をたどったもの (近い順。長単位は長単位、それ以外の範囲は根の短単位からたどった短単位)"""
        if self.is_luw:
            luws = self.doc.luws
            return [luws[k] for k in self.doc._ud_ancestors("luw", self.i)]
        r = self.root
        return r.ancestors if r is not None else []

    @property
    def subtree(self) -> List[Union["Span", Token]]:
        """UD でこの範囲を根とする部分木 (長単位は長単位、それ以外の範囲は短単位。文中の順)"""
        if self.is_luw:
            luws = self.doc.luws
            return [luws[k] for k in self.doc._ud_subtree("luw", self.i)]
        ids = sorted({k for t in self.tokens for k in self.doc._ud_subtree("suw", t.i)})
        return [Token(self.doc, k) for k in ids]

    @property
    def is_root(self) -> bool:
        """UD の根か"""
        return self.dep == "root"

    @property
    def upos(self) -> Optional[str]:
        """UD の品詞 (UPOS)。長単位は長単位の UD、それ以外の範囲は根の短単位の UPOS"""
        if self.is_luw:
            n = self._luw_node()
            return n["upos"] if n is not None else None
        r = self.root
        return r.upos if r is not None else None

    @property
    def feats(self) -> Optional[str]:
        """UD の素性 (FEATS)。長単位は長単位の UD、それ以外の範囲は根の短単位の FEATS"""
        if self.is_luw:
            n = self._luw_node()
            return n["feats"] if n is not None else None
        r = self.root
        return r.feats if r is not None else None

    morph = feats

    def __iter__(self) -> Iterator[Token]:
        return iter(self.tokens)

    def __len__(self) -> int:
        return self.end - self.start

    def __getitem__(self, i: int) -> Token:
        return self.tokens[i]

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text

    def __eq__(self, other) -> bool:
        return (isinstance(other, Span) and other.doc is self.doc and other.start == self.start
                and other.end == self.end and other.label == self.label)

    def __hash__(self) -> int:
        return hash((id(self.doc), self.start, self.end, self.label))


class Bunsetsu(Span):
    """文節。係り受け解析を行っていれば係り先や係り受け関係を持つ"""

    @property
    def luws(self) -> List[Span]:
        """文節に含まれる長単位"""
        return [l for l in self.doc.luws if self.start <= l.start and l.end <= self.end]

    def _dep(self) -> Optional[Dict]:
        deps = self.doc._deps
        if deps is None or self.i >= len(deps):
            return None
        return deps[self.i]

    @property
    def dep(self) -> Optional[str]:
        """係り受け関係ラベル (係り受け解析前は None。根は "root")"""
        d = self._dep()
        return d["rel"] if d is not None else None

    dep_ = dep

    @property
    def is_root(self) -> bool:
        return self.dep == "root"

    @property
    def ancestors(self) -> List["Bunsetsu"]:
        """係り先をたどった文節 (近い順)"""
        res, seen, b = list(), {self.i}, self.head
        while b is not None and b.i not in seen:
            res.append(b)
            seen.add(b.i)
            b = b.head
        return res

    @property
    def subtree(self) -> List["Bunsetsu"]:
        """この文節を根とする部分木の文節 (自身を含む、文中の順)"""
        return [b for b in self.doc.bunsetsu if b.i == self.i or self in b.ancestors]

    @property
    def head(self) -> Optional["Bunsetsu"]:
        """係り先の文節 (根・係り受け解析前は None)"""
        d = self._dep()
        if d is None or d["rel"] == "root" or d["head"] == self.i:
            return None
        h = d["head"]
        bunsetsu = self.doc.bunsetsu
        return bunsetsu[h] if 0 <= h < len(bunsetsu) else None

    @property
    def children(self) -> List["Bunsetsu"]:
        """この文節に係る文節"""
        return [b for b in self.doc.bunsetsu if b.head is not None and b.head.i == self.i]

    @property
    def head_token(self) -> Optional[Token]:
        """文節の主辞 (係り受け解析前は None)

        係り受け解析で "shead" が付与された短単位。付与されていない場合 (ラベルを学習していないモデルなど) は、
        品詞から決める (文節内の最後の内容語。 :py:meth:`~monaka.predictor.UDDepEncoder.guess_head` を参照)。
        """
        if self.doc._rel is None:
            return None
        for i in range(self.start, self.end):
            if self.doc._rel[i] == "shead":
                return Token(self.doc, i)
        from monaka.predictor import UDDepEncoder
        return Token(self.doc, UDDepEncoder.guess_head(list(range(self.start, self.end)), self.doc._pos))


class Doc:
    """1文の解析結果

    短単位の情報 (表層形・品詞・素性) と、各コンポーネントによる解析結果を保持する。
    :py:class:`Token` / :py:class:`Span` はこの Doc へのビューで、解析結果を書き換えると
    それらにも反映される。

    Args:
        words (List[str]): 短単位の表層形の列
        pos (List[str], optional): 短単位品詞の列 (省略時は "*")
        features (List[Sequence[str]], optional): 短単位の素性 (MeCab の素性)
        text (str, optional): 文。省略時は words の連結

    ``user_data`` (辞書) は独自コンポーネントなどが自由に使える領域。
    """

    def __init__(self, words: List[str], pos: Optional[List[str]] = None,
                 features: Optional[List[Sequence[str]]] = None, text: Optional[str] = None) -> None:
        self._words = list(words)
        self._pos = list(pos) if pos is not None else ["*"] * len(self._words)
        self._features = [list(f) for f in features] if features is not None else None
        if len(self._pos) != len(self._words):
            raise ValueError(f"length of words ({len(self._words)}) and pos ({len(self._pos)}) differ")
        self.text = text if text is not None else "".join(self._words)
        self._luw: Optional[List[str]] = None
        self._chunk: Optional[List[str]] = None
        self._deps: Optional[List[Dict]] = None
        self._rel: Optional[List[str]] = None
        self._luw_lemma: Optional[List[str]] = None
        self._dep_raw: Optional[Dict] = None
        #: 単位 ("suw" / "luw") -> UD 形式 (CoNLL-U) のテキスト ("ud" コンポーネントで付与)
        self._ud: Dict[str, str] = dict()
        self.user_data: Dict[str, Any] = dict()
        self._cache: Dict[str, Any] = dict()

    # --- 解析結果の設定 ---
    def set_annotations(self, luw: Optional[List[str]] = None, chunk: Optional[List[str]] = None,
                        dependency: Optional[List[Dict]] = None, rel: Optional[List[str]] = None,
                        luw_lemma: Optional[List[str]] = None) -> "Doc":
        """解析結果を設定する (コンポーネント作成用)

        Args:
            luw: 短単位ごとの長単位ラベル。長単位の先頭は長単位品詞、それ以外は "*"
            chunk: 短単位ごとの文節境界ラベル ("B" / "I")
            dependency: 文節ごとの係り受け ``{"id": 文節番号, "head": 係り先文節番号, "rel": ラベル}``
            rel: 短単位ごとの係り受けラベル ("shead" は文節の主辞)
            luw_lemma: 長単位ごとの語彙素
        """
        n = len(self._words)
        for name, v in (("luw", luw), ("chunk", chunk), ("rel", rel)):
            if v is not None and len(v) != n:
                raise ValueError(f"length of {name} ({len(v)}) and words ({n}) differ")
        if luw is not None or chunk is not None or dependency is not None:
            # 長単位・文節・係り受けが変わると UD の変換結果は古くなる
            self._ud = dict()
        if luw is not None:
            self._luw = list(luw)
            self._luw_lemma = None
        if chunk is not None:
            self._chunk = list(chunk)
        if dependency is not None:
            self._deps = [dict(d) for d in dependency]
        if rel is not None:
            self._rel = list(rel)
        if luw_lemma is not None:
            self._luw_lemma = list(luw_lemma)
        self._cache.clear()
        return self

    # --- コンテナとしての振る舞い ---
    def __len__(self) -> int:
        return len(self._words)

    def __iter__(self) -> Iterator[Token]:
        return (Token(self, i) for i in range(len(self._words)))

    def __getitem__(self, key: Union[int, slice]) -> Union[Token, Span]:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1:
                raise ValueError("step is not supported")
            return Span(self, start, stop)
        if key < 0:
            key += len(self)
        if not 0 <= key < len(self):
            raise IndexError(key)
        return Token(self, key)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text

    # --- 解析単位 ---
    @property
    def suws(self) -> List[Token]:
        """短単位のリスト"""
        return list(self)

    @property
    def has_luw(self) -> bool:
        return self._luw is not None

    @property
    def has_bunsetsu(self) -> bool:
        return self._chunk is not None

    @property
    def has_dependency(self) -> bool:
        return self._deps is not None

    @property
    def has_ud(self) -> bool:
        """UD 形式への変換 ("ud" コンポーネント) を行ったか"""
        return bool(self._ud)

    @property
    def ud_units(self) -> List[str]:
        """UD 形式に変換した語の単位 ("suw" / "luw")"""
        return [u for u in ("suw", "luw") if u in self._ud]

    @staticmethod
    def _segment(labels: List[str], is_inside: Callable[[str], bool]) -> List[Tuple[int, int, str]]:
        segs: List[Tuple[int, int, str]] = list()
        for i, l in enumerate(labels):
            if i > 0 and is_inside(l):
                s, _, lab = segs[-1]
                segs[-1] = (s, i + 1, lab)
            else:
                segs.append((i, i + 1, l))
        return segs

    @property
    def luws(self) -> List[Span]:
        """長単位のリスト (長単位解析前は空)"""
        if self._luw is None:
            return []
        if "luws" not in self._cache:
            segs = self._segment(self._luw, lambda l: "*" in l)
            self._cache["luws"] = [Span(self, s, e, lab, i) for i, (s, e, lab) in enumerate(segs)]
        return self._cache["luws"]

    @property
    def bunsetsu(self) -> List[Bunsetsu]:
        """文節のリスト (文節境界解析前は空)"""
        if self._chunk is None:
            return []
        if "bunsetsu" not in self._cache:
            segs = self._segment(self._chunk, lambda l: "I" in l)
            self._cache["bunsetsu"] = [Bunsetsu(self, s, e, "", i) for i, (s, e, _) in enumerate(segs)]
        return self._cache["bunsetsu"]

    chunks = bunsetsu

    @property
    def root(self) -> Optional[Bunsetsu]:
        """係り受けの根となる文節 (係り受け解析前は None)"""
        for b in self.bunsetsu:
            if b.is_root:
                return b
        return None

    def _index(self, key: str, spans: List[Span]) -> Optional[List[int]]:
        if not spans:
            return None
        if key not in self._cache:
            idx = [0] * len(self)
            for s in spans:
                for i in range(s.start, s.end):
                    idx[i] = s.i
            self._cache[key] = idx
        return self._cache[key]

    def _luw_index(self) -> Optional[List[int]]:
        return self._index("luw_index", self.luws)

    def _chunk_index(self) -> Optional[List[int]]:
        return self._index("chunk_index", self.bunsetsu)

    # --- UD ---
    def set_ud(self, unit: str, conllu: Optional[str]) -> "Doc":
        """UD 形式 (CoNLL-U) の解析結果を設定する (コンポーネント作成用)

        CoNLL-U の語と短単位は文字で対応付ける (空白は無視する)。対応が取れない場合は警告を出し、
        その単位の係り受けは参照できない (:py:meth:`to_conllu` ではテキストを返す)。

        Args:
            unit: 語の単位。"suw" (短単位) か "luw" (長単位)
            conllu: 1 文分の CoNLL-U のテキスト。None ならその単位の結果を消す
        """
        if unit not in ("suw", "luw"):
            raise ValueError(f"unit must be 'suw' or 'luw': {unit}")
        if conllu is None:
            self._ud.pop(unit, None)
        else:
            self._ud[unit] = conllu
        for k in [k for k in self._cache if k.startswith("ud_")]:
            del self._cache[k]
        return self

    def to_conllu(self, unit: str = "suw") -> Optional[str]:
        """"ud" コンポーネントで変換した UD 形式 (CoNLL-U) のテキスト (その単位で変換していなければ None)"""
        return self._ud.get(unit)

    @staticmethod
    def _parse_conllu(text: str) -> List[Dict]:
        """CoNLL-U の 1 文を語ごとの辞書にする (head は 0 始まりの語の番号、根は -1)"""
        rows = list()
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 10 or "-" in cols[0] or "." in cols[0]:
                continue  # 複数語トークン・空ノード
            rows.append(cols)
        ids = {r[0]: i for i, r in enumerate(rows)}
        nodes = list()
        for r in rows:
            nodes.append({"id": r[0], "form": r[1], "lemma": r[2], "upos": r[3], "xpos": r[4], "feats": r[5],
                          "head": ids.get(r[6], -1), "deprel": r[7], "deps": r[8], "misc": r[9]})
        return nodes

    def _ud_nodes(self, unit: str) -> Optional[List[Dict]]:
        """UD の語 (短単位との対応 start / end を加えたもの)。UD 変換前や対応が取れない場合は None"""
        if unit not in self._ud:
            return None
        key = f"ud_nodes_{unit}"
        if key not in self._cache:
            self._cache[key] = self._align_ud(self._parse_conllu(self._ud[unit]), unit)
        return self._cache[key]

    def _align_ud(self, nodes: List[Dict], unit: str) -> Optional[List[Dict]]:
        # 空白以外の文字ごとの短単位番号
        chars = [(c, i) for i, w in enumerate(self._words) for c in w if not c.isspace()]
        p = 0
        for n in nodes:
            form = [c for c in n["form"] if not c.isspace()]
            if not form:
                n["start"] = n["end"] = None
                continue
            if "".join(c for c, _ in chars[p:p + len(form)]) != "".join(form):
                logger.warning(f"UD ({unit}) tokens do not match the sentence, ignored: {self.text}")
                return None
            n["start"], n["end"] = chars[p][1], chars[p + len(form) - 1][1] + 1
            p += len(form)
        if p != len(chars):
            logger.warning(f"UD ({unit}) tokens do not match the sentence, ignored: {self.text}")
            return None
        return nodes

    def _ud_graph(self, unit: str) -> Optional[Dict[str, List]]:
        """短単位 (unit="suw") か長単位 (unit="luw") ごとの UD の係り受け

        長単位の UD は、cabocha2ud が文節境界や空白で長単位を分けることがあるので、:py:attr:`luws` の長単位と
        1 対 1 とは限らない。長単位に含まれる UD の語のうち、係り先が長単位の外にある語をその長単位の代表とする。

        Returns:
            "node" (単位ごとの代表の UD の語の番号か None) と "head" (単位ごとの係り先の単位の番号か None)
        """
        nodes = self._ud_nodes(unit)
        if nodes is None:
            return None
        key = f"ud_graph_{unit}"
        if key in self._cache:
            return self._cache[key]
        if unit == "suw":
            spans = [(i, i + 1) for i in range(len(self))]
        else:
            spans = [(l.start, l.end) for l in self.luws]
        owner = [0] * len(self)  # 短単位 -> 単位
        for j, (s, e) in enumerate(spans):
            for i in range(s, e):
                owner[i] = j
        node_unit = [owner[n["start"]] if n["start"] is not None else None for n in nodes]
        members: List[List[int]] = [list() for _ in spans]
        for k, j in enumerate(node_unit):
            if j is not None:
                members[j].append(k)

        def outside(k: int, j: int) -> bool:
            h = nodes[k]["head"]
            return h < 0 or node_unit[h] != j

        rep: List[Optional[int]] = list()
        heads: List[Optional[int]] = list()
        for j, ks in enumerate(members):
            k = next((k for k in ks if outside(k, j)), ks[0] if ks else None)
            rep.append(k)
            h = nodes[k]["head"] if k is not None else -1
            heads.append(node_unit[h] if h >= 0 and node_unit[h] != j else None)
        self._cache[key] = {"node": rep, "head": heads}
        return self._cache[key]

    def _ud_node(self, unit: str, j: int) -> Optional[Dict]:
        g = self._ud_graph(unit)
        if g is None or not 0 <= j < len(g["node"]) or g["node"][j] is None:
            return None
        return self._ud_nodes(unit)[g["node"][j]]

    def _ud_head(self, unit: str, j: int) -> Optional[int]:
        g = self._ud_graph(unit)
        if g is None or not 0 <= j < len(g["head"]):
            return None
        return g["head"][j]

    def _ud_children(self, unit: str, j: int) -> List[int]:
        g = self._ud_graph(unit)
        return [k for k, h in enumerate(g["head"]) if h == j] if g is not None else []

    def _ud_ancestors(self, unit: str, j: int) -> List[int]:
        res, seen, h = list(), {j}, self._ud_head(unit, j)
        while h is not None and h not in seen:
            res.append(h)
            seen.add(h)
            h = self._ud_head(unit, h)
        return res

    def _ud_subtree(self, unit: str, j: int) -> List[int]:
        g = self._ud_graph(unit)
        if g is None:
            return [j]
        return [k for k in range(len(g["head"])) if k == j or j in self._ud_ancestors(unit, k)]

    def _offsets(self) -> List[int]:
        if "offsets" not in self._cache:
            offs, n = list(), 0
            for w in self._words:
                offs.append(n)
                n += len(w)
            self._cache["offsets"] = offs
        return self._cache["offsets"]

    # --- 入出力 ---
    def to_dict(self) -> Dict:
        """辞書に変換する (:py:meth:`from_dict` で復元可能)

        キーは Monaka の JSON-L 出力に準じる (tokens, pos, luw, chunk, ...)。
        """
        d: Dict[str, Any] = {"sentence": self.text, "tokens": list(self._words), "pos": list(self._pos)}
        if self._features is not None:
            d["features"] = [list(f) for f in self._features]
        if self._luw is not None:
            d["luw"] = list(self._luw)
        if self._chunk is not None:
            d["chunk"] = list(self._chunk)
        if self._deps is not None:
            d["dependency"] = [dict(x) for x in self._deps]
        if self._rel is not None:
            d["rel"] = list(self._rel)
        if self._luw_lemma is not None:
            d["luw_lemma"] = list(self._luw_lemma)
        if self._ud:
            d["ud"] = dict(self._ud)
        if self.user_data:
            d["user_data"] = copy.deepcopy(self.user_data)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Doc":
        """辞書 (:py:meth:`to_dict` の出力や Monaka の JSON-L 出力の1行) から Doc を作る"""
        doc = cls(d["tokens"], d.get("pos"), d.get("features"), d.get("sentence", d.get("text")))
        doc.set_annotations(luw=d.get("luw"), chunk=d.get("chunk"), dependency=d.get("dependency"),
                            rel=d.get("rel"), luw_lemma=d.get("luw_lemma"))
        for unit, text in (d.get("ud") or {}).items():
            doc.set_ud(unit, text)
        doc.user_data.update(d.get("user_data", {}))
        return doc

    def to_json(self, **kwargs) -> str:
        """JSON 文字列に変換する"""
        kwargs.setdefault("ensure_ascii", False)
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "Doc":
        return cls.from_dict(json.loads(s))

    def format(self, name: str = "jsonl", **kwargs) -> str:
        """Monaka の出力形式 (:py:class:`~monaka.predictor.Encoder`) で文字列にする

        name には ``monaka --output-format`` と同じ名前 (jsonl, mecab, bunsetsu-split,
        luw-split, csv, cabocha など) を指定できる。係り受け解析を行っている場合は、
        "conllu" (UD 形式)、"cabocha"、"tree" (CaboCha の係り受け表示のような木) は係り受けを含む形式で出力する。
        kwargs は Encoder に渡される (mecab の node_format など)。

        "conllu" は `cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で変換する
        (:py:class:`~monaka.predictor.Cabocha2UDDepEncoder`)。 ``unit="luw"`` で長単位、
        ``unit="suw"`` (既定) で短単位を単位とする UD を出力する。複数の文をまとめて変換する場合は
        :py:func:`to_conllu` のほうが速い。"ud" は cabocha2ud を使わない簡易な変換
        (短単位のみ、係り受けラベルはモデルの出力) で、"excabocha" は cabocha2ud に渡す
        長単位の情報付きの CaboCha 形式。
        """
        if name == "conllu" and self._dep_raw is None and set(kwargs) <= {"unit"} \
                and kwargs.get("unit", "suw") in self._ud:
            # from_dict で復元した Doc など: "ud" コンポーネントの変換結果を返す
            return self._ud[kwargs.get("unit", "suw")]
        if name in DEP_FORMATS and self._dep_raw is not None:
            enc = DepEncoder.by_name(name)(**kwargs)
            return enc.encode(self._dep_data())
        if name in DEP_FORMATS and name != "cabocha":
            raise ValueError(f"format '{name}' requires the dependency component")
        if self._luw is None or self._chunk is None:
            raise ValueError(f"format '{name}' requires the luw component")
        data = {"sentence": self.text, "tokens": list(self._words), "pos": list(self._pos),
                "luw": list(self._luw), "chunk": list(self._chunk),
                "features": self._features if self._features is not None else [[] for _ in self._words]}
        data["meta"] = data["features"]
        return Encoder.by_name(name)(**kwargs).encode(**data)

    def _dep_data(self) -> Dict:
        """係り受け解析の結果に長単位の情報を加えた辞書 (DepEncoder の入力) を返す"""
        d = copy.deepcopy(self._dep_raw)
        if self._luw is not None:
            d["luw"] = list(self._luw)
        if self._luw_lemma is not None:
            d["luw_lemma"] = list(self._luw_lemma)
        return d

    def to_table(self) -> str:
        """短単位ごとの解析結果を表形式の文字列にする (確認用。短単位の UD があれば UPOS・係り先・ラベルも出す)"""
        ud = self._ud_nodes("suw") is not None
        rows = [("i", "text", "pos", "luw", "bunsetsu", "rel") + (("upos", "head", "dep") if ud else ())]
        for t in self:
            luw = t.luw
            b = t.bunsetsu
            row = (str(t.i), t.text, t.pos,
                   (luw.pos if t.is_luw_start else "*") if luw is not None else "",
                   ("B" if t.is_bunsetsu_start else "I") if b is not None else "",
                   t.rel or "")
            if ud:
                h = t.head
                row += (t.upos or "", str(h.i) if h is not None else ("-" if t.dep is None else "root"), t.dep or "")
            rows.append(row)
        widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
        return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


# ---------------------------------------------------------------------------
# コンポーネント
# ---------------------------------------------------------------------------

class Component:
    """パイプラインのコンポーネントの基底クラス

    :py:meth:`__call__` で1文、 :py:meth:`pipe` で複数文をまとめて処理する。
    バッチ処理が可能なコンポーネントは :py:meth:`pipe` をオーバーライドする。
    """

    name: str = "component"

    def __call__(self, doc: Doc) -> Doc:
        raise NotImplementedError

    def pipe(self, docs: Iterable[Doc], batch_size: int = 8) -> Iterator[Doc]:
        for doc in docs:
            yield self(doc)


class _FunctionComponent(Component):
    def __init__(self, func: Callable[[Doc], Doc], name: str) -> None:
        self.func = func
        self.name = name

    def __call__(self, doc: Doc) -> Doc:
        res = self.func(doc)
        return doc if res is None else res

    def __repr__(self) -> str:
        return f"<component {self.name}>"


#: コンポーネント名 -> (Pipeline の設定を受け取ってコンポーネントを作る) ファクトリ
_FACTORIES: Dict[str, Callable[..., Component]] = dict()


def component(name: str) -> Callable:
    """コンポーネントを登録するデコレータ

    関数 (Doc -> Doc) を登録すると、そのまま ``nlp.add_pipe(name)`` で使える。
    :py:class:`Component` のサブクラスを登録すると、 ``nlp.add_pipe(name, **config)`` の
    config がコンストラクタ引数として渡される。
    """
    def deco(obj):
        if isinstance(obj, type) and issubclass(obj, Component):
            obj.name = name
            _FACTORIES[name] = obj
        elif callable(obj):
            _FACTORIES[name] = lambda **cfg: _FunctionComponent(obj, name)
        else:
            raise TypeError(f"{obj} is not a component")
        return obj
    return deco


class SUWTokenizerComponent:
    """短単位解析器 (テキスト -> Doc)

    Args:
        tokenizer (str, optional): :py:class:`~monaka.predictor.SUWTokenizer` の登録名. Defaults to "mecab".
        dic (str, optional): UniDic 辞書名、または辞書フォルダへのパス. Defaults to "gendai".
        dic_dir (str, optional): 辞書置き場. 省略時は環境変数 MONAKA_DIC_DIR、なければ ~/.cache/monaka.
        **options: トークナイザに渡すその他の引数
    """

    def __init__(self, tokenizer: str = "mecab", dic: str = "gendai", dic_dir: Optional[str] = None, **options) -> None:
        opts = dict(options)
        if tokenizer == "mecab":
            opts.update({"dic": dic, "dic_path": dic_dir})
        self.tokenizer = SUWTokenizer.by_name(tokenizer)(**opts)

    def __call__(self, text: str) -> Doc:
        r = self.tokenizer.tokenize(text)
        features = r.get("features")
        if features is not None:
            features = [list(f) for f in features]
        return Doc(r["tokens"], r["pos"], features, r.get("sentence", text))


def _resolve(model: Union[str, List[str]], model_dir: Optional[str]) -> List[str]:
    from monaka.cli import resolve_model_dirs  # 循環 import を避けるため遅延 import
    if isinstance(model, (list, tuple)):
        model = ",".join(model)
    return resolve_model_dirs(model, model_dir=model_dir)


def _chunks(items: Iterable, size: int) -> Iterator[List]:
    buf: List = list()
    for x in items:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = list()
    if buf:
        yield buf


@component("luw")
class LUWChunker(Component):
    """長単位 (境界・品詞) と文節境界の解析 (:py:class:`~monaka.predictor.EnsemblePredictor`)

    Args:
        model (str or List[str]): モデル名・モデルフォルダへのパス (カンマ区切り・リストで複数指定するとアンサンブル)。
            未インストールのモデル名は自動でダウンロードする.
        device (str, optional): "cpu" または GPU 番号. Defaults to "cpu".
        batch_size (int, optional): 推論時のバッチサイズ. Defaults to 8.
        model_dir (str, optional): モデル置き場. 省略時は環境変数 MONAKA_MODEL_DIR、なければ ~/.cache/monaka.
    """

    def __init__(self, model: Union[str, List[str]] = "bccwj_core_bigbird", device: str = "cpu",
                 batch_size: int = 8, model_dir: Optional[str] = None) -> None:
        from monaka.predictor import EnsemblePredictor
        self.model_dirs = _resolve(model, model_dir)
        self.batch_size = batch_size
        self.predictor = EnsemblePredictor(self.model_dirs, device=device)

    def __call__(self, doc: Doc) -> Doc:
        return next(self.pipe([doc]))

    def pipe(self, docs: Iterable[Doc], batch_size: Optional[int] = None) -> Iterator[Doc]:
        docs = list(docs)
        inputs = list()
        for i, doc in enumerate(docs):
            if len(doc) == 0:
                doc.set_annotations(luw=[], chunk=[])
                continue
            inputs.append({"sentence": doc.text, "tokens": list(doc._words), "pos": list(doc._pos),
                           "meta": {"_dsl_index": i}})
        if inputs:
            for res in self.predictor.predict_raw(inputs, _DICT_ENCODER, batch_size or self.batch_size):
                doc = docs[res["meta"]["_dsl_index"]]
                if len(res["luw"]) != len(doc):
                    logger.warning(f"length mismatch in luw result, skipped: {doc.text}")
                    continue
                doc.set_annotations(luw=res["luw"], chunk=res["chunk"])
        for doc in docs:
            if doc._luw is None:
                logger.warning(f"no luw result for: {doc.text}")
            yield doc


@component("dependency")
class DependencyParser(Component):
    """文節係り受け解析 (:py:class:`~monaka.predictor.DepPredictor`)

    文節境界が必要なため、 "luw" コンポーネントの後に置く。

    Args:
        model (Union[str, List[str]]): 係り受け解析モデルのフォルダへのパス、またはモデル名.
            カンマ区切りかリストで複数指定した場合や、交差検定 (cv_0, cv_1, ...) やシード違い (sd_0, sd_1, ...) のサブフォルダを持つフォルダを
            指定した場合は、平均アンサンブルで推論する.
        device (str, optional): "cpu" または GPU 番号. Defaults to "cpu".
        batch_size (int, optional): 推論時のバッチサイズ. Defaults to 8.
        left2right (bool, optional): 係り先を文末方向に限定する. Defaults to False.
        model_dir (str, optional): モデル置き場. 省略時は環境変数 MONAKA_MODEL_DIR、なければ ~/.cache/monaka.
    """

    def __init__(self, model: str, device: str = "cpu", batch_size: int = 8, left2right: bool = False,
                 model_dir: Optional[str] = None) -> None:
        from monaka.predictor import DepPredictor
        self.model_dirs = _resolve(model, model_dir)
        self.model_dir = self.model_dirs[0]
        self.device = device
        self.batch_size = batch_size
        self.left2right = left2right
        # 複数のモデル (カンマ区切りや cv_* や sd_* などのサブフォルダ) はアンサンブルする
        self.predictor = DepPredictor(self.model_dirs)

    def __call__(self, doc: Doc) -> Doc:
        return next(self.pipe([doc]))

    def pipe(self, docs: Iterable[Doc], batch_size: Optional[int] = None) -> Iterator[Doc]:
        docs = list(docs)
        inputs = list()
        for i, doc in enumerate(docs):
            if not doc.has_bunsetsu:
                raise ValueError("dependency component requires bunsetsu. add the 'luw' component before 'dependency'.")
            if len(doc) == 0:
                continue
            bid = doc._chunk_index()
            inp = {
                "sent_id": i,
                "text": doc.text,
                "tokens": list(doc._words),
                "pos": list(doc._pos),
                "bid": bid,
                "bunsetsu": [b.text for b in doc.bunsetsu],
                "wlsp": ["_"] * len(doc),
            }
            if doc._features is not None:
                # CaboCha 形式で出力する短単位の素性
                inp["unidic"] = [list(f) for f in doc._features]
            inputs.append(json.dumps(inp, ensure_ascii=False))
        if inputs:
            for res in self.predictor.predict(inputs, "jsonl", _DICT_ENCODER, batch_size or self.batch_size,
                                              device=self.device, left2right=self.left2right):
                doc = docs[res["sent_id"]]
                doc.set_annotations(dependency=res["dependency"], rel=res["rel"])
                doc._dep_raw = res
        for doc in docs:
            yield doc


@component("luw_lemma")
class LUWLemmatizer(Component):
    """長単位の語彙素推定 (:py:class:`~monaka.predictor.LemmaPredictor`)

    "luw" コンポーネントの後に置く。推定結果は :py:attr:`Span.lemma` で参照できる。

    Args:
        model (str): 語彙素推定モデルのフォルダへのパス、またはモデル名.
        device (str, optional): "cpu" または "cuda" など. Defaults to "cpu".
        min_suws (int, optional): 推定を行う長単位の最小短単位数。これより短い長単位は短単位語彙素を連結する. Defaults to 2.
        use_pos (bool, optional): 接続詞・感動詞・副詞は短単位語彙素を用いる. Defaults to True.
        model_dir (str, optional): モデル置き場.
    """

    def __init__(self, model: str, device: str = "cpu", min_suws: int = 2, use_pos: bool = True,
                 model_dir: Optional[str] = None) -> None:
        from monaka.predictor import LemmaPredictor
        self.model_dir = _resolve(model, model_dir)[0]
        self.min_suws = min_suws
        self.use_pos = use_pos
        self.predictor = LemmaPredictor(self.model_dir, device=device)

    def __call__(self, doc: Doc) -> Doc:
        if not doc.has_luw:
            raise ValueError("luw_lemma component requires luw. add the 'luw' component before 'luw_lemma'.")
        lemmas = list()
        for luw in doc.luws:
            suw_lemma = "".join(t.lemma for t in luw)
            if len(luw) < self.min_suws:
                lemmas.append(suw_lemma)
                continue
            inp = {"surface": luw.text, "pos": luw.pos,
                   "suw": [{"surface": t.text, "pos": t.pos, "lemma": t.lemma} for t in luw]}
            lemmas.append(self.predictor.predict([{"luw": inp}], use_pos=self.use_pos) or suw_lemma)
        doc.set_annotations(luw_lemma=lemmas)
        return doc


@component("ud")
class UDConverter(Component):
    """係り受け解析の結果を UD 形式に変換する (`cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ を使う)

    "dependency" コンポーネントの後 ("luw_lemma" を使う場合はその後) に置く。変換すると、短単位の UD は
    :py:attr:`Token.dep` / :py:attr:`Token.head` / :py:attr:`Token.children` など、長単位の UD は
    長単位 (:py:attr:`Doc.luws` の要素) の :py:attr:`Span.dep` / :py:attr:`Span.head` などで参照できる。
    CoNLL-U のテキストは :py:meth:`Doc.to_conllu` で得られる。

    :py:meth:`pipe` では、渡された文をまとめて単位ごとに cabocha2ud を 1 回だけ実行する。

    Args:
        unit (str or Sequence[str], optional): 変換する語の単位。"suw" (短単位)、"luw" (長単位)、またはその両方.
            Defaults to ("suw", "luw").
        cabocha2ud_dir (str, optional): cabocha2ud 置き場. 省略時は環境変数 MONAKA_CABOCHA2UD_DIR、
            なければ ~/.cache/monaka/cabocha2ud.
        cabocha2ud_conf (str, optional): 変換の設定 (cabocha2ud の conf/<名前>_<unit>_args.yaml の「名前」か
            設定ファイルへのパス). Defaults to "bccwj".
    """

    def __init__(self, unit: Union[str, Sequence[str]] = ("suw", "luw"), cabocha2ud_dir: Optional[str] = None,
                 cabocha2ud_conf: str = "bccwj") -> None:
        from monaka.predictor import Cabocha2UDDepEncoder
        units = [unit] if isinstance(unit, str) else list(unit)
        if not units or any(u not in ("suw", "luw") for u in units):
            raise ValueError(f"unit must be 'suw', 'luw' or both: {unit}")
        self.units = units
        self.encoders = {u: Cabocha2UDDepEncoder(unit=u, cabocha2ud_dir=cabocha2ud_dir,
                                                 cabocha2ud_conf=cabocha2ud_conf) for u in units}

    def __call__(self, doc: Doc) -> Doc:
        return next(self.pipe([doc]))

    def pipe(self, docs: Iterable[Doc], batch_size: Optional[int] = None) -> Iterator[Doc]:
        docs = list(docs)
        targets = list()
        for i, doc in enumerate(docs):
            if doc._dep_raw is None:
                if len(doc) > 0:
                    raise ValueError("ud component requires dependency. add the 'dependency' component before 'ud'.")
                continue
            targets.append(i)
        if targets:
            data = [dict(docs[i]._dep_data(), sent_id=n) for n, i in enumerate(targets)]
            for unit in self.units:
                for i, out in zip(targets, self.encoders[unit].encode_batch(data)):
                    if out is None:
                        logger.warning(f"cabocha2ud could not convert ({unit}): {docs[i].text}")
                    docs[i].set_ud(unit, out)
        for doc in docs:
            yield doc


# ---------------------------------------------------------------------------
# パイプライン
# ---------------------------------------------------------------------------

class Pipeline:
    """短単位解析器と解析コンポーネントをつなぐパイプライン (spaCy の Language に相当)

    Args:
        tokenizer (SUWTokenizerComponent or Callable[[str], Doc], optional):
            短単位解析器. 省略時は MeCab + UniDic (dic, dic_dir で指定).
        dic (str, optional): 省略時の短単位解析器に用いる UniDic 辞書名またはパス. Defaults to "gendai".
        dic_dir (str, optional): 辞書置き場.
        device (str, optional): コンポーネント作成時の device の既定値. Defaults to "cpu".
        model_dir (str, optional): コンポーネント作成時の model_dir の既定値.
        batch_size (int, optional): :py:meth:`pipe` で一度にコンポーネントへ渡す文数. Defaults to 64.

    Example:
        >>> nlp = Pipeline(dic="wabun")
        >>> nlp.add_pipe("luw", model="bccwj_core_bigbird")
        >>> doc = nlp("今は昔竹取の翁といふものありけり")
    """

    def __init__(self, tokenizer: Optional[Callable[[str], Doc]] = None, dic: str = "gendai",
                 dic_dir: Optional[str] = None, device: str = "cpu", model_dir: Optional[str] = None,
                 batch_size: int = 64) -> None:
        self._tokenizer = tokenizer
        self._tokenizer_config = {"dic": dic, "dic_dir": dic_dir}
        self.device = device
        self.model_dir = model_dir
        self.batch_size = batch_size
        self._components: List[Tuple[str, Component]] = list()
        self._disabled: set = set()

    # --- tokenizer ---
    @property
    def tokenizer(self) -> Callable[[str], Doc]:
        """短単位解析器 (初回利用時に作成)"""
        if self._tokenizer is None:
            self._tokenizer = SUWTokenizerComponent(**self._tokenizer_config)
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value: Callable[[str], Doc]) -> None:
        self._tokenizer = value

    def make_doc(self, text: str) -> Doc:
        """短単位解析のみを行って Doc を作る"""
        return self.tokenizer(text)

    # --- コンポーネント管理 ---
    @property
    def pipe_names(self) -> List[str]:
        """有効なコンポーネント名の一覧 (処理順)"""
        return [n for n, _ in self._components if n not in self._disabled]

    @property
    def component_names(self) -> List[str]:
        """無効化されたものも含むコンポーネント名の一覧"""
        return [n for n, _ in self._components]

    @property
    def pipeline(self) -> List[Tuple[str, Component]]:
        return [(n, c) for n, c in self._components if n not in self._disabled]

    def has_pipe(self, name: str) -> bool:
        return name in self.component_names

    def get_pipe(self, name: str) -> Component:
        for n, c in self._components:
            if n == name:
                return c
        raise KeyError(f"no component '{name}'. available: {self.component_names}")

    def add_pipe(self, factory: Union[str, Component, Callable[[Doc], Doc]], name: Optional[str] = None,
                 before: Optional[str] = None, after: Optional[str] = None,
                 first: bool = False, last: bool = False, **config) -> Component:
        """コンポーネントを追加する

        Args:
            factory: 登録済みコンポーネント名 ("luw", "dependency", "luw_lemma" や
                :py:func:`component` で登録した名前)、コンポーネントのインスタンス、または Doc -> Doc の関数
            name: パイプライン内での名前 (省略時はコンポーネント名)
            before / after / first / last: 追加位置 (省略時は末尾)
            **config: コンポーネントの引数 (model, device, batch_size など)。
                device と model_dir は省略時に Pipeline の値を用いる。

        Returns:
            Component: 追加したコンポーネント
        """
        if isinstance(factory, str):
            if factory not in _FACTORIES:
                raise KeyError(f"unknown component '{factory}'. available: {sorted(_FACTORIES)}")
            cls = _FACTORIES[factory]
            if isinstance(cls, type):
                import inspect
                params = inspect.signature(cls.__init__).parameters
                for k, v in (("device", self.device), ("model_dir", self.model_dir)):
                    if k in params and k not in config:
                        config[k] = v
            comp = cls(**config)
            name = name or factory
        elif isinstance(factory, Component):
            if config:
                raise ValueError("config can be given only with a component name")
            comp = factory
            name = name or getattr(factory, "name", factory.__class__.__name__)
        elif callable(factory):
            name = name or getattr(factory, "__name__", "component")
            comp = _FunctionComponent(factory, name)
        else:
            raise TypeError(f"{factory} is not a component")

        if self.has_pipe(name):
            raise ValueError(f"component '{name}' already exists. pass another name with name=...")
        if sum([before is not None, after is not None, first, last]) > 1:
            raise ValueError("specify only one of before, after, first, last")

        names = self.component_names
        if first:
            pos = 0
        elif before is not None:
            pos = names.index(before) if before in names else self._missing(before)
        elif after is not None:
            pos = names.index(after) + 1 if after in names else self._missing(after)
        else:
            pos = len(names)
        self._components.insert(pos, (name, comp))
        return comp

    def _missing(self, name: str):
        raise KeyError(f"no component '{name}'. available: {self.component_names}")

    def remove_pipe(self, name: str) -> Component:
        comp = self.get_pipe(name)
        self._components = [(n, c) for n, c in self._components if n != name]
        self._disabled.discard(name)
        return comp

    def replace_pipe(self, name: str, factory: Union[str, Component, Callable[[Doc], Doc]], **config) -> Component:
        names = self.component_names
        if name not in names:
            self._missing(name)
        i = names.index(name)
        old = self._components.pop(i)
        try:
            comp = self.add_pipe(factory, name=name, **config)
        except Exception:
            self._components.insert(i, old)
            raise
        # add_pipe は末尾に追加するので元の位置へ戻す
        self._components.insert(i, self._components.pop())
        return comp

    def disable_pipe(self, name: str) -> None:
        self.get_pipe(name)
        self._disabled.add(name)

    def enable_pipe(self, name: str) -> None:
        self.get_pipe(name)
        self._disabled.discard(name)

    @contextlib.contextmanager
    def select_pipes(self, disable: Union[str, Iterable[str], None] = None, enable: Union[str, Iterable[str], None] = None):
        """with 文の間だけコンポーネントを無効化する

        >>> with nlp.select_pipes(disable="dependency"):
        ...     doc = nlp("今日はいい天気ですね")
        """
        if isinstance(disable, str):
            disable = [disable]
        if isinstance(enable, str):
            enable = [enable]
        if enable is not None:
            disable = [n for n in self.component_names if n not in set(enable)]
        disable = list(disable or [])
        for n in disable:
            self.get_pipe(n)
        before = set(self._disabled)
        self._disabled |= set(disable)
        try:
            yield self
        finally:
            self._disabled = before

    # --- 解析 ---
    def _to_doc(self, x: Union[str, Doc, List[str]]) -> Doc:
        if isinstance(x, Doc):
            return x
        if isinstance(x, str):
            return self.make_doc(x)
        if isinstance(x, (list, tuple)):  # 短単位分割済み
            return Doc(list(x))
        raise TypeError(f"input must be str, Doc or list of words: {type(x)}")

    def __call__(self, text: Union[str, Doc, List[str]], disable: Iterable[str] = ()) -> Doc:
        """1文を解析する

        Args:
            text: 文、短単位解析済みの :py:class:`Doc`、または短単位の表層形のリスト
            disable: この呼び出しでのみ無効にするコンポーネント名
        """
        doc = self._to_doc(text)
        disable = set(disable)
        for name, comp in self.pipeline:
            if name in disable:
                continue
            doc = comp(doc)
        return doc

    def pipe(self, texts: Iterable[Union[str, Doc, List[str]]], batch_size: Optional[int] = None,
             disable: Iterable[str] = ()) -> Iterator[Doc]:
        """複数文をまとめて解析する (各コンポーネントはバッチで推論する)

        Args:
            texts: 文 (または Doc) の列。ジェネレータでもよい
            batch_size: 一度にコンポーネントへ渡す文数 (省略時は Pipeline の batch_size)
            disable: 無効にするコンポーネント名

        Yields:
            Doc: 入力順の解析結果
        """
        disable = set(disable)
        size = batch_size or self.batch_size
        for chunk in _chunks(texts, size):
            docs: Iterable[Doc] = [self._to_doc(t) for t in chunk]
            for name, comp in self.pipeline:
                if name in disable:
                    continue
                docs = list(comp.pipe(docs))
            yield from docs

    def __repr__(self) -> str:
        return f"Pipeline(tokenizer={self._tokenizer_config}, pipes={self.pipe_names})"


def load(model: Union[str, List[str], None] = "bccwj_core_bigbird", dic: str = "gendai",
         dep_model: Optional[str] = None, lemma_model: Optional[str] = None,
         device: str = "cpu", dic_dir: Optional[str] = None, model_dir: Optional[str] = None,
         batch_size: int = 8, ud: Union[bool, str, Sequence[str]] = False) -> Pipeline:
    """標準的なパイプラインを作る

    短単位解析 (MeCab + UniDic) -> 長単位・文節 ("luw") -> [文節係り受け ("dependency")] -> [長単位語彙素 ("luw_lemma")]
    -> [UD 変換 ("ud")]

    Args:
        model: 長単位・文節解析モデル名またはパス (None の場合は短単位解析のみ). Defaults to "bccwj_core_bigbird".
        dic: UniDic 辞書名またはパス. Defaults to "gendai".
        dep_model: 係り受け解析モデル (省略時は係り受け解析を行わない). 複数指定するとアンサンブルする.
        lemma_model: 長単位語彙素推定モデル (省略時は推定を行わない).
        device: "cpu" または GPU 番号. Defaults to "cpu".
        dic_dir: 辞書置き場. 省略時は環境変数 MONAKA_DIC_DIR、なければ ~/.cache/monaka.
        model_dir: モデル置き場. 省略時は環境変数 MONAKA_MODEL_DIR、なければ ~/.cache/monaka.
        batch_size: 推論時のバッチサイズ. Defaults to 8.
        ud: UD 形式に変換する ("ud" コンポーネントを加える。dep_model が必要)。True なら短単位と長単位、
            "suw" / "luw" ならその単位のみ. Defaults to False.

    Returns:
        Pipeline: パイプライン
    """
    nlp = Pipeline(dic=dic, dic_dir=dic_dir, device=device, model_dir=model_dir)
    if model is not None:
        nlp.add_pipe("luw", model=model, batch_size=batch_size)
    if dep_model is not None:
        nlp.add_pipe("dependency", model=dep_model, batch_size=batch_size)
    if lemma_model is not None:
        nlp.add_pipe("luw_lemma", model=lemma_model)
    if ud:
        if dep_model is None:
            raise ValueError("ud requires dep_model")
        nlp.add_pipe("ud", unit=("suw", "luw") if ud is True else ud)
    return nlp


def to_conllu(docs: Iterable[Doc], unit: str = "suw", cabocha2ud_dir: Optional[str] = None,
              cabocha2ud_conf: str = "bccwj", sent_ids: Optional[Sequence[Any]] = None,
              worker=None, timeout: Optional[float] = None) -> List[Optional[str]]:
    """係り受け解析を行った複数の文を、cabocha2ud でまとめて UD 形式 (CoNLL-U) に変換する

    :py:meth:`Doc.format` の "conllu" と同じ変換を、cabocha2ud を 1 回だけ実行して行う。

    Args:
        docs: 係り受け解析を行った Doc
        unit: 語の単位。"suw" (短単位) か "luw" (長単位). Defaults to "suw".
        cabocha2ud_dir: cabocha2ud 置き場 (変換規則 conf/ を置くフォルダ。clone したフォルダも指定可). 省略時は環境変数 MONAKA_CABOCHA2UD_DIR、
            なければ ~/.cache/monaka/cabocha2ud.
        cabocha2ud_conf: 変換の設定 (cabocha2ud の conf/<名前>_<unit>_args.yaml の「名前」か設定ファイルへのパス).
            Defaults to "bccwj" (BCCWJ 用の規則).
        sent_ids: 出力の sent_id (省略時は 0 からの通し番号)
        worker: 常駐させた cabocha2ud (:py:class:`~monaka.ud_util.Cabocha2UDWorker`)。何度も変換する場合に速い
        timeout: worker を使う場合に、変換を待つ秒数

    Returns:
        List[Optional[str]]: 文ごとの UD 形式のテキスト。係り受け解析の対象にならなかった文
        (空文など) や、cabocha2ud が変換しなかった文は None
    """
    from monaka.predictor import Cabocha2UDDepEncoder
    docs = list(docs)
    if sent_ids is None:
        sent_ids = list(range(len(docs)))
    if len(sent_ids) != len(docs):
        raise ValueError(f"length of sent_ids ({len(sent_ids)}) and docs ({len(docs)}) differ")
    enc = Cabocha2UDDepEncoder(unit=unit, cabocha2ud_dir=cabocha2ud_dir, cabocha2ud_conf=cabocha2ud_conf,
                               worker=worker, timeout=timeout)
    targets, data = list(), list()
    for i, (doc, sid) in enumerate(zip(docs, sent_ids)):
        if doc._dep_raw is None:
            continue
        d = doc._dep_data()
        d["sent_id"] = sid
        targets.append(i)
        data.append(d)
    res: List[Optional[str]] = [None] * len(docs)
    for i, out in zip(targets, enc.encode_batch(data)):
        res[i] = out
    return res
