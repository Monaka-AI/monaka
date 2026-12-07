# -*- coding: utf-8 -*-
"""入力を処理するトークナイザを定義するモジュール"""

import torch
import json
import torch.nn as nn
from typing import Dict
from registrable import Registrable
from transformers import BertTokenizerFast, AutoTokenizer


def load_auto_tokenizer(name: str, **kwargs):
    """AutoTokenizer でトークナイザを読み込み、配布元の tokenizer.json の前処理を復元する

    transformers 5 系では、トークナイザの正規化 (normalizer) や事前分割 (pre_tokenizer) を
    tokenizer.json からではなくクラス定義から組み立て直すようになった。
    例えば nlp-waseda/bigbird-base-japanese (AlbertTokenizer) では WhitespaceSplit が加わり、
    全角空白だけの短単位がサブワードを 1 つも持たなくなる。
    学習時 (transformers 4 系) と同じトークン化にするため、tokenizer.json があればその前処理に戻す。
    4 系では tokenizer.json がそのまま使われるので、この処理は結果を変えない。

    Args:
        name (str): トークナイザや言語モデルの名前、またはフォルダへのパス
        **kwargs: AutoTokenizer.from_pretrained に渡す引数

    Returns:
        Any: 読み込んだトークナイザ
    """
    lm_tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    backend = getattr(lm_tokenizer, "_tokenizer", None)
    if backend is None:  # tokenizers を使わない (Python 実装の) トークナイザ
        return lm_tokenizer
    from transformers.utils import cached_file
    path = cached_file(name, "tokenizer.json", _raise_exceptions_for_missing_entries=False,
                       _raise_exceptions_for_connection_errors=False)
    if path is None:
        return lm_tokenizer
    from tokenizers import Tokenizer as HFTokenizer
    original = HFTokenizer.from_file(path)
    backend.normalizer = original.normalizer
    backend.pre_tokenizer = original.pre_tokenizer
    backend.decoder = original.decoder
    return lm_tokenizer


class Tokenizer(Registrable):
    """Monakaで扱うトークナイザの基底クラス

    Args:
        lm_tokenizer (Any):
            トークナイザ本体
        add_special_tokens (bool):
            追加で特殊トークンを付与するか
    """

    def __init__(self, lm_tokenizer, add_special_tokens=False) -> None:
        self.lm_tokenizer = lm_tokenizer
        self.add_special_tokens = add_special_tokens
        self.pad_token_id = lm_tokenizer.pad_token_id
        super().__init__()

    def tokenize(self, words, max_length=None):
        """入力をトークン化する

        Args:
            words (List[str]):
                短単位語のリスト
            max_length (int, optional): 
                最大長. Defaults to None.

        Returns:
            Any: トークン列を含む出力結果
        """
        tokens = self.lm_tokenizer(words, is_split_into_words=True, add_special_tokens=self.add_special_tokens, max_length=max_length, truncation=True)
        return tokens
    

_TOKENIZER_CACHE: Dict = dict()


def get_tokenizer(_tokenizer_name: str, **config) -> Tokenizer:
    """トークナイザを作る (同じ名前・設定のものは使い回す)

    推論ではデータセットを呼び出しごとに作るため、そのたびにトークナイザを作ると
    Hugging Face Hub への問い合わせなどで1回あたり1秒以上かかる。トークナイザは作成後に状態を持たないので、
    プロセス内で共有する。

    Args:
        _tokenizer_name (str): トークナイザの登録名 (``Tokenizer.by_name`` に渡す名前)
        **config: トークナイザの引数 (``name`` などを含んでよい)
    """
    key = (_tokenizer_name, json.dumps(config, sort_keys=True, ensure_ascii=False, default=str))
    if key not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[key] = Tokenizer.by_name(_tokenizer_name)(**config)
    return _TOKENIZER_CACHE[key]


@Tokenizer.register("auto")
class AutoLMTokenizer(Tokenizer):
    """TransformersのAutoTokenizerで呼び出せるトークナイザー

    :py:class:`~Registrable` で呼び出す際はauto

    Args:
        name (str):
            トークナイザや言語モデルの名前
        add_special_tokens (bool):
            追加で特殊トークンを付与するか
    """
    
    def __init__(self, name: str, add_special_tokens=False, **kwargs) -> None:
        lm_tokenizer = load_auto_tokenizer(name)
        lm_tokenizer.clean_up_tokenization_spaces = False
        super().__init__(lm_tokenizer, add_special_tokens)


try:

    from transformers.models.bert_japanese.tokenization_bert_japanese import MecabTokenizer
    class MecabPreTokenizer(MecabTokenizer):
        """短単位語解析に事前にMeCabを使って解析するトークナイザ（ラッパー用）
        """

        def mecab_split(self,i,normalized_string):
            t=str(normalized_string)
            e=0
            z=[]
            for c in self.tokenize(t):
                s=t.find(c,e)
                e=e if s<0 else s+len(c)
                z.append((0,0) if s<0 else (s,e))
            out = [normalized_string[s:e] for s,e in z if e>0]
            if len(out) > 0:
                return out
            else:
                return [normalized_string]
        
        def pre_tokenize(self,pretok):
            pretok.split(self.mecab_split)


    class BertMecabTokenizerFast(BertTokenizerFast):
        """短単位語解析にMeCabを使って解析するトークナイザ（ラッパー）
        """

        def __init__(self, vocab_file, do_lower_case=False, tokenize_chinese_chars=False, clean_up_tokenization_spaces=False, **kwargs):
            from tokenizers.pre_tokenizers import PreTokenizer,BertPreTokenizer,Sequence
            super().__init__(vocab_file=vocab_file,do_lower_case=do_lower_case,tokenize_chinese_chars=tokenize_chinese_chars,clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)
            d=kwargs["mecab_kwargs"] if "mecab_kwargs" in kwargs else {"mecab_dic":"ipadic"}
            self._tokenizer.pre_tokenizer=Sequence([PreTokenizer.custom(MecabPreTokenizer(**d)),BertPreTokenizer()])


    @Tokenizer.register("bert-tohoku-ja")
    class BertMecabLMTokenizer(Tokenizer):
        """東北大BERT用の専用トークナイザ

        :py:class:`~Registrable` で呼び出す際は bert-tohoku-ja
        """

        def __init__(self, **kwargs) -> None:
            lm_tokenizer = BertMecabTokenizerFast.from_pretrained("cl-tohoku/bert-base-japanese-whole-word-masking")
            super().__init__(lm_tokenizer)


    class BertMecabTokenizerUnidicFast(BertTokenizerFast):

        def __init__(self, vocab_file, do_lower_case=False, tokenize_chinese_chars=False, clean_up_tokenization_spaces=False, **kwargs):
            from tokenizers.pre_tokenizers import PreTokenizer,BertPreTokenizer,Sequence
            super().__init__(vocab_file=vocab_file,do_lower_case=do_lower_case,tokenize_chinese_chars=tokenize_chinese_chars,clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)
            d=kwargs["mecab_kwargs"] if "mecab_kwargs" in kwargs else {"mecab_dic":"unidic"}
            self._tokenizer.pre_tokenizer=Sequence([PreTokenizer.custom(MecabPreTokenizer(**d)),BertPreTokenizer()])


    @Tokenizer.register("bert-tohoku-ja-unidic")
    class BertMecabLMTokenizer(Tokenizer):
        """東北大BERT(Large V2)用の専用トークナイザ

        :py:class:`~Registrable` で呼び出す際は bert-tohoku-ja-unidic
        """

        def __init__(self, **kwargs) -> None:
            lm_tokenizer = BertMecabTokenizerUnidicFast.from_pretrained("tohoku-nlp/bert-large-japanese-v2")
            super().__init__(lm_tokenizer)

except ImportError as e:
    # MeCab 系トークナイザ (bert-tohoku-ja など) は使えないが、他のトークナイザは動作させる
    import warnings
    warnings.warn(f"MeCab-based tokenizers are unavailable: {e}")


class wdict(dict):

    def __init__(self, word_id_key:str, *args):
        super().__init__(*args)
        self.word_id_key = word_id_key

    def word_ids(self):
        return self.get(self.word_id_key)

    

@Tokenizer.register("word")
class WordTokenizer(Tokenizer):
    """通常の単語埋め込みを	HuggingFace Transformersのトークナイザと同じ様に見せるトークナイザ
    
    :py:class:`~Registrable` で呼び出す際は word

    Args:
        pad_token (str): [PAD]トークンの文字列
        unk_token (str): [UNK]トークンの文字列
        token_dict (str): 辞書ファイル(JSON)へのパス
        add_special_tokens (bool):
            追加で特殊トークンを付与するか
    """

    def __init__(self, pad_token, unk_token, token_dict, add_special_tokens=False):
        with open(token_dict, encoding="utf-8") as f:
            self.token_dict = json.load(f)

        self.unk_token = unk_token

        class PsuedoTokenizer:

            def __init__(self, pad_token_id):
                self.pad_token_id = pad_token_id

        super().__init__(PsuedoTokenizer(pad_token), add_special_tokens)

    def tokenize(self, words, max_length=None):
        unk = self.token_dict[self.unk_token]
        r = {
            "input_ids": [self.token_dict.get(w, unk) for w in words],
            "wids": [i for i in range(len(words))]
        }
        return wdict("wids", r)