# -*- coding: utf-8 -*-
"""学習済みモデルの ONNX への書き出し・int8 量子化と、ONNX Runtime による推論

長単位・文節境界解析モデル (:py:class:`~monaka.predictor.EnsemblePredictor`) と
文節係り受け解析モデル (:py:class:`~monaka.predictor.DepPredictor`) を、アンサンブルの
全モデルを含む1つの ONNX ファイルに書き出す。書き出したフォルダはモデル名として
そのまま指定でき、 ``model.onnx`` があれば推論器は torch の代わりに ONNX Runtime で推論する。

書き出しの例::

    monaka_cli export-onnx bccwj_core_bigbird ~/.cache/monaka/bccwj_core_bigbird_onnx_int8 --int8
    monaka_cli export-onnx dep_bccwj_bert_attn ~/.cache/monaka/dep_bccwj_bert_attn_onnx_int8 --int8 --dep

    monaka -m bccwj_core_bigbird_onnx_int8 今日はいい天気ですね --dep-model dep_bccwj_bert_attn_onnx_int8

モデルの forward は、単語・文節ごとの集約 (pooling) を入力の長さに応じた Python のループで
行っており、そのままでは ONNX に書き出せない。そこで集約を行列演算に置き換えた
同じ計算のグラフ (:py:class:`LUWGraph`, :py:class:`DepGraph`) を作って書き出す。
元のモデルとの出力の差は :py:func:`export_luw` / :py:func:`export_dep` の中で確認する。

Note:
    BigBird は入力が短い場合 (704 サブワード以下) に block sparse attention から通常の attention に
    自動で切り替わる。ONNX には通常の attention で書き出すため、それより長い入力では
    torch での推論と結果が変わる可能性がある。
"""

import os
import json
import glob
import shutil

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: ONNX モデルのファイル名
ONNX_FILE = "model.onnx"
#: 書き出し情報のファイル名
ONNX_META_FILE = "onnx.json"


def has_onnx(model_dir: str) -> bool:
    """モデルフォルダに ONNX モデルがあるか"""
    return os.path.isfile(os.path.join(model_dir, ONNX_FILE))


# ---------------------------------------------------------------------------
# ONNX 書き出し用のグラフ (torch)
# ---------------------------------------------------------------------------

def _membership(ids, n):
    """ids (batch, seq) の各位置が 0..n-1 のどれに属するかを表す 0/1 行列 (batch, n, seq)"""
    import torch
    idx = torch.arange(n, device=ids.device).view(1, -1, 1)
    return (ids.unsqueeze(1) == idx)


def _pool(name: str, x, ids, n, attention=None):
    """x (batch, seq, hidden) を ids でまとめる (batch, n, hidden)

    元のモデルは「属さない位置を 0 にしたテンソル」に対して集約するため、それと同じ結果になるように計算する。
    """
    import torch
    m = _membership(ids, n)  # batch, n, seq
    mf = m.to(x.dtype)
    if name == "sum":
        return torch.bmm(mf, x)
    if name == "mean":
        return torch.bmm(mf, x) / x.size(1)
    if name == "max":
        return (x.unsqueeze(1) * mf.unsqueeze(-1)).amax(dim=2)
    if name == "attention":
        # 属さない位置も 0 ベクトルとして softmax に参加する (重みは W(0) = bias)
        logit = attention.W(x).squeeze(-1)  # batch, seq
        bias = attention.W.bias.view(1, 1, 1)
        logits = torch.where(m, logit.unsqueeze(1), bias)  # batch, n, seq
        w = torch.softmax(logits, dim=-1) * mf
        return torch.bmm(w, x)
    raise ValueError(f"unsupported pooling for ONNX export: {name}")


def _biaffine(layer, x, y):
    """:py:class:`~monaka.module.Biaffine` と同じ計算を行列積で行う

    元の実装の einsum ('bxi,oij,byj->boxy') は、ONNX Runtime では呼び出しのたびに
    重み (n_out x n_in x n_in) の並べ替えが起き、入力が短くても時間がかかるため。
    """
    import torch
    if layer.bias_x:
        x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
    if layer.bias_y:
        y = torch.cat((y, torch.ones_like(y[..., :1])), -1)
    xw = torch.matmul(x.unsqueeze(1), layer.weight)  # batch, n_out, seq, n_in
    s = torch.matmul(xw, y.unsqueeze(1).transpose(-1, -2))  # batch, n_out, seq, seq
    return s.squeeze(1) if layer.n_out == 1 else s


def _pooling_name(pooling: str, names=("max", "sum", "mean")) -> str:
    # model.py と同じ判定順 (それ以外は attention)
    for n in names:
        if n in pooling:
            return n
    return "attention"


def _luw_graph_class():
    import torch
    import torch.nn as nn

    class LUWGraph(nn.Module):
        """長単位・文節境界解析モデル (WordTagging / SeqTagging) のアンサンブルを1つのグラフにしたもの

        出力は各モデルの logit の和 (推論器は argmax と順位しか使わないため平均と同じ結果になる)。
        """

        def __init__(self, models: Sequence[nn.Module], model_name: str) -> None:
            super().__init__()
            if model_name not in ("WordTagging", "SeqTagging"):
                raise ValueError(f"model {model_name} is not supported for ONNX export")
            self.models = nn.ModuleList(models)
            self.model_name = model_name
            # WordTagging は mean に対応していない (model.py では attention になる)
            self.pooling = [_pooling_name(m.pooling_name, ("max", "sum")) if model_name == "WordTagging" else None
                            for m in models]

        def forward(self, input_ids, word_ids, pos_ids):
            out = 0.
            for m, pooling in zip(self.models, self.pooling):
                h = m.m_lm(input_ids)
                if self.model_name == "WordTagging":
                    n = pos_ids.size(-1) if m.m_pos_emb is not None else word_ids.max() + 1
                    h = _pool(pooling, h, word_ids, n, m.pooling if pooling == "attention" else None)
                if m.m_pos_emb is not None:
                    h = torch.cat((h, m.m_pos_emb(pos_ids)), dim=-1)
                out = out + m.m_out(h)
            return out

    return LUWGraph


def _dep_graph_class():
    import torch
    import torch.nn as nn

    class DepGraph(nn.Module):
        """文節係り受け解析モデル (ChunkDep) のアンサンブルを1つのグラフにしたもの

        出力は :py:meth:`~monaka.predictor.DepPredictor.forward` と同じ
        (係り先は softmax の平均、係り受け関係と語のラベルは logit の平均)。
        """

        def __init__(self, models: Sequence[nn.Module]) -> None:
            super().__init__()
            for m in models:
                if m.m_lm is None:
                    raise ValueError("dependency models without a language model are not supported for ONNX export")
            self.models = nn.ModuleList(models)
            self.word_pooling = [_pooling_name(m.word_pooling_name) for m in models]
            self.chunk_pooling = [_pooling_name(m.chunk_pooling_name) for m in models]

        def forward(self, input_ids, word_ids, chunk_ids, pos_ids):
            dep_prob, deprel, word = 0., 0., 0.
            n_chunk = chunk_ids.max() + 1
            for m, wp, cp in zip(self.models, self.word_pooling, self.chunk_pooling):
                h = m.m_lm(input_ids)
                n_word = pos_ids.size(-1) if m.m_pos_emb is not None else word_ids.max() + 1
                h = _pool(wp, h, word_ids, n_word, m.word_pooling if wp == "attention" else None)
                if m.m_pos_emb is not None:
                    h = torch.cat((h, m.m_pos_emb(pos_ids)), dim=-1)
                feats = _pool(cp, h, chunk_ids, n_chunk, m.chunk_pooling if cp == "attention" else None)
                head = m.m_head(feats)
                dep = m.m_dep(feats)
                dep_prob = dep_prob + torch.softmax(_biaffine(m.m_depnd, head, dep), dim=-1)
                deprel = deprel + _biaffine(m.m_deprel, head, dep)
                word = word + m.m_word(h)
            n = len(self.models)
            return dep_prob / n, deprel / n, word / n

    return DepGraph


def _use_full_attention(models) -> None:
    """BigBird を通常の attention に固定する (短い入力では torch でも自動でそうなる)"""
    for m in models:
        lm = getattr(getattr(m, "m_lm", None), "lm", None)
        if lm is not None and getattr(lm.config, "attention_type", None) == "block_sparse":
            lm.set_attention_type("original_full")


# ---------------------------------------------------------------------------
# 書き出し
# ---------------------------------------------------------------------------

def _copy_meta(src_dir: str, out_dir: str, files: Sequence[str]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for f in files:
        p = os.path.join(src_dir, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(out_dir, f))


def _export(graph, args, input_names, output_names, dynamic_axes, path: str, ref=None) -> None:
    """graph を ONNX に書き出し、ONNX Runtime での出力が ref (torch の出力) と一致するかを確かめる"""
    import torch
    graph.eval()
    with torch.no_grad():
        torch.onnx.export(graph, args, path, input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=17, do_constant_folding=True, dynamo=False)
    if ref is None:
        return
    if not isinstance(ref, (tuple, list)):
        ref = (ref,)
    sess = _session(path)
    outs = sess.run(None, {n: a.detach().cpu().numpy().astype(np.int64) for n, a in zip(input_names, args)})
    for name, r, o in zip(output_names, ref, outs):
        _check(f"{name} (ONNX Runtime)", r, torch.from_numpy(o))


def quantize(src: str, dst: str) -> None:
    """ONNX モデルを int8 に動的量子化する (重みを int8 にし、活性は実行時に量子化する)"""
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = dst + ".pre.onnx"
    try:
        quant_pre_process(src, pre, skip_symbolic_shape=True)
    except Exception:  # 前処理に失敗しても量子化はできる
        shutil.copy(src, pre)
    try:
        quantize_dynamic(pre, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    finally:
        if os.path.exists(pre):
            os.remove(pre)


def _finish(tmp_path: str, out_dir: str, int8: bool, meta: Dict) -> str:
    path = os.path.join(out_dir, ONNX_FILE)
    if int8:
        quantize(tmp_path, path)
        os.remove(tmp_path)
    else:
        shutil.move(tmp_path, path)
    meta["int8"] = int8
    with open(os.path.join(out_dir, ONNX_META_FILE), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return path


def export_luw(model_dirs: List[str], out_dir: str, int8: bool = False, sample: Optional[List[str]] = None,
               dic: str = "gendai", dic_dir: Optional[str] = None) -> str:
    """長単位・文節境界解析モデル (アンサンブル可) を ONNX に書き出す

    Args:
        model_dirs: モデルフォルダのリスト (複数の場合はアンサンブル)
        out_dir: 書き出し先のフォルダ (モデル名として使える)
        int8: int8 に量子化する
        sample: 書き出しと検証に使う文 (省略時は既定の例文)
        dic: 例文の短単位解析に使う UniDic 辞書
        dic_dir: 辞書置き場

    Returns:
        str: 書き出した ONNX ファイルへのパス
    """
    import torch
    from monaka.predictor import EnsemblePredictor
    pred = EnsemblePredictor(model_dirs, device="cpu")
    _use_full_attention(pred.models)
    graph = _luw_graph_class()(pred.models, pred.config["model_name"])

    batch = _luw_batch(pred, sample or _SAMPLES, dic, dic_dir)
    with torch.no_grad():
        ref = sum(m(*batch) for m in pred.models)
        got = graph(*batch)
    _check("luw", ref, got)

    _copy_meta(model_dirs[0], out_dir, ["config.json", "labels.json", "pos.json"])
    tmp = os.path.join(out_dir, "model.fp32.tmp.onnx")
    _export(graph, batch, ["input_ids", "word_ids", "pos_ids"], ["logits"],
            {"input_ids": {0: "batch", 1: "subwords"}, "word_ids": {0: "batch", 1: "subwords"},
             "pos_ids": {0: "batch", 1: "words"}, "logits": {0: "batch", 1: "words"}}, tmp, ref=ref)
    return _finish(tmp, out_dir, int8, {"type": "luw", "members": [os.path.basename(os.path.normpath(d)) for d in model_dirs]})


def export_dep(model_dirs: List[str], out_dir: str, int8: bool = False, sample: Optional[List[str]] = None,
               luw_model_dirs: Optional[List[str]] = None, dic: str = "gendai", dic_dir: Optional[str] = None) -> str:
    """文節係り受け解析モデル (アンサンブル可) を ONNX に書き出す

    Args:
        model_dirs: モデルフォルダのリスト (複数の場合はアンサンブル)
        out_dir: 書き出し先のフォルダ (モデル名として使える)
        int8: int8 に量子化する
        sample: 書き出しと検証に使う文 (省略時は既定の例文)
        luw_model_dirs: 例文の文節区切りに使う長単位・文節解析モデル (省略時は bccwj_core_bigbird)
        dic: 例文の短単位解析に使う UniDic 辞書
        dic_dir: 辞書置き場

    Returns:
        str: 書き出した ONNX ファイルへのパス
    """
    import torch
    from monaka.predictor import DepPredictor
    pred = DepPredictor(model_dirs)
    graph = _dep_graph_class()(pred.models)

    batch = _dep_batch(pred, sample or _SAMPLES, luw_model_dirs, dic, dic_dir)
    with torch.no_grad():
        ref = pred.forward(*batch, None)
        got = graph(*batch)
    for name, r, g in zip(("dep", "deprel", "word"), ref, got):
        _check(name, r, g)

    _copy_meta(pred.model_dir, out_dir, ["config.json", "labels.json", "pos.json", "rels.json", "wlsp_dic.json"])
    tmp = os.path.join(out_dir, "model.fp32.tmp.onnx")
    _export(graph, batch, ["input_ids", "word_ids", "chunk_ids", "pos_ids"], ["dep_prob", "deprel", "word"],
            {"input_ids": {0: "batch", 1: "subwords"}, "word_ids": {0: "batch", 1: "subwords"},
             "chunk_ids": {0: "batch", 1: "words"}, "pos_ids": {0: "batch", 1: "words"},
             "dep_prob": {0: "batch", 1: "chunks", 2: "chunks"}, "deprel": {0: "batch", 2: "chunks", 3: "chunks"},
             "word": {0: "batch", 1: "words"}}, tmp, ref=ref)
    return _finish(tmp, out_dir, int8, {"type": "dep", "members": [os.path.basename(os.path.normpath(d)) for d in pred.model_dirs]})


_SAMPLES = [
    "今日はいい天気ですね。",
    "国立国語研究所は日本語の研究を行う大学共同利用機関法人人間文化研究機構の機関です。",
]


def _check(name: str, ref, got, tol: float = 1e-3) -> None:
    diff = (ref - got).abs().max().item()
    if diff > tol:
        raise RuntimeError(f"ONNX graph output ({name}) differs from the original model: max diff {diff}")


def _luw_batch(pred, sentences: List[str], dic: str, dic_dir: Optional[str]):
    """EnsemblePredictor.predict と同じ手順で、モデルへの入力を作る"""
    import torch
    from torch.utils.data import DataLoader
    from torch.nn.utils.rnn import pad_sequence
    from monaka.dataset import LUWJsonLDataset
    from monaka.predictor import SUWTokenizer
    tok = SUWTokenizer.by_name("mecab")(dic=dic, dic_path=dic_dir)
    data = [tok.tokenize(s) for s in sentences]
    opts = dict(pred.dataeset_options, store_all=True)
    ds = LUWJsonLDataset(data, **opts)
    b = next(iter(DataLoader(ds, batch_size=len(data), collate_fn=LUWJsonLDataset.collate_function)))
    input_ids = pad_sequence(b["input_ids"], batch_first=True, padding_value=ds.pad_token_id)
    word_ids = pad_sequence([torch.LongTensor(js.word_ids()) for js in b["subwords"]], batch_first=True, padding_value=-1)
    pos_ids = pad_sequence(b["pos_ids"], batch_first=True, padding_value=1)
    return input_ids, word_ids, pos_ids


def _dep_batch(pred, sentences: List[str], luw_model_dirs, dic: str, dic_dir: Optional[str]):
    """DepPredictor.predict と同じ手順で、モデルへの入力を作る (文節区切りは長単位モデルで求める)"""
    import torch
    from torch.utils.data import DataLoader
    from torch.nn.utils.rnn import pad_sequence
    from monaka import dsl
    from monaka.dataset import ChunkDepJsonLDataset
    from monaka.predictor import DepDecoder
    nlp = dsl.load(luw_model_dirs or "bccwj_core_bigbird", dic=dic, dic_dir=dic_dir)
    lines = list()
    for i, doc in enumerate(nlp.pipe(sentences)):
        lines.append(json.dumps({"sent_id": i, "text": doc.text, "tokens": list(doc._words), "pos": list(doc._pos),
                                 "bid": doc._chunk_index(), "bunsetsu": [b.text for b in doc.bunsetsu],
                                 "wlsp": ["_"] * len(doc)}, ensure_ascii=False))
    decoder = DepDecoder.by_name("jsonl")()
    data = [decoder(l) for l in lines]
    opts = dict(pred.dataeset_options, store_all=True)
    ds = ChunkDepJsonLDataset(data, **opts)
    b = next(iter(DataLoader(ds, batch_size=len(data), collate_fn=ChunkDepJsonLDataset.collate_function)))
    input_ids = pad_sequence(b["input_ids"], batch_first=True, padding_value=ds.pad_token_id)
    word_ids = pad_sequence([torch.LongTensor(js.word_ids()) for js in b["subwords"]], batch_first=True, padding_value=-1)
    chunk_ids = pad_sequence(b["chunk_ids"], batch_first=True, padding_value=-1)
    pos_ids = pad_sequence(b["pos_ids"], batch_first=True, padding_value=1)
    return input_ids, word_ids, chunk_ids, pos_ids


# ---------------------------------------------------------------------------
# ONNX Runtime による推論
# ---------------------------------------------------------------------------

def _session(path: str, threads: Optional[int] = None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    threads = threads or int(os.environ.get("MONAKA_ONNX_THREADS", "0"))
    if threads > 0:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


class _OnnxModel:
    """torch のモデルの代わりに推論器から呼ばれる ONNX モデル (to(), eval() は何もしない)"""

    def __init__(self, model_dir: str) -> None:
        self.path = os.path.join(model_dir, ONNX_FILE)
        self.session = _session(self.path)

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    @staticmethod
    def _np(t):
        return t.detach().cpu().numpy().astype(np.int64)


class OnnxLUWModel(_OnnxModel):
    """長単位・文節境界解析の ONNX モデル。 ``model(input_ids, word_ids, pos_ids)`` で logit (の和) を返す"""

    def __call__(self, input_ids, word_ids, pos_ids, *args, **kwargs):
        import torch
        out, = self.session.run(None, {"input_ids": self._np(input_ids), "word_ids": self._np(word_ids),
                                       "pos_ids": self._np(pos_ids)})
        return torch.from_numpy(out)


class OnnxDepModel(_OnnxModel):
    """文節係り受け解析の ONNX モデル。 :py:meth:`~monaka.predictor.DepPredictor.forward` と同じ出力を返す"""

    def __call__(self, input_ids, word_ids, chunk_ids, pos_ids, *args, **kwargs) -> Tuple:
        import torch
        outs = self.session.run(None, {"input_ids": self._np(input_ids), "word_ids": self._np(word_ids),
                                       "chunk_ids": self._np(chunk_ids), "pos_ids": self._np(pos_ids)})
        return tuple(torch.from_numpy(o) for o in outs)
