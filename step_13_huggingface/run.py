"""
Step 13 - HuggingFace Transformers + MLflow
=============================================
HuggingFace 모델을 MLflow로 저장하고 서빙하는 방법을 배웁니다.

배울 것:
- mlflow.transformers.log_model(transformers_model, name)  : HF pipeline 저장
- mlflow.transformers.load_model(uri)                      : pipeline 로드
- mlflow.transformers.save_model(path, transformers_model) : 로컬 저장
- mlflow.pyfunc.log_model()로 HF 모델을 커스텀 래핑
- HuggingFace pipeline 타입별 MLflow 연동:
    feature-extraction → 텍스트 임베딩
    text-classification → 감성 분류
    text-generation     → 텍스트 생성 (인터넷 필요 시 pretrained)

분기(Branch) 전략:
  ┌─ transformers 설치됨
  │    ├─ 인터넷 연결 가능 → pretrained 모델 (예: distilbert) 다운로드
  │    └─ 인터넷 없음     → 로컬 생성 tiny 모델 (랜덤 가중치)
  └─ transformers 없음 → mlflow.sklearn으로 대체 시연
       설치: pip install transformers tokenizers

시나리오:
  아이템(영화) 설명 텍스트를 임베딩으로 변환해 아이템 간 유사도를 계산하는
  텍스트 기반 콘텐츠 필터링 모델을 MLflow로 관리합니다.
"""

import os
import tempfile
import numpy as np
import mlflow
import mlflow.pyfunc
import mlflow.sklearn

# ── 라이브러리 분기 감지 ─────────────────────────────────────────────────────
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import transformers
    from transformers import pipeline as hf_pipeline, PreTrainedTokenizerFast
    import mlflow.transformers
    HAS_HF = True
    print(f"[분기] transformers {transformers.__version__} 감지")
    if HAS_TORCH:
        print(f"       + PyTorch {torch.__version__} → 전체 기능 실행")
    else:
        print("       PyTorch 없음 → tokenizer-only 모드")
        print("       설치: pip install torch")
except ImportError:
    HAS_HF = False
    print("[분기] transformers 없음 → sklearn 대체 경로 실행")
    print("       설치: pip install transformers tokenizers")

def _check_internet():
    """HuggingFace Hub 접근 가능 여부 확인"""
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=3)
        return True
    except Exception:
        return False

HAS_INTERNET = _check_internet()
print(f"[분기] HuggingFace Hub 접근: {'가능' if HAS_INTERNET else '불가 → 로컬 생성 모델 사용'}")

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_huggingface")

# ── 공통: 아이템 텍스트 데이터 ────────────────────────────────────────────────
ITEM_DESCRIPTIONS = [
    "action movie with explosions and car chases",
    "romantic comedy about falling in love",
    "science fiction film exploring artificial intelligence",
    "thriller with psychological horror elements",
    "historical drama about world war events",
    "animated family movie with colorful characters",
    "documentary about wildlife and nature",
    "crime mystery with detective solving puzzles",
    "superhero movie with special effects",
    "indie film with deep character development",
]
N_ITEMS = len(ITEM_DESCRIPTIONS)


# ═══════════════════════════════════════════════════════════════════════════
# 분기 A: HuggingFace + mlflow.transformers (transformers + torch 설치 시)
# ═══════════════════════════════════════════════════════════════════════════
if HAS_HF and HAS_TORCH:
    print("\n" + "=" * 65)
    print("분기 A: HuggingFace + mlflow.transformers")
    print("=" * 65)

    # ── 모델 준비: pretrained 또는 로컬 생성 ─────────────────────────────
    def build_local_bert_pipeline():
        """인터넷 없이 tiny BERT 모델을 로컬에서 생성합니다."""
        from transformers import BertConfig, BertModel
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.trainers import WordPieceTrainer

        tokenizer_base = Tokenizer(WordPiece(unk_token="[UNK]"))
        tokenizer_base.pre_tokenizer = Whitespace()
        trainer = WordPieceTrainer(
            vocab_size=500,
            special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"],
        )
        # 모든 아이템 텍스트로 tokenizer 학습
        tokenizer_base.train_from_iterator(ITEM_DESCRIPTIONS, trainer=trainer)

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_path = os.path.join(tmpdir, "tokenizer.json")
            tokenizer_base.save(tok_path)
            hf_tok = PreTrainedTokenizerFast(
                tokenizer_file=tok_path,
                unk_token="[UNK]", pad_token="[PAD]",
                cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
            )
            config = BertConfig(
                vocab_size=len(hf_tok),
                hidden_size=64, num_hidden_layers=2,
                num_attention_heads=4, intermediate_size=128,
                max_position_embeddings=128,
            )
            bert = BertModel(config)
            model_dir = os.path.join(tmpdir, "tiny_bert")
            bert.save_pretrained(model_dir)
            hf_tok.save_pretrained(model_dir)

            # 임시 디렉토리가 사라지기 전에 영구 경로에 복사
            import shutil
            perm_dir = tempfile.mkdtemp(prefix="tiny_bert_")
            shutil.copytree(model_dir, os.path.join(perm_dir, "model"))
            return os.path.join(perm_dir, "model")

    if HAS_INTERNET:
        # 인터넷 가능: pretrained 모델 사용
        # (예시 — 실제 실행 시 네트워크 필요)
        MODEL_NAME_OR_PATH = "sentence-transformers/all-MiniLM-L6-v2"
        print(f"  pretrained 모델 사용: {MODEL_NAME_OR_PATH}")
    else:
        # 인터넷 불가: 로컬 tiny BERT 생성
        MODEL_NAME_OR_PATH = build_local_bert_pipeline()
        print(f"  로컬 tiny BERT 사용: {MODEL_NAME_OR_PATH}")

    # ── feature-extraction pipeline 생성 ──────────────────────────────────
    # feature-extraction: 텍스트 → 임베딩 벡터 (추천 시스템에 유용)
    feat_pipe = hf_pipeline(
        "feature-extraction",
        model=MODEL_NAME_OR_PATH,
        tokenizer=MODEL_NAME_OR_PATH,
        device="cpu",
        truncation=True,
        max_length=64,
    )
    print(f"  Pipeline 타입: {type(feat_pipe).__name__}")

    # 단일 텍스트 임베딩 테스트
    sample_emb = np.array(feat_pipe(ITEM_DESCRIPTIONS[0])[0])
    print(f"  임베딩 shape: {sample_emb.shape}")  # (tokens, hidden_dim)

    # ── mlflow.transformers.log_model() ──────────────────────────────────
    # transformers_model: HuggingFace pipeline 객체
    # artifact_path (구 API) → name (신 API)
    with mlflow.start_run(run_name="hf_feature_extractor") as run:
        hf_run_id = run.info.run_id
        mlflow.set_tags({
            "framework": "huggingface",
            "task": "feature-extraction",
            "model_source": "pretrained" if HAS_INTERNET else "local_tiny",
        })
        mlflow.log_params({
            "model": os.path.basename(MODEL_NAME_OR_PATH),
            "n_items": N_ITEMS,
        })

        mlflow.transformers.log_model(
            transformers_model=feat_pipe,
            artifact_path="feature_extractor",  # 신 API: name= 사용 가능
        )
        mlflow.log_metric("n_items_indexed", N_ITEMS)
        print(f"\n  Run ID: {hf_run_id}")
        print("  mlflow.transformers.log_model() 완료")

    # ── 로드 & 텍스트 기반 유사도 추천 ────────────────────────────────────
    print("\n  [로드] mlflow.transformers.load_model()")
    loaded_pipe = mlflow.transformers.load_model(
        f"runs:/{hf_run_id}/feature_extractor"
    )
    print(f"  로드된 pipeline 타입: {type(loaded_pipe).__name__}")

    # 모든 아이템을 임베딩으로 변환 (CLS 토큰 사용)
    item_embeddings = []
    for desc in ITEM_DESCRIPTIONS:
        emb = np.array(loaded_pipe(desc)[0])  # (tokens, dim)
        cls_emb = emb[0]                       # CLS 토큰 = 문장 표현
        item_embeddings.append(cls_emb)

    item_embeddings = np.array(item_embeddings)
    norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
    item_embeddings_norm = item_embeddings / (norms + 1e-8)

    # 코사인 유사도 기반 추천
    sim = item_embeddings_norm @ item_embeddings_norm.T

    print("\n  텍스트 기반 콘텐츠 필터링 추천:")
    for query_idx in [0, 2]:
        sim_scores = sim[query_idx].copy()
        sim_scores[query_idx] = -1   # 자기 자신 제외
        top3 = np.argsort(sim_scores)[::-1][:3]
        print(f"\n  쿼리: '{ITEM_DESCRIPTIONS[query_idx]}'")
        for rank, idx in enumerate(top3, 1):
            print(f"    {rank}. [{sim_scores[idx]:.3f}] {ITEM_DESCRIPTIONS[idx]}")

    print("\n  [분기 A 완료] mlflow.transformers 저장/로드 및 추천 성공")

    # 임시 디렉토리 정리
    if not HAS_INTERNET and os.path.exists(os.path.dirname(MODEL_NAME_OR_PATH)):
        import shutil
        shutil.rmtree(os.path.dirname(MODEL_NAME_OR_PATH), ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════
# 분기 B: mlflow.pyfunc으로 HF 모델 커스텀 래핑
#          (transformers 있지만 mlflow.transformers flavor가 맞지 않을 때)
# ═══════════════════════════════════════════════════════════════════════════
if HAS_HF and HAS_TORCH:
    print("\n" + "=" * 65)
    print("분기 B: HuggingFace 모델을 mlflow.pyfunc으로 커스텀 래핑")
    print("        (전처리 + 후처리 로직 포함)")
    print("=" * 65)

    import pandas as pd

    class TextSimilarityRecsys(mlflow.pyfunc.PythonModel):
        """
        HuggingFace 임베딩 기반 콘텐츠 필터링 pyfunc 모델.
        predict() 입력: DataFrame {"query_text": [...], "top_k": [...]}
        predict() 출력: DataFrame {"query", "rank", "item_id", "similarity", "item_text"}
        """

        def load_context(self, context):
            """저장된 아이템 임베딩 행렬과 아이템 목록을 로드합니다."""
            import numpy as np
            import json

            emb_path   = context.artifacts["item_embeddings"]
            items_path = context.artifacts["item_texts"]

            self.item_embeddings = np.load(emb_path)
            with open(items_path) as f:
                self.item_texts = json.load(f)

            # HuggingFace 모델 경로도 artifact로 저장된 경우 로드
            model_path = context.artifacts.get("hf_model_dir")
            if model_path:
                from transformers import pipeline as hf_pipeline
                self.pipe = hf_pipeline(
                    "feature-extraction",
                    model=model_path,
                    tokenizer=model_path,
                    device="cpu",
                    truncation=True,
                    max_length=64,
                )
            else:
                self.pipe = None

        def _embed(self, text):
            """텍스트를 CLS 임베딩으로 변환"""
            if self.pipe:
                emb = np.array(self.pipe(text)[0])[0]
            else:
                # 파이프라인 없을 때: 단어 기반 BOW 임베딩 fallback
                words = set(text.lower().split())
                emb = np.zeros(self.item_embeddings.shape[1])
                for i, item in enumerate(self.item_texts):
                    for w in words:
                        if w in item:
                            emb[i % len(emb)] += 1.0
            norm = np.linalg.norm(emb)
            return emb / (norm + 1e-8)

        def predict(self, context, model_input):
            import numpy as np
            import pandas as pd

            results = []
            for _, row in model_input.iterrows():
                query  = str(row["query_text"])
                top_k  = int(row.get("top_k", 3))

                q_emb = self._embed(query)
                sims  = self.item_embeddings @ q_emb   # 코사인 유사도

                top_indices = np.argsort(sims)[::-1][:top_k]
                for rank, idx in enumerate(top_indices, 1):
                    results.append({
                        "query":      query,
                        "rank":       rank,
                        "item_id":    int(idx),
                        "similarity": float(sims[idx]),
                        "item_text":  self.item_texts[idx],
                    })
            return pd.DataFrame(results)

    # 아이템 임베딩 사전 계산
    with tempfile.TemporaryDirectory() as tmpdir:
        # 아이템 임베딩 계산 (분기 A에서 만든 loaded_pipe 재사용)
        embeddings = np.array([
            np.array(loaded_pipe(desc)[0])[0] / (
                np.linalg.norm(np.array(loaded_pipe(desc)[0])[0]) + 1e-8
            )
            for desc in ITEM_DESCRIPTIONS
        ])

        emb_path   = os.path.join(tmpdir, "item_embeddings.npy")
        items_path = os.path.join(tmpdir, "item_texts.json")
        np.save(emb_path, embeddings)
        import json
        with open(items_path, "w") as f:
            json.dump(ITEM_DESCRIPTIONS, f)

        input_example = pd.DataFrame([
            {"query_text": "action adventure movie", "top_k": 3},
        ])

        with mlflow.start_run(run_name="hf_pyfunc_recsys") as run:
            pyfunc_run_id = run.info.run_id
            mlflow.set_tags({"framework": "huggingface+pyfunc", "task": "recsys"})

            mlflow.pyfunc.log_model(
                artifact_path="recsys_model",
                python_model=TextSimilarityRecsys(),
                artifacts={
                    "item_embeddings": emb_path,
                    "item_texts":      items_path,
                    # "hf_model_dir":  (모델 경로 — 로컬 모델이면 여기에 추가)
                },
                pip_requirements=["numpy>=1.24", "pandas>=2.0", "transformers>=4.0"],
                input_example=input_example,
            )
            mlflow.log_metric("n_items", N_ITEMS)
            print(f"  pyfunc 모델 저장: runs:/{pyfunc_run_id}/recsys_model")

        # 로드 & 추론
        loaded_recsys = mlflow.pyfunc.load_model(
            f"runs:/{pyfunc_run_id}/recsys_model"
        )
        query_df = pd.DataFrame([
            {"query_text": "action adventure with explosions", "top_k": 3},
            {"query_text": "romantic love story", "top_k": 2},
        ])
        results_df = loaded_recsys.predict(query_df)
        print("\n  pyfunc 추천 결과:")
        print(results_df.to_string(index=False))

    print("\n  [분기 B 완료]")


# ═══════════════════════════════════════════════════════════════════════════
# 분기 C: transformers 없음 → sklearn TF-IDF + mlflow.sklearn
# ═══════════════════════════════════════════════════════════════════════════
if not (HAS_HF and HAS_TORCH):
    print("\n" + "=" * 65)
    print("분기 C: sklearn TF-IDF 콘텐츠 필터링 (transformers 미설치 시 대체)")
    print("=" * 65)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    with mlflow.start_run(run_name="tfidf_content_filter") as run:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(ITEM_DESCRIPTIONS).toarray()

        sim = cosine_similarity(tfidf_matrix)
        mlflow.log_params({"method": "tfidf", "n_items": N_ITEMS,
                           "vocab_size": len(vectorizer.vocabulary_)})
        mlflow.set_tag("framework", "sklearn_tfidf")

        mlflow.sklearn.log_model(vectorizer, name="model")
        mlflow.log_metric("vocab_size", len(vectorizer.vocabulary_))

        print("  TF-IDF 콘텐츠 필터링 추천:")
        for qi in [0, 2]:
            scores = sim[qi].copy()
            scores[qi] = -1
            top3 = np.argsort(scores)[::-1][:3]
            print(f"\n  쿼리: '{ITEM_DESCRIPTIONS[qi]}'")
            for rank, idx in enumerate(top3, 1):
                print(f"    {rank}. [{scores[idx]:.3f}] {ITEM_DESCRIPTIONS[idx]}")

    print("  transformers가 설치되면 분기 A/B에서 딥러닝 임베딩을 사용할 수 있습니다.")
    print("  분기 C 완료]")

print("\n완료! 분기별 실행 결과를 MLflow UI에서 experiment로 비교해 보세요.")
print("  mlflow ui --port 5000 --backend-store-uri ../mlruns")
