"""
Step 08 - Custom PyFunc Model
==============================
표준 MLflow flavor가 없는 커스텀 로직을 mlflow.pyfunc으로 패키징합니다.

배울 것:
- mlflow.pyfunc.PythonModel          : 커스텀 모델의 기반 클래스
  - load_context(context)            : 초기화 시 한 번 호출 (파일/모델 로드)
  - predict(context, model_input)    : 추론 호출마다 실행
- mlflow.pyfunc.log_model(
      artifact_path,
      python_model,
      artifacts,          ← {"key": "로컬 파일 경로"} 형식
      pip_requirements,   ← 의존성 목록
      input_example,
  )
- context.artifacts["key"]           : load_context에서 파일 경로 접근
- mlflow.pyfunc.load_model()         : 동일 인터페이스로 로드

왜 pyfunc인가?
  - PyTorch, 직접 구현 알고리즘, 전처리+후처리가 붙은 복잡한 파이프라인
  - 사전 계산된 행렬/임베딩 등을 artifact로 함께 패키징할 때
  - 모든 MLflow serving 인프라를 그대로 활용 가능

시나리오:
  아이템 간 코사인 유사도 행렬을 사전 계산해 .npy로 저장하고,
  이를 pyfunc artifact로 패키징합니다.
  predict()는 아이템 ID를 받아 유사 아이템 상위 K개를 반환합니다.
"""

import os
import tempfile
import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_pyfunc")

# ── 1. 사전 계산: 아이템 임베딩 & 유사도 행렬 ────────────────────────────────
np.random.seed(55)
n_items = 50
n_dims  = 20  # 아이템 임베딩 차원

# 각 아이템을 임베딩 벡터로 표현 (실제에서는 학습된 임베딩)
item_embeddings = np.random.randn(n_items, n_dims)
norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
item_embeddings_norm = item_embeddings / (norms + 1e-8)

# 코사인 유사도 행렬 (n_items × n_items)
similarity_matrix = item_embeddings_norm @ item_embeddings_norm.T
np.fill_diagonal(similarity_matrix, -1)  # 자기 자신 제외

print(f"아이템 수     : {n_items}")
print(f"임베딩 차원   : {n_dims}")
print(f"유사도 행렬 shape: {similarity_matrix.shape}")


# ── 2. PythonModel 정의 ───────────────────────────────────────────────────────
class ItemBasedCF(mlflow.pyfunc.PythonModel):
    """
    아이템 기반 협업 필터링 추천 모델.

    predict() 입력: DataFrame with columns ["item_id", "top_k"]
    predict() 출력: DataFrame with columns ["item_id", "similar_item_id", "score"]
    """

    def load_context(self, context):
        """
        모델이 로드될 때 한 번 실행됩니다.
        context.artifacts["key"]로 저장된 파일 경로에 접근합니다.
        """
        sim_path = context.artifacts["similarity_matrix"]
        emb_path = context.artifacts["item_embeddings"]

        self.similarity = np.load(sim_path)
        self.embeddings = np.load(emb_path)
        self.n_items = self.similarity.shape[0]
        print(f"[load_context] 유사도 행렬 로드 완료: {self.similarity.shape}")

    def predict(self, context, model_input):
        """
        model_input: pandas DataFrame
          - "item_id" (int): 추천 기준 아이템
          - "top_k"   (int): 반환할 유사 아이템 수
        반환값: pandas DataFrame
          - "item_id", "similar_item_id", "score"
        """
        results = []
        for _, row in model_input.iterrows():
            item_id = int(row["item_id"])
            top_k   = int(row.get("top_k", 5))

            if item_id < 0 or item_id >= self.n_items:
                continue

            sim_scores = self.similarity[item_id]
            top_indices = np.argsort(sim_scores)[::-1][:top_k]

            for rank, similar_id in enumerate(top_indices):
                results.append({
                    "item_id":         item_id,
                    "similar_item_id": int(similar_id),
                    "score":           float(sim_scores[similar_id]),
                    "rank":            rank + 1,
                })

        return pd.DataFrame(results)


# ── 3. artifact 파일들을 임시 디렉토리에 저장 ─────────────────────────────────
with tempfile.TemporaryDirectory() as tmpdir:
    sim_path = os.path.join(tmpdir, "similarity_matrix.npy")
    emb_path = os.path.join(tmpdir, "item_embeddings.npy")

    np.save(sim_path, similarity_matrix)
    np.save(emb_path, item_embeddings_norm)
    print(f"\n임시 저장: {sim_path}")
    print(f"임시 저장: {emb_path}")

    # ── 4. pyfunc 모델 로깅 ───────────────────────────────────────────────────
    input_example = pd.DataFrame([
        {"item_id": 0, "top_k": 3},
        {"item_id": 5, "top_k": 3},
    ])

    with mlflow.start_run(run_name="item_cf_pyfunc") as run:
        saved_run_id = run.info.run_id
        mlflow.log_params({
            "n_items": n_items,
            "n_dims":  n_dims,
            "algorithm": "item_based_cosine",
        })

        mlflow.pyfunc.log_model(
            artifact_path="item_cf_model",
            python_model=ItemBasedCF(),
            artifacts={
                # key: pyfunc 내부에서 context.artifacts["key"]로 접근
                "similarity_matrix": sim_path,
                "item_embeddings":   emb_path,
            },
            pip_requirements=[
                "numpy>=1.24.0",
                "pandas>=2.0.0",
            ],
            input_example=input_example,
        )

        mlflow.log_metric("n_items_indexed", n_items)
        print(f"\nRun ID: {saved_run_id}")
        print("pyfunc 모델 저장 완료")


# ── 5. 로드 & 추론 ───────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("5단계: 로드 & 추론")
print("=" * 55)

loaded = mlflow.pyfunc.load_model(f"runs:/{saved_run_id}/item_cf_model")
print(f"로드된 모델 타입: {type(loaded)}")

# 추론 요청
query = pd.DataFrame([
    {"item_id": 0,  "top_k": 5},
    {"item_id": 10, "top_k": 3},
    {"item_id": 25, "top_k": 4},
])

results = loaded.predict(query)
print("\n추천 결과:")
print(results.to_string(index=False))

print("\n[기본 pyfunc 완료]")
print("=" * 55)


# ═══════════════════════════════════════════════════════════════════════════
# 분기 확장: PyTorch 모델을 pyfunc으로 래핑
# ═══════════════════════════════════════════════════════════════════════════
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
    print(f"\n[분기] PyTorch {torch.__version__} 감지 → PyTorch pyfunc 섹션 실행")
except ImportError:
    HAS_TORCH = False
    print("\n[분기] PyTorch 없음 → PyTorch pyfunc 섹션 건너뜀")
    print("       설치: pip install torch")

if HAS_TORCH:
    print("\n" + "=" * 55)
    print("6단계: PyTorch 모델을 pyfunc으로 래핑")
    print("       (mlflow.pytorch 대신 pyfunc: 전처리 + 후처리 일체화)")
    print("=" * 55)

    # ── PyTorch NCF 모델 정의 ─────────────────────────────────────────────
    class TinyNCF(nn.Module):
        """간단한 Neural CF: 유저+아이템 임베딩 → 평점"""
        def __init__(self, n_users, n_items, n_factors=8):
            super().__init__()
            self.user_emb = nn.Embedding(n_users, n_factors)
            self.item_emb = nn.Embedding(n_items, n_factors)
            self.fc = nn.Linear(n_factors * 2, 1)

        def forward(self, u, i):
            x = torch.cat([self.user_emb(u), self.item_emb(i)], dim=1)
            return self.fc(x).squeeze(1)

    # 빠른 학습
    torch_n_users, torch_n_items = 30, 20
    torch_model = TinyNCF(torch_n_users, torch_n_items)
    optimizer = torch.optim.Adam(torch_model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    for _ in range(50):
        u = torch.randint(0, torch_n_users, (64,))
        i = torch.randint(0, torch_n_items, (64,))
        r = (torch.rand(64) * 4 + 1)
        loss = criterion(torch_model(u, i), r)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    torch_model.eval()

    # ── PyTorch를 pyfunc으로 래핑하는 이유 ─────────────────────────────────
    # mlflow.pytorch.log_model()은 모델 자체만 저장하지만,
    # pyfunc으로 래핑하면:
    #   1) 전처리(user_id → tensor) / 후처리(tensor → DataFrame) 포함
    #   2) 표준 predict(DataFrame) 인터페이스 제공
    #   3) 다른 flavor의 모델과 동일한 방식으로 서빙 가능

    class PyTorchNCFWrapper(mlflow.pyfunc.PythonModel):
        """
        PyTorch NCF 모델을 DataFrame 인터페이스로 래핑합니다.
        predict() 입력: DataFrame {"user_id": [...], "top_k": [...]}
        predict() 출력: DataFrame {"user_id", "item_id", "score", "rank"}
        """

        def load_context(self, context):
            import torch, json
            import torch.nn as nn

            # 저장된 모델 상태와 config를 로드
            model_path = context.artifacts["torch_model_weights"]
            with open(context.artifacts["model_config"]) as f:
                cfg = json.load(f)
            n_users = cfg["n_users"]
            n_items = cfg["n_items"]

            class _NCF(nn.Module):
                def __init__(self, n_u, n_i, f=8):
                    super().__init__()
                    self.user_emb = nn.Embedding(n_u, f)
                    self.item_emb = nn.Embedding(n_i, f)
                    self.fc = nn.Linear(f * 2, 1)
                def forward(self, u, i):
                    x = torch.cat([self.user_emb(u), self.item_emb(i)], dim=1)
                    return self.fc(x).squeeze(1)

            self.model = _NCF(n_users, n_items)
            self.model.load_state_dict(torch.load(model_path, weights_only=True))
            self.model.eval()
            self.n_items = n_items

        def predict(self, context, model_input):
            import torch
            import numpy as np
            import pandas as pd

            results = []
            for _, row in model_input.iterrows():
                user_id = int(row["user_id"])
                top_k   = int(row.get("top_k", 5))

                # 해당 유저에 대해 모든 아이템 점수 예측
                u_tensor = torch.LongTensor([user_id] * self.n_items)
                i_tensor = torch.LongTensor(list(range(self.n_items)))

                with torch.no_grad():
                    scores = self.model(u_tensor, i_tensor).numpy()

                top_indices = np.argsort(scores)[::-1][:top_k]
                for rank, item_id in enumerate(top_indices, 1):
                    results.append({
                        "user_id": user_id,
                        "item_id": int(item_id),
                        "score":   float(scores[item_id]),
                        "rank":    rank,
                    })

            return pd.DataFrame(results)

    # 모델 가중치 + config를 artifact로 저장
    with tempfile.TemporaryDirectory() as tmpdir:
        import json as _json
        weights_path = os.path.join(tmpdir, "ncf_weights.pt")
        config_path  = os.path.join(tmpdir, "model_config.json")
        torch.save(torch_model.state_dict(), weights_path)
        with open(config_path, "w") as f:
            _json.dump({"n_users": torch_n_users, "n_items": torch_n_items, "n_factors": 8}, f)

        query_df = pd.DataFrame([{"user_id": 0, "top_k": 5}])

        with mlflow.start_run(run_name="pytorch_pyfunc") as run:
            torch_pyfunc_run_id = run.info.run_id
            mlflow.set_tag("framework", "pytorch+pyfunc")

            mlflow.pyfunc.log_model(
                artifact_path="ncf_model",
                python_model=PyTorchNCFWrapper(),
                artifacts={
                    "torch_model_weights": weights_path,
                    "model_config":        config_path,  # JSON 파일로 n_users/n_items 전달
                },
                pip_requirements=["torch>=2.0", "numpy>=1.24", "pandas>=2.0"],
                input_example=query_df,
            )
            mlflow.log_params({"n_users": torch_n_users, "n_items": torch_n_items,
                               "n_factors": 8})
            print(f"  저장: runs:/{torch_pyfunc_run_id}/ncf_model")

        # 로드 & 추론
        loaded_ncf = mlflow.pyfunc.load_model(
            f"runs:/{torch_pyfunc_run_id}/ncf_model"
        )
        result = loaded_ncf.predict(pd.DataFrame([
            {"user_id": 0, "top_k": 3},
            {"user_id": 5, "top_k": 3},
        ]))
        print("\n  PyTorch NCF pyfunc 추천 결과:")
        print(result.to_string(index=False))

    print("\n  [PyTorch pyfunc 완료]")


# ═══════════════════════════════════════════════════════════════════════════
# 분기 확장: HuggingFace 모델을 pyfunc으로 래핑
# ═══════════════════════════════════════════════════════════════════════════
try:
    import transformers
    HAS_HF = True and HAS_TORCH
    if HAS_HF:
        print(f"\n[분기] transformers {transformers.__version__} 감지 → HF pyfunc 섹션 실행")
    else:
        print("\n[분기] transformers 있지만 torch 없음 → HF pyfunc 건너뜀")
except ImportError:
    HAS_HF = False
    print("\n[분기] transformers 없음 → HF pyfunc 섹션 건너뜀")
    print("       설치: pip install transformers tokenizers")

if HAS_HF:
    print("\n" + "=" * 55)
    print("7단계: HuggingFace 모델을 pyfunc으로 래핑")
    print("       (임베딩 추출 → 유사도 검색 → 추천 결과)")
    print("=" * 55)

    import json
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordPieceTrainer

    # tiny BERT 생성 (네트워크 없이 로컬에서)
    ITEM_TEXTS = [
        "action adventure thriller",
        "romantic comedy drama",
        "science fiction space",
        "horror mystery suspense",
        "animated family kids",
    ]

    def _build_tiny_bert(tmpdir):
        tok_base = Tokenizer(WordPiece(unk_token="[UNK]"))
        tok_base.pre_tokenizer = Whitespace()
        trainer = WordPieceTrainer(
            vocab_size=300,
            special_tokens=["[UNK]","[PAD]","[CLS]","[SEP]","[MASK]"]
        )
        tok_base.train_from_iterator(ITEM_TEXTS, trainer=trainer)
        tok_path = os.path.join(tmpdir, "tok.json")
        tok_base.save(tok_path)
        hf_tok = PreTrainedTokenizerFast(
            tokenizer_file=tok_path,
            unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
        )
        cfg = BertConfig(
            vocab_size=len(hf_tok), hidden_size=32,
            num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, max_position_embeddings=64,
        )
        bert = BertModel(cfg)
        model_dir = os.path.join(tmpdir, "tiny_bert")
        bert.save_pretrained(model_dir)
        hf_tok.save_pretrained(model_dir)
        return model_dir

    class HFEmbeddingRecsys(mlflow.pyfunc.PythonModel):
        """
        HF BERT 임베딩을 사용한 콘텐츠 필터링 pyfunc.
        predict() 입력: DataFrame {"query_text": [...], "top_k": [...]}
        """

        def load_context(self, context):
            import numpy as np, json, torch
            from transformers import pipeline as hf_pipeline

            self.pipe = hf_pipeline(
                "feature-extraction",
                model=context.artifacts["hf_model"],
                tokenizer=context.artifacts["hf_model"],
                device="cpu", truncation=True, max_length=32,
            )
            self.item_embs = np.load(context.artifacts["item_embeddings"])
            with open(context.artifacts["item_texts"]) as f:
                self.items = json.load(f)

        def _embed(self, text):
            import numpy as np
            raw = np.array(self.pipe(text, truncation=True)[0])  # (tokens, dim)
            emb = raw[0]  # CLS
            norm = np.linalg.norm(emb)
            return emb / (norm + 1e-8)

        def predict(self, context, model_input):
            import numpy as np, pandas as pd
            rows = []
            for _, r in model_input.iterrows():
                q_emb = self._embed(str(r["query_text"]))
                sims  = self.item_embs @ q_emb
                top_k = int(r.get("top_k", 3))
                for rank, idx in enumerate(np.argsort(sims)[::-1][:top_k], 1):
                    rows.append({"query": r["query_text"], "rank": rank,
                                 "item_id": int(idx), "sim": float(sims[idx]),
                                 "item_text": self.items[idx]})
            return pd.DataFrame(rows)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = _build_tiny_bert(tmpdir)

        # 아이템 임베딩 사전 계산
        from transformers import pipeline as hf_pipeline
        feat_pipe = hf_pipeline("feature-extraction", model=model_dir,
                                 tokenizer=model_dir, device="cpu",
                                 truncation=True, max_length=32)
        embs = np.array([
            np.array(feat_pipe(t)[0])[0] /
            (np.linalg.norm(np.array(feat_pipe(t)[0])[0]) + 1e-8)
            for t in ITEM_TEXTS
        ])

        emb_path   = os.path.join(tmpdir, "item_embs.npy")
        texts_path = os.path.join(tmpdir, "item_texts.json")
        np.save(emb_path, embs)
        with open(texts_path, "w") as f:
            json.dump(ITEM_TEXTS, f)

        input_ex = pd.DataFrame([{"query_text": "action movie", "top_k": 2}])

        with mlflow.start_run(run_name="hf_pyfunc") as run:
            hf_pyfunc_run_id = run.info.run_id
            mlflow.set_tag("framework", "huggingface+pyfunc")
            mlflow.pyfunc.log_model(
                artifact_path="hf_recsys",
                python_model=HFEmbeddingRecsys(),
                artifacts={
                    "hf_model":         model_dir,
                    "item_embeddings":  emb_path,
                    "item_texts":       texts_path,
                },
                pip_requirements=["transformers>=4.0","torch>=2.0",
                                   "numpy>=1.24","pandas>=2.0"],
                input_example=input_ex,
            )
            print(f"  저장: runs:/{hf_pyfunc_run_id}/hf_recsys")

        loaded_hf = mlflow.pyfunc.load_model(
            f"runs:/{hf_pyfunc_run_id}/hf_recsys"
        )
        result = loaded_hf.predict(pd.DataFrame([
            {"query_text": "action adventure", "top_k": 3},
        ]))
        print("\n  HuggingFace pyfunc 추천 결과:")
        print(result.to_string(index=False))

    print("\n  [HuggingFace pyfunc 완료]")

print("\n" + "=" * 55)
print("전체 완료!")
print("=" * 55)
print("pyfunc은 sklearn / PyTorch / HuggingFace 어떤 모델도")
print("동일한 predict(DataFrame) 인터페이스로 래핑할 수 있습니다.")
print("MLflow UI > recsys_pyfunc experiment에서 모든 run을 비교하세요.")
