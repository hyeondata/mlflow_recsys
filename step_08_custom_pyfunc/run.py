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

print("\n완료!")
print("pyfunc을 사용하면 어떤 커스텀 로직도 MLflow 모델로 패키징할 수 있습니다.")
