"""
Step 06 - Model Signature
=========================
입력/출력 스키마를 명시하여 모델의 "계약"을 정의합니다.

배울 것:
- mlflow.models.infer_signature(inputs, outputs) : 데이터에서 스키마 자동 추론
- mlflow.models.ModelSignature               : 스키마 직접 정의
- mlflow.types.schema.Schema                 : 컬럼 스키마
- mlflow.types.schema.ColSpec                : 컬럼 하나의 타입/이름
- mlflow.types.schema.TensorSpec             : numpy array용 스키마
- log_model(..., signature=..., input_example=...) : 저장 시 스키마 포함
- 저장된 signature 확인 방법

Signature가 왜 중요한가?
  - 모델 서빙 시 잘못된 입력 타입/컬럼을 사전에 차단
  - MLflow UI에서 입력/출력 스펙 문서화
  - mlflow.evaluate() 및 serving API가 signature를 활용

시나리오:
  유저 행동 feature 벡터를 입력으로 받아 아이템 추천 점수를 출력하는
  모델의 입출력 스키마를 정의합니다.
"""

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature, ModelSignature
from mlflow.types.schema import Schema, ColSpec, TensorSpec
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_signature")

# ── 데이터 준비 ───────────────────────────────────────────────────────────────
np.random.seed(99)
n_samples = 200
feature_names = ["age", "n_clicks", "avg_session_min",
                 "n_purchases", "days_since_last_visit"]

X = pd.DataFrame({
    "age":                   np.random.randint(18, 65, n_samples).astype(float),
    "n_clicks":              np.random.poisson(20, n_samples).astype(float),
    "avg_session_min":       np.random.exponential(10, n_samples),
    "n_purchases":           np.random.poisson(3, n_samples).astype(float),
    "days_since_last_visit": np.random.randint(0, 30, n_samples).astype(float),
})
y = (X["n_clicks"] * 0.3
     + X["n_purchases"] * 0.5
     - X["days_since_last_visit"] * 0.2
     + np.random.randn(n_samples) * 0.5)
y = y.clip(1, 5)  # 평점 범위

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0)),
])
pipeline.fit(X, y)
preds = pipeline.predict(X)


# ────────────────────────────────────────────────────────────────────────────
# 방법 1: infer_signature() — 데이터에서 자동 추론 (가장 간편)
# ────────────────────────────────────────────────────────────────────────────
print("방법 1: infer_signature() 자동 추론")

# inputs: pandas DataFrame 또는 numpy array
# outputs: numpy array 또는 pandas Series
auto_signature = infer_signature(X, preds)
print(f"  입력 스키마 : {auto_signature.inputs}")
print(f"  출력 스키마 : {auto_signature.outputs}")

with mlflow.start_run(run_name="auto_signature"):
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        signature=auto_signature,        # ← signature 포함
        input_example=X.head(3),        # ← 입력 예시 (UI에서 확인 가능)
    )
    mlflow.log_params({"alpha": 1.0, "scaler": "standard"})
    mlflow.log_metric("train_rmse", float(np.sqrt(np.mean((y - preds)**2))))
    print("  저장 완료")


# ────────────────────────────────────────────────────────────────────────────
# 방법 2: ModelSignature 직접 정의 — 타입을 명시적으로 지정
# ────────────────────────────────────────────────────────────────────────────
print("\n방법 2: ModelSignature 직접 정의")

# ColSpec(type, name): 컬럼 하나의 타입과 이름
# 지원 타입: "double", "float", "long", "integer", "string", "boolean", "binary"
manual_inputs = Schema([
    ColSpec("double", "age"),
    ColSpec("double", "n_clicks"),
    ColSpec("double", "avg_session_min"),
    ColSpec("double", "n_purchases"),
    ColSpec("double", "days_since_last_visit"),
])
manual_outputs = Schema([
    ColSpec("double", "predicted_score"),
])
manual_signature = ModelSignature(inputs=manual_inputs, outputs=manual_outputs)
print(f"  입력 스키마 : {manual_signature.inputs}")
print(f"  출력 스키마 : {manual_signature.outputs}")

with mlflow.start_run(run_name="manual_signature"):
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        signature=manual_signature,
        input_example=X.head(3),
    )
    mlflow.log_metric("train_rmse", float(np.sqrt(np.mean((y - preds)**2))))
    print("  저장 완료")


# ────────────────────────────────────────────────────────────────────────────
# 방법 3: TensorSpec — numpy array 입력용
# ────────────────────────────────────────────────────────────────────────────
print("\n방법 3: TensorSpec (numpy array 입력)")

tensor_inputs = Schema([
    TensorSpec(np.dtype("float64"), (-1, 5), "user_features"),
])
tensor_outputs = Schema([
    TensorSpec(np.dtype("float64"), (-1,), "scores"),
])
tensor_signature = ModelSignature(inputs=tensor_inputs, outputs=tensor_outputs)
print(f"  입력 텐서 스키마 : {tensor_signature.inputs}")
print(f"  출력 텐서 스키마 : {tensor_signature.outputs}")

with mlflow.start_run(run_name="tensor_signature"):
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        signature=tensor_signature,
    )
    mlflow.log_metric("train_rmse", float(np.sqrt(np.mean((y - preds)**2))))
    print("  저장 완료")


# ────────────────────────────────────────────────────────────────────────────
# 저장된 signature 확인
# ────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("저장된 signature 불러와서 확인하기")
print("=" * 55)

from mlflow.models import Model

runs_df = mlflow.search_runs(
    experiment_names=["recsys_signature"],
    order_by=["start_time DESC"],
    max_results=3,
)

for _, row in runs_df.iterrows():
    run_id = row["run_id"]
    run_name = row.get("tags.mlflow.runName", run_id[:8])
    local = mlflow.artifacts.download_artifacts(f"runs:/{run_id}/model")
    meta = Model.load(local)
    sig = meta.signature
    if sig:
        print(f"\nRun: {run_name}")
        print(f"  입력: {sig.inputs}")
        print(f"  출력: {sig.outputs}")

print("\n완료! MLflow UI > Artifacts > model > MLmodel 파일에서 signature 확인 가능")
