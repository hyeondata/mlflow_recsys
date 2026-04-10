"""
Step 05 - Model Logging & Loading
==================================
모델을 MLflow 포맷으로 저장하고, run_id URI로 다시 불러와 추론합니다.

배울 것:
- mlflow.sklearn.log_model(model, name)    : sklearn 모델 저장 (name 파라미터)
- mlflow.sklearn.load_model(model_uri)     : URI로 sklearn 모델 로드
- mlflow.pyfunc.load_model(model_uri)      : 범용 로드 (flavor 무관)
- run.info.artifact_uri                    : artifact 루트 URI
- URI 형식 이해:
    runs:/<run_id>/model         → run ID로 직접 참조
    models:/<name>/Production    → 레지스트리 스테이지로 참조
    file:///path/to/mlruns/...   → 로컬 파일 절대 경로
- mlflow.sklearn.save_model(model, path)   : 로컬에만 저장 (run 없이)
- mlflow.models.Model.load(path)           : MLmodel 메타데이터 로드

주의: mlflow 3.x에서 artifact_path → name 파라미터로 변경됨

시나리오:
  KNeighborsRegressor 기반 user-based CF 모델을 저장한 뒤,
  새로운 세션처럼 run_id만 알고 있는 상황에서 모델을 로드해
  특정 유저의 평점을 예측합니다.
"""

import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from mlflow.models import Model, infer_signature
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import normalize

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_model_logging")

# ── 데이터 준비 ───────────────────────────────────────────────────────────────
np.random.seed(21)
n_users, n_items = 60, 40

ratings = np.random.choice([0, 0, 0, 1, 2, 3, 4, 5], size=(n_users, n_items))

# 유저 feature: 평점 행렬 정규화
X = normalize(ratings.astype(float), norm="l2")

# 타겟: 유저별 평균 평점
y = np.array([
    ratings[u][ratings[u] > 0].mean() if (ratings[u] > 0).any() else 3.0
    for u in range(n_users)
])

# ── 1. 모델 학습 및 저장 ──────────────────────────────────────────────────────
print("=" * 55)
print("1단계: 모델 학습 및 mlflow.sklearn.log_model() 저장")
print("=" * 55)

with mlflow.start_run(run_name="knn_cf_train") as run:
    saved_run_id = run.info.run_id
    print(f"Run ID: {saved_run_id}")

    model = KNeighborsRegressor(n_neighbors=5, metric="cosine", algorithm="brute")
    model.fit(X, y)
    preds = model.predict(X)

    sig = infer_signature(X, preds)

    mlflow.log_params({
        "n_neighbors": 5,
        "metric": "cosine",
        "n_users": n_users,
        "n_items": n_items,
    })
    mlflow.log_metric("train_rmse", float(np.sqrt(np.mean((y - preds) ** 2))))

    # ── mlflow.sklearn.log_model() ────────────────────────────────────────────
    # MLflow 3.x: artifact_path → name 파라미터 (하위 호환을 위해 artifact_path도 동작)
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",          # 저장 위치 이름
        signature=sig,
        input_example=X[:3],
    )

    # artifact URI 확인
    artifact_root = run.info.artifact_uri
    print(f"Artifact URI  : {artifact_root}")
    print(f"runs:/ URI    : runs:/{saved_run_id}/model")


# ── 2. mlflow.sklearn.load_model() 로드 ──────────────────────────────────────
print("\n" + "=" * 55)
print("2단계: mlflow.sklearn.load_model()로 로드")
print("=" * 55)

loaded_sklearn = mlflow.sklearn.load_model(f"runs:/{saved_run_id}/model")
print(f"로드된 모델 타입  : {type(loaded_sklearn)}")
print(f"모델 파라미터     : {loaded_sklearn.get_params()}")

# sklearn 모델로 직접 추론
test_preds = loaded_sklearn.predict(X[:5])
print(f"예측 평점 (상위 5명): {test_preds.round(3)}")


# ── 3. mlflow.pyfunc.load_model() 로드 (범용) ────────────────────────────────
print("\n" + "=" * 55)
print("3단계: mlflow.pyfunc.load_model()로 범용 로드")
print("       (sklearn이든 pytorch든 같은 인터페이스로 로드)")
print("=" * 55)

# pyfunc은 predict() 인터페이스를 통일: 어떤 flavor든 같은 방식으로 사용
pyfunc_model = mlflow.pyfunc.load_model(f"runs:/{saved_run_id}/model")
print(f"pyfunc 모델 타입  : {type(pyfunc_model)}")

# pyfunc.predict()는 pandas DataFrame 또는 numpy array 입력 가능
import pandas as pd
test_df = pd.DataFrame(X[:5], columns=[f"f{i}" for i in range(n_items)])
pyfunc_preds = pyfunc_model.predict(test_df)
print(f"pyfunc 예측 결과  : {pyfunc_preds[:5]}")


# ── 4. 로드된 모델로 추천 생성 ────────────────────────────────────────────────
print("\n" + "=" * 55)
print("4단계: 로드된 모델로 유저 추천 점수 예측")
print("=" * 55)

# 전체 유저에 대해 평균 평점 예측 (서빙 시뮬레이션)
all_preds = loaded_sklearn.predict(X)
top_users = np.argsort(all_preds)[::-1][:5]
print("예측 평균 평점 상위 5명 유저:")
for u in top_users:
    print(f"  유저 {u:3d}: 예측 평점 = {all_preds[u]:.3f}  실제 = {y[u]:.3f}")


# ── 5. mlflow.models.Model 메타데이터 확인 ───────────────────────────────────
print("\n" + "=" * 55)
print("5단계: MLmodel 메타데이터 확인")
print("=" * 55)

local_path = mlflow.artifacts.download_artifacts(f"runs:/{saved_run_id}/model")
meta = Model.load(local_path)
print(f"MLflow version  : {meta.mlflow_version}")
print(f"Flavors         : {list(meta.flavors.keys())}")
if meta.signature:
    print(f"입력 스키마     : {meta.signature.inputs}")
    print(f"출력 스키마     : {meta.signature.outputs}")


# ── 6. mlflow.sklearn.save_model() — run 없이 로컬 저장 ─────────────────────
print("\n" + "=" * 55)
print("6단계: save_model() — run 없이 로컬 파일로만 저장")
print("=" * 55)

import tempfile, os
with tempfile.TemporaryDirectory() as tmpdir:
    save_path = os.path.join(tmpdir, "knn_local")
    mlflow.sklearn.save_model(model, save_path)
    print(f"로컬 저장 경로: {save_path}")
    print(f"저장된 파일  : {os.listdir(save_path)}")
    # 로컬 경로로도 로드 가능
    reloaded = mlflow.sklearn.load_model(save_path)
    print(f"로컬 로드 확인: {type(reloaded)}")

print("\n완료! runs:/ URI 형식으로 어디서든 모델을 참조할 수 있습니다.")
