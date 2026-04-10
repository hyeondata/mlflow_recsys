"""
Step 07 - Model Registry
========================
모델을 중앙 레지스트리에 등록하고 버전/스테이지를 관리합니다.

배울 것:
- mlflow.register_model(model_uri, name)               : run에서 레지스트리 등록
- MlflowClient().create_registered_model(name)         : 빈 모델 엔트리 생성
- MlflowClient().create_model_version(name, source, run_id)
- MlflowClient().transition_model_version_stage(...)
    스테이지: "None" → "Staging" → "Production" → "Archived"
- MlflowClient().get_latest_versions(name, stages=[...])
- MlflowClient().set_registered_model_tag(name, key, value)
- MlflowClient().set_model_version_tag(name, version, key, value)
- MlflowClient().update_model_version(name, version, description=...)
- MlflowClient().update_registered_model(name, description=...)
- MlflowClient().delete_model_version(name, version)
- MlflowClient().search_registered_models()

시나리오:
  recsys_cf_model v1을 훈련해 Staging에 올리고,
  v2를 훈련해 성능이 더 좋으면 Production으로 프로모션,
  v1을 Archived로 전환합니다.
"""

import numpy as np
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_registry")

client = MlflowClient()
MODEL_NAME = "recsys_cf_model"

# ── 데이터 준비 ───────────────────────────────────────────────────────────────
np.random.seed(11)
n_users, n_items = 80, 40

ratings = np.random.choice([0, 0, 0, 1, 2, 3, 4, 5], size=(n_users, n_items))
X = normalize(ratings.astype(float), norm="l2")

# 각 유저의 "평균 평점"을 예측 타겟으로 사용 (간단한 proxy task)
y = np.array([ratings[u][ratings[u] > 0].mean() if (ratings[u] > 0).any() else 3.0
              for u in range(n_users)])

split = int(n_users * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]


def train_and_log(n_neighbors, run_name):
    """모델 훈련 + MLflow 기록, run_id와 RMSE 반환"""
    with mlflow.start_run(run_name=run_name) as run:
        model = KNeighborsRegressor(n_neighbors=n_neighbors, metric="cosine")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        mlflow.log_params({"n_neighbors": n_neighbors, "metric": "cosine"})
        mlflow.log_metric("test_rmse", rmse)

        sig = infer_signature(X_train, y_train)
        mlflow.sklearn.log_model(model, "model", signature=sig)

        return run.info.run_id, rmse


# ─────────────────────────────────────────────────────────────────────────────
# 1. 레지스트리에 모델 엔트리 생성
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("1단계: 레지스트리에 모델 엔트리 생성")
print("=" * 60)

try:
    reg = client.create_registered_model(
        MODEL_NAME,
        description="유저 기반 협업 필터링 모델 (KNN)",
        tags={"team": "recsys", "framework": "sklearn"},
    )
    print(f"생성됨: {reg.name}")
except mlflow.exceptions.MlflowException as e:
    if "already exists" in str(e):
        print(f"이미 존재하는 모델 사용: {MODEL_NAME}")
    else:
        raise


# ─────────────────────────────────────────────────────────────────────────────
# 2. v1 훈련 → Staging 등록
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2단계: v1 훈련 → Staging 등록")
print("=" * 60)

run_id_v1, rmse_v1 = train_and_log(n_neighbors=5, run_name="knn_v1_k5")
print(f"v1 Run ID : {run_id_v1}")
print(f"v1 RMSE   : {rmse_v1:.4f}")

# register_model(): run artifact를 레지스트리에 등록
mv1 = mlflow.register_model(
    model_uri=f"runs:/{run_id_v1}/model",
    name=MODEL_NAME,
)
print(f"등록된 버전: v{mv1.version}  상태: {mv1.status}")

# description 추가
client.update_model_version(
    name=MODEL_NAME,
    version=mv1.version,
    description=f"KNN k=5, RMSE={rmse_v1:.4f}",
)

# 버전 태그
client.set_model_version_tag(MODEL_NAME, mv1.version, "rmse", f"{rmse_v1:.4f}")

# Staging으로 전환
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=mv1.version,
    stage="Staging",
    archive_existing_versions=False,
)
print(f"v{mv1.version} → Staging 완료")


# ─────────────────────────────────────────────────────────────────────────────
# 3. v2 훈련 → Production 프로모션 (성능 비교 후)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3단계: v2 훈련 → Production 프로모션")
print("=" * 60)

run_id_v2, rmse_v2 = train_and_log(n_neighbors=10, run_name="knn_v2_k10")
print(f"v2 RMSE: {rmse_v2:.4f}  (v1: {rmse_v1:.4f})")

mv2 = mlflow.register_model(
    model_uri=f"runs:/{run_id_v2}/model",
    name=MODEL_NAME,
)
client.update_model_version(
    name=MODEL_NAME,
    version=mv2.version,
    description=f"KNN k=10, RMSE={rmse_v2:.4f}",
)
client.set_model_version_tag(MODEL_NAME, mv2.version, "rmse", f"{rmse_v2:.4f}")

# v2를 Production으로 (기존 Production이 있으면 자동으로 Archived)
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=mv2.version,
    stage="Production",
    archive_existing_versions=True,  # 기존 Production → Archived
)
print(f"v{mv2.version} → Production 완료")

# v1을 명시적으로 Archived로
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=mv1.version,
    stage="Archived",
)
print(f"v{mv1.version} → Archived 완료")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Production 모델 로드해서 추론
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4단계: Production 모델 로드해서 추론")
print("=" * 60)

prod_versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
if prod_versions:
    prod_ver = prod_versions[0]
    print(f"Production 버전: v{prod_ver.version}")
    print(f"Source run_id  : {prod_ver.run_id}")

    # models:/<name>/<stage> 형식 URI
    prod_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/Production")
    test_preds = prod_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    print(f"Production 모델 RMSE: {test_rmse:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. 레지스트리 현황 조회
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5단계: 레지스트리 현황 조회")
print("=" * 60)

for rm in client.search_registered_models():
    print(f"\n모델명: {rm.name}")
    print(f"  설명: {rm.description}")
    for ver in client.search_model_versions(f"name='{rm.name}'"):
        print(f"  v{ver.version}  stage={ver.current_stage:12s}  "
              f"run_id={ver.run_id[:8]}...  "
              f"desc={ver.description}")

print("\n완료! MLflow UI > Models 탭에서 버전 이력을 확인하세요.")
