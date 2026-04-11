"""
Step 11 - Full End-to-End Pipeline
====================================
지금까지 배운 모든 MLflow 개념을 하나의 파이프라인으로 통합합니다.

이 스크립트가 담는 흐름:
  1. 데이터 준비 + artifact 저장 (Step 03)
  2. autolog + 수동 logging 혼합 (Step 04)
  3. 모델 학습 + signature 포함 저장 (Step 05, 06)
  4. Model Registry 등록 → Production 승격 (Step 07)
  5. MLflow Projects API로 외부 스크립트 실행 (Step 10)
  6. Production 모델 로드 → 실시간 추천 서빙 시뮬레이션 (Step 05)
  7. mlflow.evaluate()로 최종 모델 평가 (최신 API)

최종 목표:
  이 파이프라인 하나를 돌리면 MLflow의 모든 핵심 기능을
  처음부터 끝까지 체험할 수 있습니다.
"""

import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
import mlflow.projects
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ── 공통 설정 ──────────────────────────────────────────────────────────────────
TRACKING_URI = "../mlruns"
EXPERIMENT   = "recsys_full_pipeline"
MODEL_NAME   = "recsys_production_model"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1: 데이터 준비
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("PHASE 1: 데이터 준비 및 EDA")
print("=" * 65)

np.random.seed(2024)
N_USERS, N_ITEMS = 120, 60

ratings_matrix = np.random.choice(
    [0, 0, 0, 1, 2, 3, 4, 5], size=(N_USERS, N_ITEMS)
)

# long-format DataFrame
rows = [(u, i, ratings_matrix[u, i])
        for u in range(N_USERS)
        for i in range(N_ITEMS)
        if ratings_matrix[u, i] > 0]
ratings_df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])

# Feature 행렬: 유저 행동 벡터
X_raw = normalize(ratings_matrix.astype(float), norm="l2")
y = np.array([
    ratings_matrix[u][ratings_matrix[u] > 0].mean()
    if (ratings_matrix[u] > 0).any() else 3.0
    for u in range(N_USERS)
])

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42
)

n_ratings  = len(ratings_df)
sparsity   = 1 - n_ratings / (N_USERS * N_ITEMS)
print(f"유저: {N_USERS}, 아이템: {N_ITEMS}, 평점: {n_ratings}, sparsity: {sparsity:.2%}")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2: 실험 실행 (autolog + 수동 logging)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 2: 모델 훈련 (autolog + 수동 logging 혼합)")
print("=" * 65)

mlflow.sklearn.autolog(log_models=False, log_input_examples=False, silent=True)

candidate_run_ids = {}

for n_neighbors in [5, 10, 15]:
    with mlflow.start_run(run_name=f"knn_k{n_neighbors}") as run:
        model = KNeighborsRegressor(n_neighbors=n_neighbors, metric="cosine")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, preds))

        # 수동으로 추가 메트릭 기록 (autolog가 놓친 것)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.set_tags({"algorithm": "knn", "phase": "candidate"})

        candidate_run_ids[n_neighbors] = (run.info.run_id, test_rmse)
        print(f"  KNN k={n_neighbors:2d}  test_rmse={test_rmse:.4f}")

mlflow.sklearn.autolog(disable=True)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3: 최적 모델 선택 및 저장 (signature + input_example 포함)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 3: 최적 모델 선택 → signature 포함 저장")
print("=" * 65)

best_k = min(candidate_run_ids, key=lambda k: candidate_run_ids[k][1])
best_rmse = candidate_run_ids[best_k][1]
print(f"최적: k={best_k}, RMSE={best_rmse:.4f}")

# 전체 데이터로 재훈련
final_model = KNeighborsRegressor(n_neighbors=best_k, metric="cosine")
final_model.fit(X_raw, y)
final_preds = final_model.predict(X_test)
final_rmse  = np.sqrt(mean_squared_error(y_test, final_preds))

sig = infer_signature(X_train, y_train)

with mlflow.start_run(run_name="final_model") as final_run:
    final_run_id = final_run.info.run_id

    mlflow.log_params({"n_neighbors": best_k, "metric": "cosine",
                       "training_set": "full"})
    mlflow.log_metrics({"test_rmse": final_rmse,
                        "best_cv_rmse": best_rmse})
    mlflow.set_tags({"algorithm": "knn", "phase": "final",
                     "champion": "true"})

    # Artifact: 데이터 요약 + 평가 플롯
    with tempfile.TemporaryDirectory() as tmpdir:
        ratings_df.to_csv(os.path.join(tmpdir, "ratings.csv"), index=False)
        mlflow.log_artifacts(tmpdir, artifact_path="data")

    # 평가 플롯
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, final_preds, alpha=0.5, color="steelblue")
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2)
    ax.set_xlabel("실제 평점")
    ax.set_ylabel("예측 평점")
    ax.set_title(f"예측 vs 실제 (RMSE={final_rmse:.4f})")
    mlflow.log_figure(fig, "plots/pred_vs_actual.png")
    plt.close(fig)

    mlflow.log_dict({"n_users": N_USERS, "n_items": N_ITEMS,
                     "n_ratings": n_ratings, "sparsity": sparsity},
                    "config.json")

    mlflow.sklearn.log_model(
        final_model, "model",
        signature=sig,
        input_example=X_test[:3],
    )

    print(f"Run ID: {final_run_id}  RMSE: {final_rmse:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4: Model Registry → Production
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 4: Model Registry → Production 등록")
print("=" * 65)

try:
    client.create_registered_model(
        MODEL_NAME,
        description="추천 시스템 KNN 협업 필터링 모델",
        tags={"project": "recsys_full_pipeline"},
    )
except mlflow.exceptions.MlflowException:
    pass

mv = mlflow.register_model(f"runs:/{final_run_id}/model", MODEL_NAME)
client.update_model_version(
    MODEL_NAME, mv.version,
    description=f"k={best_k}, cosine, RMSE={final_rmse:.4f}"
)
client.set_model_version_tag(MODEL_NAME, mv.version, "rmse", f"{final_rmse:.4f}")
client.transition_model_version_stage(
    MODEL_NAME, mv.version, "Production", archive_existing_versions=True
)
print(f"{MODEL_NAME} v{mv.version} → Production 완료")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5: MLflow Projects API로 외부 훈련 실행
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 5: MLflow Projects API 실행 (step_10_mlflow_projects)")
print("=" * 65)

projects_dir = os.path.join(os.path.dirname(__file__), "../step_10_mlflow_projects")
projects_dir = os.path.abspath(projects_dir)

if os.path.exists(os.path.join(projects_dir, "MLproject")):
    result = mlflow.projects.run(
        uri=projects_dir,
        entry_point="main",
        parameters={
            "n_factors":     10,
            "learning_rate": 0.01,
            "n_epochs":      20,
            "reg_lambda":    0.1,
        },
        experiment_name=EXPERIMENT,   # projects run이 기록될 experiment
        env_manager="local",          # 현재 환경 그대로 사용 (새 venv 생성 없음)
    )
    print(f"Projects run_id: {result.run_id}  (완료)")
else:
    print("  (step_10 디렉토리를 찾을 수 없어 생략)")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 6: Production 모델 로드 → 서빙 시뮬레이션
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 6: Production 모델 로드 → 추천 서빙 시뮬레이션")
print("=" * 65)

# models:/<name>/Production URI — run_id 없이 스테이지로 참조
prod_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/Production")
print(f"모델 로드 완료: {type(prod_model)}")

# 5명의 유저에 대해 추론
sample_users = X_test[:5]
scores = prod_model.predict(sample_users)
print("\n추천 점수 (상위 5명):")
for i, score in enumerate(scores):
    print(f"  유저 {i}: 예측 평균 평점 = {score:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 7: 전체 실험 결과 요약
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("PHASE 7: 전체 실험 결과 요약")
print("=" * 65)

all_runs_df = mlflow.search_runs(
    experiment_names=[EXPERIMENT],
    order_by=["metrics.test_rmse ASC"],
)

# FileStore는 OR 필터 미지원 → Python으로 필터
if not all_runs_df.empty and "tags.phase" in all_runs_df.columns:
    summary_df = all_runs_df[
        all_runs_df["tags.phase"].isin(["candidate", "final"])
    ]
    cols = ["tags.mlflow.runName", "tags.algorithm", "tags.phase",
            "params.n_neighbors", "metrics.test_rmse"]
    available = [c for c in cols if c in summary_df.columns]
    print(summary_df[available].to_string(index=False))

print("\n" + "=" * 65)
print("전체 파이프라인 완료!")
print("=" * 65)
print(f"Production 모델 : {MODEL_NAME}")
print(f"Tracking URI    : {mlflow.get_tracking_uri()}")
print()
print("다음 명령으로 MLflow UI 실행:")
print("  mlflow ui --port 5000 --backend-store-uri ../mlruns")
print("  → http://localhost:5000")
