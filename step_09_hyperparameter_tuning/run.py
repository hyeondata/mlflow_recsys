"""
Step 09 - Hyperparameter Tuning with MLflow
=============================================
다중 run으로 하이퍼파라미터를 비교하고 최적 모델을 자동 선택합니다.

배울 것:
- mlflow.start_run(run_name=...)            : 의미 있는 run 이름 부여
- parent/child run으로 탐색 구조화           : nested=True
- mlflow.log_metric("val_rmse", v, step=k) : step별 메트릭 기록 (학습 곡선)
- mlflow.search_runs(
      experiment_names=[...],
      filter_string="...",
      order_by=["metrics.val_rmse ASC"],
  )                                         : run 검색 및 정렬
- 최적 run_id → 모델 레지스트리 등록
- 탐색 전략 비교: Grid / Random / Manual

시나리오:
  KNN 협업 필터링에서 n_neighbors와 metric 조합을 탐색합니다.
  parent run(그리드 탐색) 아래에 각 파라미터 조합을 child run으로 기록하고,
  search_runs()로 최적 run을 찾아 레지스트리에 등록합니다.
"""

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import normalize
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import itertools

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_hp_tuning")
client = MlflowClient()

# ── 데이터 준비 ───────────────────────────────────────────────────────────────
np.random.seed(33)
n_users, n_items = 100, 50
ratings = np.random.choice([0, 0, 0, 1, 2, 3, 4, 5], size=(n_users, n_items))
X = normalize(ratings.astype(float), norm="l2")
y = np.array([ratings[u][ratings[u] > 0].mean() if (ratings[u] > 0).any() else 3.0
              for u in range(n_users)])


def cv_rmse(X, y, n_neighbors, metric, n_splits=5):
    """K-Fold Cross Validation RMSE 계산"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rmses = []
    for train_idx, val_idx in kf.split(X):
        model = KNeighborsRegressor(n_neighbors=n_neighbors, metric=metric)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        rmses.append(np.sqrt(mean_squared_error(y[val_idx], preds)))
    return float(np.mean(rmses)), float(np.std(rmses))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Grid Search: parent run + child runs
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("1단계: Grid Search (parent/child run 구조)")
print("=" * 60)

param_grid = {
    "n_neighbors": [3, 5, 10, 15, 20],
    "metric":      ["cosine", "euclidean"],
}

with mlflow.start_run(run_name="grid_search_knn") as parent:
    parent_run_id = parent.info.run_id
    mlflow.set_tags({
        "search_type": "grid",
        "algorithm":   "knn",
    })
    mlflow.log_params({
        "n_neighbors_range": str(param_grid["n_neighbors"]),
        "metrics_tried":     str(param_grid["metric"]),
    })

    best_val_rmse = float("inf")
    best_params   = {}
    best_child_run_id = None
    results = []

    for n_neighbors, metric in itertools.product(
            param_grid["n_neighbors"], param_grid["metric"]):

        with mlflow.start_run(
                run_name=f"knn_k{n_neighbors}_{metric}",
                nested=True) as child:

            val_rmse, val_std = cv_rmse(X, y, n_neighbors, metric)

            # step별 기록: k를 1~n_neighbors까지 늘리며 val_rmse 변화 시뮬레이션
            for k in range(1, n_neighbors + 1):
                rmse_k, _ = cv_rmse(X, y, k, metric, n_splits=3)
                mlflow.log_metric("val_rmse_by_k", rmse_k, step=k)

            mlflow.log_params({"n_neighbors": n_neighbors, "metric": metric})
            mlflow.log_metrics({"val_rmse": val_rmse, "val_rmse_std": val_std})
            mlflow.set_tag("algorithm", "knn")

            results.append({
                "n_neighbors": n_neighbors,
                "metric":      metric,
                "val_rmse":    val_rmse,
                "run_id":      child.info.run_id,
            })

            print(f"  k={n_neighbors:2d} metric={metric:10s}  "
                  f"val_rmse={val_rmse:.4f} ± {val_std:.4f}")

            if val_rmse < best_val_rmse:
                best_val_rmse      = val_rmse
                best_params        = {"n_neighbors": n_neighbors, "metric": metric}
                best_child_run_id  = child.info.run_id

    # parent run에 최적 결과 기록
    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    mlflow.log_metric("best_val_rmse", best_val_rmse)
    print(f"\n  최적: {best_params}  val_rmse={best_val_rmse:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. search_runs()로 최적 run 찾기
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2단계: search_runs()로 최적 child run 탐색")
print("=" * 60)

# child run만 필터 (mlflow.parentRunId 태그가 있음)
runs_df = mlflow.search_runs(
    experiment_names=["recsys_hp_tuning"],
    filter_string=(
        f"tags.`mlflow.parentRunId` = '{parent_run_id}' "
        f"AND tags.algorithm = 'knn'"
    ),
    order_by=["metrics.val_rmse ASC"],
    max_results=10,
)

if not runs_df.empty:
    cols = ["run_id", "params.n_neighbors", "params.metric",
            "metrics.val_rmse", "metrics.val_rmse_std"]
    available = [c for c in cols if c in runs_df.columns]
    print(runs_df[available].head(5).to_string(index=False))

    top_run_id = runs_df.iloc[0]["run_id"]
    top_rmse   = runs_df.iloc[0]["metrics.val_rmse"]
    print(f"\n최적 run_id: {top_run_id}  RMSE: {top_rmse:.4f}")
else:
    top_run_id = best_child_run_id


# ─────────────────────────────────────────────────────────────────────────────
# 3. 최적 파라미터로 전체 데이터 재훈련 → 레지스트리 등록
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3단계: 최적 파라미터로 전체 훈련 → 레지스트리 등록")
print("=" * 60)

best_run = client.get_run(top_run_id)
best_n   = int(best_run.data.params["n_neighbors"])
best_met = best_run.data.params["metric"]

with mlflow.start_run(run_name="best_knn_final") as final_run:
    final_run_id = final_run.info.run_id

    final_model = KNeighborsRegressor(n_neighbors=best_n, metric=best_met)
    final_model.fit(X, y)
    final_preds = final_model.predict(X)
    train_rmse  = np.sqrt(mean_squared_error(y, final_preds))

    sig = infer_signature(X, final_preds)

    mlflow.log_params({"n_neighbors": best_n, "metric": best_met,
                       "training_set": "full"})
    mlflow.log_metrics({"train_rmse": train_rmse,
                        "best_val_rmse": best_val_rmse})
    mlflow.set_tag("from_run", top_run_id)

    mlflow.sklearn.log_model(final_model, "model", signature=sig)
    print(f"최종 모델 저장: n_neighbors={best_n}, metric={best_met}")
    print(f"Train RMSE: {train_rmse:.4f}")

# 레지스트리에 등록
MODEL_NAME = "recsys_knn_tuned"
try:
    client.create_registered_model(MODEL_NAME)
except mlflow.exceptions.MlflowException:
    pass

mv = mlflow.register_model(f"runs:/{final_run_id}/model", MODEL_NAME)
client.update_model_version(
    MODEL_NAME, mv.version,
    description=f"HP Tuning 최적 결과: k={best_n}, metric={best_met}, val_rmse={best_val_rmse:.4f}"
)
client.transition_model_version_stage(MODEL_NAME, mv.version, "Production",
                                       archive_existing_versions=True)
print(f"\n레지스트리 등록: {MODEL_NAME} v{mv.version} → Production")

print("\n완료! MLflow UI > Experiments에서 중첩 run 구조와 메트릭 차트를 확인하세요.")
