"""
Step 02 - Experiments & Runs
============================
Experiment 개념과 Run 관리를 배웁니다.

배울 것:
- mlflow.set_experiment()              : experiment 선택/생성
- mlflow.get_experiment_by_name()      : experiment 조회
- mlflow.create_experiment()           : 태그를 붙여 experiment 생성
- mlflow.start_run(nested=True)        : 중첩 run (parent → child)
- mlflow.search_runs()                 : run 검색 (pandas DataFrame 반환)
- MlflowClient().search_experiments()  : experiment 목록 조회
- MlflowClient().get_run(run_id)       : 특정 run 상세 조회
- MlflowClient().delete_run(run_id)    : run 삭제

시나리오:
  "recsys_comparison" experiment 아래에서
  KNN과 SVD 두 알고리즘을 각각 run으로 기록하고,
  parent run 아래 하이퍼파라미터 변형을 child run으로 기록합니다.
  마지막에 search_runs()로 결과를 비교합니다.
"""

import numpy as np
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("../mlruns")

# ── 헬퍼 함수들 ───────────────────────────────────────────────────────────────
np.random.seed(42)
n_users, n_items = 80, 40
ratings = np.random.choice([0, 1, 2, 3, 4, 5],
                            size=(n_users, n_items),
                            p=[0.65, 0.07, 0.07, 0.07, 0.07, 0.07])

def knn_rmse(ratings, n_neighbors):
    """간단한 user-based KNN: 코사인 유사도로 평점 예측"""
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(ratings)
    np.fill_diagonal(sim, 0)

    pred = np.zeros_like(ratings, dtype=float)
    for u in range(n_users):
        neighbors = np.argsort(sim[u])[-n_neighbors:]
        weights = sim[u][neighbors]
        weight_sum = weights.sum()
        if weight_sum > 0:
            pred[u] = (ratings[neighbors] * weights[:, None]).sum(axis=0) / weight_sum

    mask = ratings > 0
    return np.sqrt(np.mean((ratings[mask] - pred[mask]) ** 2))

def svd_rmse(ratings, n_factors):
    """SVD low-rank 근사 RMSE"""
    U, s, Vt = np.linalg.svd(ratings.astype(float), full_matrices=False)
    recon = U[:, :n_factors] @ np.diag(s[:n_factors]) @ Vt[:n_factors, :]
    mask = ratings > 0
    return np.sqrt(np.mean((ratings[mask] - recon[mask]) ** 2))


# ── 1. Experiment 생성 ────────────────────────────────────────────────────────
# create_experiment()로 태그를 함께 붙일 수 있습니다.
# 이미 존재하면 MlflowExistingExperiment 예외가 발생하므로 예외 처리합니다.
client = MlflowClient()

try:
    exp_id = mlflow.create_experiment(
        "recsys_comparison",
        tags={"project": "mlflow_recsys", "version": "1.0"}
    )
    print(f"Experiment 생성됨: id={exp_id}")
except mlflow.exceptions.MlflowException:
    exp = mlflow.get_experiment_by_name("recsys_comparison")
    exp_id = exp.experiment_id
    print(f"기존 Experiment 사용: id={exp_id}")

# set_experiment()로 활성 experiment 전환
mlflow.set_experiment("recsys_comparison")


# ── 2. KNN 알고리즘: parent run + child runs ───────────────────────────────────
print("\n[KNN] 다양한 n_neighbors 테스트 중...")

with mlflow.start_run(run_name="knn_grid_search") as parent_run:
    mlflow.set_tag("algorithm", "knn")
    mlflow.set_tag("search_type", "grid")

    best_rmse = float("inf")
    best_k = None

    for k in [5, 10, 20]:
        # nested=True: parent run 아래에 child run이 생성됩니다
        with mlflow.start_run(run_name=f"knn_k{k}", nested=True):
            rmse = knn_rmse(ratings, k)
            mlflow.log_param("n_neighbors", k)
            mlflow.log_metric("rmse", rmse)
            mlflow.set_tag("algorithm", "knn")
            print(f"  k={k:2d}  RMSE={rmse:.4f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_k = k

    # parent run에 최적 결과 기록
    mlflow.log_param("best_k", best_k)
    mlflow.log_metric("best_rmse", best_rmse)
    print(f"  → 최적: k={best_k}, RMSE={best_rmse:.4f}")


# ── 3. SVD 알고리즘: parent run + child runs ───────────────────────────────────
print("\n[SVD] 다양한 n_factors 테스트 중...")

with mlflow.start_run(run_name="svd_grid_search") as parent_run:
    mlflow.set_tag("algorithm", "svd")
    mlflow.set_tag("search_type", "grid")

    best_rmse = float("inf")
    best_factors = None

    for f in [5, 10, 20]:
        with mlflow.start_run(run_name=f"svd_f{f}", nested=True):
            rmse = svd_rmse(ratings, f)
            mlflow.log_param("n_factors", f)
            mlflow.log_metric("rmse", rmse)
            mlflow.set_tag("algorithm", "svd")
            print(f"  factors={f:2d}  RMSE={rmse:.4f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_factors = f

    mlflow.log_param("best_factors", best_factors)
    mlflow.log_metric("best_rmse", best_rmse)
    print(f"  → 최적: factors={best_factors}, RMSE={best_rmse:.4f}")


# ── 4. search_runs()로 결과 비교 ──────────────────────────────────────────────
print("\n[검색] experiment 내 모든 run 조회:")

# search_runs()는 pandas DataFrame을 반환합니다.
runs_df = mlflow.search_runs(
    experiment_names=["recsys_comparison"],
    filter_string="tags.algorithm != ''",   # 태그 필터
    order_by=["metrics.rmse ASC"],          # RMSE 오름차순 정렬
)

if not runs_df.empty:
    cols = ["run_id", "tags.algorithm", "params.n_neighbors",
            "params.n_factors", "metrics.rmse", "status"]
    available = [c for c in cols if c in runs_df.columns]
    print(runs_df[available].head(10).to_string(index=False))


# ── 5. MlflowClient로 특정 run 상세 조회 ─────────────────────────────────────
print("\n[Client] 최근 run 상세 정보:")
# parent run들만 필터 (nested=True 인 child run에는 mlflow.parentRunId 태그가 붙음)
top_runs = mlflow.search_runs(
    experiment_names=["recsys_comparison"],
    filter_string="tags.`mlflow.parentRunId` = ''",
    order_by=["start_time DESC"],
    max_results=2,
)
for _, row in top_runs.iterrows():
    run = client.get_run(row["run_id"])
    print(f"  Run: {run.info.run_name}  Status: {run.info.status}")
    print(f"    Params : {dict(run.data.params)}")
    print(f"    Metrics: {dict(run.data.metrics)}")
    print(f"    Tags   : { {k: v for k, v in run.data.tags.items() if not k.startswith('mlflow.')} }")

print("\n완료! MLflow UI에서 중첩 run 구조를 확인하세요.")
