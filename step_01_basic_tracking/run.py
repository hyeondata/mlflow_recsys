"""
Step 01 - Basic Tracking
========================
MLflow의 가장 기본적인 API를 체험합니다.

배울 것:
- mlflow.set_tracking_uri()  : 실험 결과를 저장할 위치 지정
- mlflow.start_run()         : run 시작 (context manager)
- mlflow.log_param()         : 하이퍼파라미터 1개 기록
- mlflow.log_params()        : 하이퍼파라미터 여러 개 한 번에 기록
- mlflow.log_metric()        : 지표 1개 기록
- mlflow.log_metrics()       : 지표 여러 개 한 번에 기록
- mlflow.set_tag()           : 태그 붙이기 (메모 용도)
- mlflow.set_tags()          : 태그 여러 개 한 번에
- mlflow.get_artifact_uri()  : artifact가 저장되는 위치 확인

시나리오:
  100명의 유저 × 50개 아이템 평점 행렬을 SVD로 분해하고,
  분해 성능(RMSE)을 수동으로 MLflow에 기록합니다.
"""

import numpy as np
import mlflow

# ── 1. Tracking URI 설정 ──────────────────────────────────────────────────────
# 기본값은 ./mlruns (현재 디렉토리 기준)
# 절대 경로나 원격 서버 주소를 넣을 수도 있습니다.
mlflow.set_tracking_uri("../mlruns")
print(f"Tracking URI: {mlflow.get_tracking_uri()}")

# ── 2. 가짜 평점 데이터 생성 ──────────────────────────────────────────────────
np.random.seed(42)
n_users, n_items = 100, 50
# 실제 평점(1~5), 0은 미평가
ratings = np.random.choice([0, 1, 2, 3, 4, 5],
                            size=(n_users, n_items),
                            p=[0.7, 0.06, 0.06, 0.06, 0.06, 0.06])

# ── 3. 간단한 SVD 분해로 재구성 오차 계산 ────────────────────────────────────
def svd_reconstruct(matrix, n_factors):
    """SVD로 low-rank 근사 후 RMSE 계산 (평가된 항목만)"""
    U, s, Vt = np.linalg.svd(matrix.astype(float), full_matrices=False)
    # 상위 n_factors 개 특이값만 사용
    U_k = U[:, :n_factors]
    s_k = s[:n_factors]
    Vt_k = Vt[:n_factors, :]
    reconstructed = U_k @ np.diag(s_k) @ Vt_k

    # 평가된 항목(0이 아닌 곳)에 대해서만 RMSE 계산
    mask = matrix > 0
    rmse = np.sqrt(np.mean((matrix[mask] - reconstructed[mask]) ** 2))
    return reconstructed, rmse

# ── 4. MLflow Run 시작 ────────────────────────────────────────────────────────
# with 블록을 벗어나면 run이 자동으로 종료됩니다.
with mlflow.start_run(run_name="svd_basic") as run:
    print(f"\nRun ID: {run.info.run_id}")

    # 4-1. 파라미터 기록
    n_factors = 10
    mlflow.log_param("n_factors", n_factors)      # 단일 파라미터
    mlflow.log_params({                            # 여러 파라미터 한 번에
        "n_users": n_users,
        "n_items": n_items,
        "random_seed": 42,
    })

    # 4-2. 모델 실행
    _, rmse = svd_reconstruct(ratings, n_factors)

    # 4-3. 지표 기록
    mlflow.log_metric("rmse", rmse)                # 단일 지표
    mlflow.log_metrics({                           # 여러 지표 한 번에
        "sparsity": 1 - (ratings > 0).mean(),
        "n_ratings": int((ratings > 0).sum()),
    })

    # 4-4. 태그 기록 (자유 형식 메모)
    mlflow.set_tag("model_type", "svd")            # 단일 태그
    mlflow.set_tags({                              # 여러 태그 한 번에
        "dataset": "synthetic",
        "author": "learner",
        "step": "01_basic_tracking",
    })

    # 4-5. Artifact 저장 위치 확인
    artifact_uri = mlflow.get_artifact_uri()
    print(f"Artifact URI: {artifact_uri}")
    print(f"RMSE: {rmse:.4f}")

print("\n완료! 확인 방법:")
print("  mlflow ui --port 5000 --backend-store-uri ../mlruns")
print("  → http://localhost:5000")
