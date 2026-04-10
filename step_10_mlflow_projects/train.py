"""
Step 10 - MLflow Projects: train.py
=====================================
MLproject의 entry point로 실행되는 훈련 스크립트입니다.

MLflow Projects 핵심 개념:
  - MLproject 파일: 프로젝트 이름, 환경, 진입점, 파라미터 정의
  - python_env.yaml: pip 환경 명세 (Python 버전 + 의존성)
  - mlflow run: CLI로 실행 → 격리된 환경에서 재현 가능하게 실행
  - mlflow.projects.run(): Python API로 실행

실행 방법:
  # 기본 파라미터로 실행
  cd step_10_mlflow_projects
  mlflow run . --env-manager=local

  # 파라미터 지정
  mlflow run . -P n_factors=20 -P learning_rate=0.005 --env-manager=local

  # Python API로 실행 (step_11에서 사용)
  import mlflow.projects
  mlflow.projects.run(
      "step_10_mlflow_projects",
      parameters={"n_factors": 15, "n_epochs": 30},
      env_manager="local",
  )

  # test_run 진입점
  mlflow run . -e test_run --env-manager=local
"""

import os
import argparse
import numpy as np
import mlflow
import mlflow.sklearn

# ── CLI 파라미터 파싱 ─────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Matrix Factorization 훈련")
parser.add_argument("--n-factors",       type=int,   default=10)
parser.add_argument("--learning-rate",   type=float, default=0.01)
parser.add_argument("--n-epochs",        type=int,   default=50)
parser.add_argument("--reg-lambda",      type=float, default=0.1)
args = parser.parse_args()

mlflow.set_tracking_uri("../mlruns")

# mlflow run(projects) 실행 시 MLFLOW_RUN_ID가 이미 설정되어 있으므로
# set_experiment()를 호출하면 experiment 충돌이 생긴다.
# 직접 실행 시에만 experiment를 명시적으로 설정한다.
if not os.environ.get("MLFLOW_RUN_ID"):
    mlflow.set_experiment("recsys_projects")

print(f"파라미터: n_factors={args.n_factors}, lr={args.learning_rate}, "
      f"epochs={args.n_epochs}, lambda={args.reg_lambda}")

# ── 데이터 생성 ───────────────────────────────────────────────────────────────
np.random.seed(77)
N_USERS, N_ITEMS = 60, 40
R_true = np.random.choice([0, 0, 0, 1, 2, 3, 4, 5], size=(N_USERS, N_ITEMS))
# 관찰된 평점의 인덱스
observed = list(zip(*np.where(R_true > 0)))


# ── Stochastic Gradient Descent Matrix Factorization ─────────────────────────
class SGDMatrixFactorization:
    """
    R ≈ P @ Q.T  (P: 유저 잠재 행렬, Q: 아이템 잠재 행렬)
    SGD로 학습합니다.
    """
    def __init__(self, n_users, n_items, n_factors, lr, reg):
        self.P = np.random.normal(0, 0.1, (n_users, n_factors))
        self.Q = np.random.normal(0, 0.1, (n_items, n_factors))
        self.lr  = lr
        self.reg = reg

    def predict(self, u, i):
        return self.P[u] @ self.Q[i]

    def train_epoch(self, observed_ratings, R):
        np.random.shuffle(observed_ratings)
        total_loss = 0.0
        for u, i in observed_ratings:
            r_ui = R[u, i]
            e_ui = r_ui - self.predict(u, i)
            # SGD 업데이트
            self.P[u] += self.lr * (e_ui * self.Q[i] - self.reg * self.P[u])
            self.Q[i] += self.lr * (e_ui * self.P[u] - self.reg * self.Q[i])
            total_loss += e_ui ** 2
        return np.sqrt(total_loss / len(observed_ratings))


# ── 훈련 + MLflow 기록 ────────────────────────────────────────────────────────
mf = SGDMatrixFactorization(N_USERS, N_ITEMS,
                             args.n_factors, args.learning_rate, args.reg_lambda)

with mlflow.start_run() as run:
    mlflow.log_params({
        "n_factors":     args.n_factors,
        "learning_rate": args.learning_rate,
        "n_epochs":      args.n_epochs,
        "reg_lambda":    args.reg_lambda,
        "n_users":       N_USERS,
        "n_items":       N_ITEMS,
    })

    observed_list = [(u, i) for u, i in observed]
    final_rmse = 0.0

    for epoch in range(1, args.n_epochs + 1):
        rmse = mf.train_epoch(observed_list, R_true)
        mlflow.log_metric("train_rmse", rmse, step=epoch)
        final_rmse = rmse

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{args.n_epochs}  RMSE={rmse:.4f}")

    mlflow.log_metric("final_rmse", final_rmse)

    # 재구성 행렬을 sklearn-compatible 모델처럼 래핑하여 저장
    # (여기서는 P @ Q.T를 numpy array로 저장)
    R_hat = mf.P @ mf.Q.T
    mlflow.log_dict({"R_hat_shape": list(R_hat.shape),
                     "R_hat_mean":  float(R_hat.mean()),
                     "R_hat_std":   float(R_hat.std())},
                    "model_stats.json")

    print(f"\n최종 RMSE: {final_rmse:.4f}")
    print(f"Run ID: {run.info.run_id}")

print("\nMLflow Projects 실행 완료!")
print("이 스크립트는 mlflow run 명령으로 격리된 환경에서 재현 가능하게 실행됩니다.")
