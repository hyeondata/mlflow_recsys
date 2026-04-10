"""
Step 03 - Artifacts
===================
파일, 플롯, 텍스트, dict 등을 artifact로 저장하는 방법을 배웁니다.

배울 것:
- mlflow.log_artifact(path)        : 로컬 파일 1개를 artifact로 저장
- mlflow.log_artifacts(dir)        : 디렉토리 전체를 artifact로 저장
- mlflow.log_text(text, filename)  : 텍스트를 파일로 바로 저장
- mlflow.log_dict(d, filename)     : dict를 JSON 파일로 바로 저장
- mlflow.log_figure(fig, filename) : matplotlib Figure를 저장
- MlflowClient().download_artifacts()  : 저장된 artifact 다시 내려받기
- MlflowClient().list_artifacts()      : artifact 목록 조회

시나리오:
  평점 데이터를 CSV로, 학습 RMSE 곡선을 플롯으로,
  실험 설정을 JSON으로 artifact에 저장합니다.
"""

import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # 화면 없는 환경에서 렌더링
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_artifacts")

# ── 데이터 준비 ───────────────────────────────────────────────────────────────
np.random.seed(0)
n_users, n_items = 50, 30
ratings_matrix = np.random.choice([0, 1, 2, 3, 4, 5],
                                   size=(n_users, n_items),
                                   p=[0.6, 0.08, 0.08, 0.08, 0.08, 0.08])

# 평점 데이터를 (user_id, item_id, rating) 형식으로 변환
rows = [(u, i, ratings_matrix[u, i])
        for u in range(n_users)
        for i in range(n_items)
        if ratings_matrix[u, i] > 0]
ratings_df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])

# SVD 분해하며 epoch마다 RMSE 기록
def train_svd_epochs(matrix, n_factors=10, epochs=20):
    """n_factors를 1씩 늘리면서 RMSE 기록 (학습 곡선 시뮬레이션)"""
    rmse_history = []
    for k in range(1, epochs + 1):
        U, s, Vt = np.linalg.svd(matrix.astype(float), full_matrices=False)
        recon = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
        mask = matrix > 0
        rmse = np.sqrt(np.mean((matrix[mask] - recon[mask]) ** 2))
        rmse_history.append(rmse)
    return rmse_history

rmse_history = train_svd_epochs(ratings_matrix, epochs=20)


with mlflow.start_run(run_name="artifact_demo") as run:
    run_id = run.info.run_id
    mlflow.log_params({"n_factors": 10, "epochs": 20})
    mlflow.log_metric("final_rmse", rmse_history[-1])

    # ── 1. log_text(): 텍스트를 파일로 직접 저장 ─────────────────────────────
    summary = (
        f"실험 요약\n"
        f"=========\n"
        f"유저 수: {n_users}\n"
        f"아이템 수: {n_items}\n"
        f"평점 수: {len(ratings_df)}\n"
        f"최종 RMSE: {rmse_history[-1]:.4f}\n"
    )
    mlflow.log_text(summary, "reports/summary.txt")
    print("log_text 완료: reports/summary.txt")

    # ── 2. log_dict(): dict를 JSON으로 직접 저장 ─────────────────────────────
    config = {
        "model": "SVD",
        "n_factors": 10,
        "n_users": n_users,
        "n_items": n_items,
        "data_sparsity": round(1 - len(ratings_df) / (n_users * n_items), 3),
    }
    mlflow.log_dict(config, "config/experiment_config.json")
    print("log_dict 완료: config/experiment_config.json")

    # ── 3. log_figure(): matplotlib Figure 저장 ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 왼쪽: RMSE 학습 곡선
    axes[0].plot(range(1, 21), rmse_history, marker="o", color="steelblue")
    axes[0].set_xlabel("n_factors")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("SVD 학습 곡선 (RMSE vs n_factors)")
    axes[0].grid(True, alpha=0.3)

    # 오른쪽: 평점 분포
    rating_counts = ratings_df["rating"].value_counts().sort_index()
    axes[1].bar(rating_counts.index, rating_counts.values, color="salmon")
    axes[1].set_xlabel("평점")
    axes[1].set_ylabel("개수")
    axes[1].set_title("평점 분포")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    mlflow.log_figure(fig, "plots/training_curve.png")
    plt.close(fig)
    print("log_figure 완료: plots/training_curve.png")

    # ── 4. log_artifact(): 로컬 파일을 artifact로 저장 ───────────────────────
    with tempfile.TemporaryDirectory() as tmpdir:
        # CSV 파일 저장 후 artifact로 업로드
        csv_path = os.path.join(tmpdir, "ratings.csv")
        ratings_df.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path, artifact_path="data")
        print("log_artifact 완료: data/ratings.csv")

        # ── 5. log_artifacts(): 디렉토리 전체 업로드 ─────────────────────────
        reports_dir = os.path.join(tmpdir, "extra_reports")
        os.makedirs(reports_dir)

        # RMSE 이력을 CSV로
        pd.DataFrame({"epoch": range(1, 21), "rmse": rmse_history}).to_csv(
            os.path.join(reports_dir, "rmse_history.csv"), index=False
        )
        # 유저별 평가 수
        user_counts = ratings_df.groupby("user_id")["rating"].count()
        user_counts.to_csv(os.path.join(reports_dir, "user_activity.csv"))

        mlflow.log_artifacts(reports_dir, artifact_path="reports")
        print("log_artifacts 완료: reports/ 디렉토리")

    # ── 6. artifact 목록 확인 ─────────────────────────────────────────────────
    print("\n[저장된 artifact 목록]")
    client = MlflowClient()

    def list_all_artifacts(run_id, path=""):
        items = client.list_artifacts(run_id, path)
        for item in items:
            if item.is_dir:
                list_all_artifacts(run_id, item.path)
            else:
                print(f"  {item.path}  ({item.file_size} bytes)")

    list_all_artifacts(run_id)


# ── 7. download_artifacts(): artifact 다시 내려받기 ──────────────────────────
print("\n[download_artifacts] config/experiment_config.json 다운로드:")
with tempfile.TemporaryDirectory() as dl_dir:
    local_path = client.download_artifacts(run_id, "config/experiment_config.json", dl_dir)
    with open(local_path) as f:
        print(f"  내용: {f.read()}")

print("\n완료! MLflow UI의 Artifacts 탭에서 파일 구조를 확인하세요.")
