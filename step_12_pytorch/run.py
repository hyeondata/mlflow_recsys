"""
Step 12 - PyTorch + MLflow
===========================
PyTorch 모델을 MLflow로 추적하고 저장하는 방법을 배웁니다.

배울 것:
- mlflow.pytorch.log_model(model, name)        : PyTorch 모델 저장
- mlflow.pytorch.load_model(uri)               : URI로 모델 로드
- mlflow.log_metric("loss", v, step=epoch)     : epoch별 loss 곡선 기록
- SERIALIZATION_FORMAT_PICKLE                  : 기본 저장 형식 (pickle 기반)
- SERIALIZATION_FORMAT_CLOUDPICKLE             : 람다/내부 클래스 지원
- "pt2" (TorchScript)                          : 안전하지만 동적 그래프 제한
- sklearn vs PyTorch 동일 experiment에서 비교

참고: mlflow.pytorch.autolog()는 PyTorch Lightning 전용입니다.
      일반 PyTorch 루프에는 mlflow.log_metric(step=epoch)을 직접 사용하세요.

분기(Branch) 전략:
  ┌─ torch 설치됨  → PyTorch NCF 모델 + mlflow.pytorch
  └─ torch 없음    → sklearn KNN 모델 + mlflow.sklearn  (동일 API 흐름 유지)

시나리오:
  Neural Collaborative Filtering (NCF): 유저/아이템 임베딩 → MLP → 평점 예측
"""

import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

# ── 라이브러리 분기 감지 ─────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import mlflow.pytorch
    HAS_TORCH = True
    print(f"[분기] PyTorch {torch.__version__} 감지 → PyTorch NCF 경로 실행")
except ImportError:
    HAS_TORCH = False
    print("[분기] PyTorch 없음 → sklearn KNN 경로 실행")
    print("       설치: pip install torch")

mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("recsys_pytorch_vs_sklearn")

# ── 공통 데이터 준비 ──────────────────────────────────────────────────────────
np.random.seed(42)
N_USERS, N_ITEMS = 100, 50
N_FACTORS = 16   # 임베딩 차원

# (user_id, item_id, rating) 형태의 관찰 데이터
data = []
for u in range(N_USERS):
    for i in range(N_ITEMS):
        if np.random.rand() < 0.3:  # 30% 관찰
            rating = float(np.random.randint(1, 6))
            data.append((u, i, rating))

data = np.array(data)  # shape (N, 3)
np.random.shuffle(data)
split = int(len(data) * 0.8)
train_data, test_data = data[:split], data[split:]

print(f"학습 샘플: {len(train_data)}, 테스트 샘플: {len(test_data)}")


# ═══════════════════════════════════════════════════════════════════════════
# 분기 A: PyTorch NCF 모델
# ═══════════════════════════════════════════════════════════════════════════
if HAS_TORCH:
    print("\n" + "=" * 60)
    print("분기 A: PyTorch Neural Collaborative Filtering")
    print("=" * 60)

    # ── NCF 모델 정의 ─────────────────────────────────────────────────────
    class NCF(nn.Module):
        """
        Neural Collaborative Filtering:
        유저/아이템 임베딩을 concat하고 MLP로 평점 예측
        """
        def __init__(self, n_users, n_items, n_factors, hidden_sizes):
            super().__init__()
            self.user_emb = nn.Embedding(n_users, n_factors)
            self.item_emb = nn.Embedding(n_items, n_factors)

            layers = []
            in_size = n_factors * 2
            for h in hidden_sizes:
                layers += [nn.Linear(in_size, h), nn.ReLU(), nn.Dropout(0.1)]
                in_size = h
            layers.append(nn.Linear(in_size, 1))
            self.mlp = nn.Sequential(*layers)

        def forward(self, user_ids, item_ids):
            u = self.user_emb(user_ids)          # (B, F)
            i = self.item_emb(item_ids)           # (B, F)
            x = torch.cat([u, i], dim=1)          # (B, 2F)
            return self.mlp(x).squeeze(1)         # (B,)

    # ── DataLoader 준비 ────────────────────────────────────────────────────
    def make_loader(data, batch_size=256, shuffle=True):
        users  = torch.LongTensor(data[:, 0].astype(int))
        items  = torch.LongTensor(data[:, 1].astype(int))
        ratings = torch.FloatTensor(data[:, 2])
        ds = TensorDataset(users, items, ratings)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_data)
    test_loader  = make_loader(test_data, shuffle=False)

    # ── 하이퍼파라미터 ─────────────────────────────────────────────────────
    HP = {
        "n_factors":    N_FACTORS,
        "hidden_sizes": [64, 32],
        "lr":           0.001,
        "n_epochs":     20,
        "batch_size":   256,
    }

    # ── 훈련 + MLflow 기록 ─────────────────────────────────────────────────
    model = NCF(N_USERS, N_ITEMS, HP["n_factors"], HP["hidden_sizes"])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=HP["lr"])

    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    with mlflow.start_run(run_name="ncf_pytorch") as run:
        pytorch_run_id = run.info.run_id
        mlflow.log_params(HP)
        mlflow.set_tag("framework", "pytorch")
        mlflow.set_tag("model_type", "NCF")

        for epoch in range(1, HP["n_epochs"] + 1):
            # ── 훈련 ──────────────────────────────────────────────────────
            model.train()
            train_losses = []
            for users, items, ratings in train_loader:
                optimizer.zero_grad()
                preds = model(users, items)
                loss = criterion(preds, ratings)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # ── 검증 ──────────────────────────────────────────────────────
            model.eval()
            val_losses = []
            with torch.no_grad():
                for users, items, ratings in test_loader:
                    preds = model(users, items)
                    val_losses.append(criterion(preds, ratings).item())

            train_rmse = float(np.sqrt(np.mean(train_losses)))
            val_rmse   = float(np.sqrt(np.mean(val_losses)))

            # step 파라미터로 epoch별 곡선 기록
            mlflow.log_metric("train_rmse", train_rmse, step=epoch)
            mlflow.log_metric("val_rmse",   val_rmse,   step=epoch)

            if epoch % 5 == 0:
                print(f"  Epoch {epoch:2d}/{HP['n_epochs']}  "
                      f"train_rmse={train_rmse:.4f}  val_rmse={val_rmse:.4f}")

        # ── mlflow.pytorch.log_model() ─────────────────────────────────────
        # SERIALIZATION_FORMAT_PICKLE: 기본값, 동적 모델 저장 가능
        # 더 안전한 대안: serialization_format="pt2" (TorchScript 기반)
        #   → 단, nn.Module 내 Python 동적 로직(if/for) 제한이 있음
        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            serialization_format=mlflow.pytorch.SERIALIZATION_FORMAT_PICKLE,
        )
        mlflow.log_metric("final_val_rmse", val_rmse)
        print(f"\n  모델 저장 완료: runs:/{pytorch_run_id}/model")

    # ── 로드 & 추론 ────────────────────────────────────────────────────────
    print("\n로드 & 추론:")
    loaded_model = mlflow.pytorch.load_model(f"runs:/{pytorch_run_id}/model")
    loaded_model.eval()

    # 샘플 유저에 대해 모든 아이템 점수 예측
    sample_user = 0
    user_tensor = torch.LongTensor([sample_user] * N_ITEMS)
    item_tensor = torch.LongTensor(list(range(N_ITEMS)))
    with torch.no_grad():
        scores = loaded_model(user_tensor, item_tensor).numpy()

    top5 = np.argsort(scores)[::-1][:5]
    print(f"  유저 {sample_user}에게 추천할 상위 5개 아이템: {top5}")
    print(f"  예측 점수: {scores[top5].round(3)}")

    # ── pyfunc으로도 로드 가능 ─────────────────────────────────────────────
    pyfunc_model = mlflow.pyfunc.load_model(f"runs:/{pytorch_run_id}/model")
    print(f"\n  pyfunc 로드 타입: {type(pyfunc_model)}")
    # pyfunc.predict()는 DataFrame/numpy 입력을 기대하므로
    # pytorch flavor에서는 직접 모델을 사용하는 것이 일반적입니다.

    print("\n  [분기 A 완료] PyTorch NCF 훈련 및 mlflow.pytorch 저장/로드 성공")


# ═══════════════════════════════════════════════════════════════════════════
# 분기 B: sklearn KNN (PyTorch 없을 때 동일한 흐름으로 실행)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("분기 B: sklearn KNN (항상 실행 - 비교 baseline)")
print("=" * 60)

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error

# 유저 feature: 평점 행렬 정규화
ratings_matrix = np.zeros((N_USERS, N_ITEMS))
for u, i, r in data:
    ratings_matrix[int(u), int(i)] = r

X = normalize(ratings_matrix, norm="l2")
y = np.array([ratings_matrix[u][ratings_matrix[u] > 0].mean()
              if (ratings_matrix[u] > 0).any() else 3.0
              for u in range(N_USERS)])

X_train_sk = X[:int(N_USERS * 0.8)]
X_test_sk  = X[int(N_USERS * 0.8):]
y_train_sk = y[:int(N_USERS * 0.8)]
y_test_sk  = y[int(N_USERS * 0.8):]

with mlflow.start_run(run_name="knn_sklearn") as run:
    sklearn_run_id = run.info.run_id
    knn = KNeighborsRegressor(n_neighbors=10, metric="cosine")
    knn.fit(X_train_sk, y_train_sk)
    preds = knn.predict(X_test_sk)
    val_rmse = float(np.sqrt(mean_squared_error(y_test_sk, preds)))

    mlflow.log_params({"n_neighbors": 10, "metric": "cosine"})
    mlflow.log_metric("final_val_rmse", val_rmse)
    mlflow.set_tag("framework", "sklearn")
    mlflow.set_tag("model_type", "KNN")

    sig = infer_signature(X_train_sk, y_train_sk)
    mlflow.sklearn.log_model(knn, name="model", signature=sig)
    print(f"  sklearn KNN  val_rmse={val_rmse:.4f}")

print("  [분기 B 완료]")


# ── 결과 비교 ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("프레임워크별 결과 비교 (search_runs)")
print("=" * 60)

runs_df = mlflow.search_runs(
    experiment_names=["recsys_pytorch_vs_sklearn"],
    order_by=["metrics.final_val_rmse ASC"],
)

if not runs_df.empty:
    cols = ["tags.mlflow.runName", "tags.framework", "tags.model_type",
            "metrics.final_val_rmse"]
    available = [c for c in cols if c in runs_df.columns]
    print(runs_df[available].dropna(subset=["metrics.final_val_rmse"]).to_string(index=False))

print("\n완료! MLflow UI > Experiments > recsys_pytorch_vs_sklearn 에서")
print("PyTorch와 sklearn의 val_rmse를 차트로 비교해 보세요.")
