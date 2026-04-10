"""
Step 04 - Autologging
=====================
mlflow.sklearn.autolog()으로 보일러플레이트 없이 자동으로 모든 정보를 기록합니다.

배울 것:
- mlflow.sklearn.autolog()               : sklearn 자동 로깅 활성화
- mlflow.autolog()                       : 모든 지원 라이브러리 자동 로깅
- autolog 옵션:
    log_models=True          → 모델을 artifact로 저장
    log_input_examples=True  → 입력 데이터 샘플 저장
    log_model_signatures=True→ 입력/출력 스키마 자동 추론
    max_tuning_runs=None     → GridSearchCV의 각 CV fold 결과 기록 한도
- autolog가 자동으로 캡처하는 것:
    • 하이퍼파라미터 (estimator의 get_params())
    • 학습/검증 메트릭
    • 모델 artifact (MLmodel 포맷)
    • feature importance (지원 모델의 경우)
    • 훈련 데이터 스키마 (input_example)

시나리오:
  유저 feature → 평점 예측 문제를 sklearn Pipeline으로 구성하고
  autolog로 실험을 기록합니다.
"""

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error

mlflow.set_tracking_uri("../mlruns")

# ── 데이터 준비: 유저 feature → 특정 아이템 평점 예측 ────────────────────────
np.random.seed(7)
n_samples = 300
n_features = 20  # 유저 행동 feature (클릭 수, 체류 시간 등 시뮬레이션)

X = np.random.randn(n_samples, n_features)
# 진짜 가중치를 임의로 정하고 노이즈 추가
true_weights = np.random.randn(n_features)
y = X @ true_weights + np.random.randn(n_samples) * 0.5
y = np.clip(y, 1, 5)  # 평점 범위 1~5

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

feature_names = [f"feature_{i}" for i in range(n_features)]
X_train_df = pd.DataFrame(X_train, columns=feature_names)
X_test_df  = pd.DataFrame(X_test,  columns=feature_names)


# ── 실험 1: 기본 autolog ──────────────────────────────────────────────────────
print("=" * 60)
print("실험 1: 기본 mlflow.sklearn.autolog()")
print("=" * 60)

mlflow.set_experiment("recsys_autolog")

# autolog를 활성화하면 이후 sklearn fit() 호출이 자동으로 기록됩니다.
mlflow.sklearn.autolog(
    log_models=True,
    log_input_examples=True,   # 훈련 데이터 샘플 저장
    log_model_signatures=True, # 입력/출력 스키마 자동 추론
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svd", TruncatedSVD(n_components=10)),
    ("ridge", Ridge(alpha=1.0)),
])

with mlflow.start_run(run_name="pipeline_autolog"):
    pipeline.fit(X_train_df, y_train)
    preds = pipeline.predict(X_test_df)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    # autolog가 이미 훈련 메트릭을 기록하지만, 테스트 메트릭은 수동으로 추가합니다.
    mlflow.log_metric("test_rmse", rmse)
    print(f"  Test RMSE: {rmse:.4f}")

# autolog 비활성화 (다음 실험에 영향 주지 않도록)
mlflow.sklearn.autolog(disable=True)


# ── 실험 2: GridSearchCV와 autolog ───────────────────────────────────────────
print("\n" + "=" * 60)
print("실험 2: GridSearchCV + autolog (max_tuning_runs 설정)")
print("=" * 60)

# GridSearchCV를 사용하면 각 파라미터 조합을 child run으로 기록합니다.
mlflow.sklearn.autolog(
    log_models=True,
    max_tuning_runs=6,  # 최대 6개의 child run만 기록 (None이면 전부)
)

param_grid = {
    "svd__n_components": [5, 10],
    "ridge__alpha": [0.1, 1.0, 10.0],
}

gs = GridSearchCV(
    Pipeline([
        ("scaler", StandardScaler()),
        ("svd", TruncatedSVD()),
        ("ridge", Ridge()),
    ]),
    param_grid=param_grid,
    cv=3,
    scoring="neg_root_mean_squared_error",
    refit=True,
)

with mlflow.start_run(run_name="gridsearch_autolog"):
    gs.fit(X_train_df, y_train)
    best_preds = gs.best_estimator_.predict(X_test_df)
    test_rmse = np.sqrt(mean_squared_error(y_test, best_preds))
    mlflow.log_metric("test_rmse", test_rmse)
    print(f"  Best params : {gs.best_params_}")
    print(f"  Best CV RMSE: {-gs.best_score_:.4f}")
    print(f"  Test RMSE   : {test_rmse:.4f}")

mlflow.sklearn.autolog(disable=True)


# ── 실험 3: mlflow.autolog() (전체 통합) ─────────────────────────────────────
print("\n" + "=" * 60)
print("실험 3: mlflow.autolog() - 라이브러리 통합 자동 감지")
print("=" * 60)

# mlflow.autolog()는 import된 라이브러리를 자동 감지합니다.
mlflow.autolog(log_models=False)  # 모델 저장 제외

with mlflow.start_run(run_name="autolog_unified"):
    simple_model = Ridge(alpha=5.0)
    simple_model.fit(X_train, y_train)
    preds = simple_model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, preds))
    mlflow.log_metric("test_rmse", test_rmse)
    print(f"  Test RMSE: {test_rmse:.4f}")

mlflow.autolog(disable=True)

print("\n완료! MLflow UI에서 autolog가 기록한 파라미터/메트릭/모델을 확인하세요.")
print("GridSearchCV의 child run 구조도 확인해 보세요.")
