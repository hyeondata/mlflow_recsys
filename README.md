# mlflow_recsys

MLflow를 추천 시스템(RecSys) 테마로 단계별로 실습하며 완전히 익히는 학습 저장소입니다.

## 설치

```bash
pip install -r requirements.txt
```

## 학습 단계

| 단계 | 디렉토리 | 핵심 개념 |
|------|----------|-----------|
| 01 | `step_01_basic_tracking/` | `start_run`, `log_param`, `log_metric`, `set_tag` |
| 02 | `step_02_experiments/` | Experiment 관리, 다중 Run, `search_runs` |
| 03 | `step_03_artifacts/` | `log_artifact`, `log_figure`, `log_dict`, `log_text` |
| 04 | `step_04_autologging/` | `mlflow.sklearn.autolog()` 자동 로깅 |
| 05 | `step_05_model_logging/` | `log_model`, `load_model`, `runs:/` URI |
| 06 | `step_06_model_signature/` | `infer_signature`, `ModelSignature`, `input_example` |
| 07 | `step_07_model_registry/` | 모델 등록, 버전 관리, Staging/Production 전환 |
| 08 | `step_08_custom_pyfunc/` | `PythonModel`, 커스텀 predict 로직 패키징 |
| 09 | `step_09_hyperparameter_tuning/` | 중첩 Run, `search_runs`, 최적 모델 선택 |
| 10 | `step_10_mlflow_projects/` | `MLproject` 파일, `python_env.yaml`, CLI 실행 |
| 11 | `step_11_full_pipeline/` | 전체 end-to-end 파이프라인 통합 |

## 실행 방법

각 단계는 독립적으로 실행 가능합니다:

```bash
cd step_01_basic_tracking
python run.py
```

## MLflow UI 실행

```bash
mlflow ui --port 5000
# 브라우저에서 http://localhost:5000 접속
```
