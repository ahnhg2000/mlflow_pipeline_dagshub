# ============================================================
# Titanic 생존 예측
# Pipeline을 이용한 Random Forest / SVM / XGBoost 자동 비교
#
# train_titanic.csv → 학습 + Validation(Cross Validation)
# test_titanic.csv  → 정답 없는 최종 테스트
# ============================================================

import os
from datetime import datetime

import pandas as pd
import numpy as np

# 실험 추적 및 DagsHub 연동
import mlflow
import mlflow.sklearn
import dagshub

# 전처리
from sklearn.model_selection import cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# SVM 확률 보정
from sklearn.calibration import CalibratedClassifierCV

# 모델
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# ============================================================
# 0. DagsHub 및 MLflow 실험 설정
# ============================================================

# DagsHub 저장소 정보
DAGSHUB_REPO_OWNER = "ahnhg2000"
DAGSHUB_REPO_NAME = "mlflow_pipeline_dagshub"

# 실험(Experiment) 및 실행(Run) 구분용 이름 설정
# 실험 목적이나 변경사항에 따라 RUN_TAG를 바꿔 실행하면 DagsHub에서 비교하기 쉽습니다.
EXPERIMENT_NAME = "titanic-survival-comparison"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_TAG = "baseline"  # 예: "baseline", "feature_v2", "tuned_xgb" 등
CV_FOLDS = 5

# DagsHub MLflow Tracking 초기화
dagshub.init(
    repo_owner=DAGSHUB_REPO_OWNER,
    repo_name=DAGSHUB_REPO_NAME,
    mlflow=True
)
mlflow.set_experiment(EXPERIMENT_NAME)

# 실행 위치와 무관하게 데이터셋 경로를 찾을 수 있도록 기준 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# ============================================================
# 1. 데이터 로드
# ============================================================

# train_titanic.csv
# → Survived 정답이 있음
# → 학습 + 5-Fold Validation에 사용

# test_titanic.csv
# → Survived 정답이 없음
# → 최종 예측에만 사용

train_df = pd.read_csv(
    os.path.join(DATASET_DIR, "train_titanic.csv")
)

test_df = pd.read_csv(
    os.path.join(DATASET_DIR, "test_titanic.csv")
)

print("Train 데이터 크기:", train_df.shape)
print("Test 데이터 크기 :", test_df.shape)

print("\nTrain 데이터:")
print(train_df.head())

# ============================================================
# 2. 불필요한 컬럼 제거
# ============================================================

# PassengerId, Name, Ticket, Cabin 등은
# 기본 예제에서는 제외

drop_cols = [
    "PassengerId",
    "Name",
    "Ticket",
    "Cabin"
]

train_df = train_df.drop(
    columns=[
        col for col in drop_cols
        if col in train_df.columns
    ],
    errors="ignore"
)

test_df = test_df.drop(
    columns=[
        col for col in drop_cols
        if col in test_df.columns
    ],
    errors="ignore"
)

# ============================================================
# 3. X, y 분리
# ============================================================

# Train 데이터
# X → Feature
# y → Target(Survived)

X_train = train_df.drop(
    "Survived",
    axis=1
)

y_train = train_df["Survived"]


# Test 데이터
# 정답(Survived)이 없으므로 X_test만 존재

X_test = test_df

# ============================================================
# 4. 수치형 / 범주형 컬럼 자동 구분
# ============================================================

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()


print("\n수치형 컬럼:")
print(numeric_features)

print("\n범주형 컬럼:")
print(categorical_features)

# ============================================================
# 5. 수치형 데이터 전처리 Pipeline
# ============================================================

numeric_transformer = Pipeline(
    steps=[

        # 결측치 → 중앙값으로 처리
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        # SVM 등을 위해 스케일링
        (
            "scaler",
            StandardScaler()
        )
    ]
)

# 6. 범주형 데이터 전처리 Pipeline
# ============================================================

categorical_transformer = Pipeline(
    steps=[

        # 결측치 → 가장 많이 나온 값
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        # 문자열 범주 → One-Hot Encoding
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

# ============================================================
# 7. 전체 전처리기 구성
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[

        (
            "num",
            numeric_transformer,
            numeric_features
        ),

        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

# ============================================================
# 8. Train / Test 데이터
# ============================================================

# 이미 파일 자체가 분리되어 있으므로
# train_test_split()을 사용하지 않습니다.
#
# train_titanic.csv
# → 학습 + 5-Fold Validation
#
# test_titanic.csv
# → 정답 없는 최종 테스트

print("\n학습 데이터:", X_train.shape)
print("최종 테스트 데이터:", X_test.shape)

# ============================================================
# 9. 비교할 모델 정의
# ============================================================

models = {

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    "Random Forest":

        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1  # CPU의 사용 가능한 모든 코어를 사용
        ),


    # --------------------------------------------------------
    # SVM
    # --------------------------------------------------------
    #
    # 확률을 얻으려면 SVM은 probability가 필요한데
    # 최신 scikit-learn에서는 deprecated 되었기 때문에
    # 아래에서 CalibratedClassifierCV를 사용
    # --------------------------------------------------------

    "SVM":

        CalibratedClassifierCV(
            SVC(
                kernel="rbf",  # 데이터가 직선 하나로 구분되지 않는 경우에도 복잡한 경계를 만들어 분류
                C=1.0,  # C=1.0 은 기본적인 시작값 (C 작음: 오분류를 어느정도 허용, 비교적 단순한 경계, C 큼: 오분류를 강하게 줄임, 복잡한 경계)
                random_state=42
            ),
            method="sigmoid",  # 확률을 sigmoid 방식으로 보정
            cv=3,
            ensemble=False
        ),


    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    "XGBoost":

        XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",   # 단순히 0/1을 맞혔는지만 보는 것이 아니라 예측 확률이 실제 정답과 얼마나 차이 나는지 평가하는 지표
            random_state=42
        )
}

# ============================================================
# 10. 모델 자동 학습 및 평가
# ============================================================

results = []

pipelines = {}


for name, model in models.items():

    print("\n")
    print("=" * 60)
    print(f"{name} 모델 학습")
    print("=" * 60)

    # DagsHub에서 실험(Run)을 모델명과 태그/시간으로 명확히 구분
    run_name = f"{RUN_TAG}_{name}_{RUN_TIMESTAMP}"

    with mlflow.start_run(run_name=run_name):

        # 실험 구분용 태그 기록
        mlflow.set_tag("model_name", name)
        mlflow.set_tag("run_tag", RUN_TAG)
        mlflow.set_tag("run_timestamp", RUN_TIMESTAMP)

        # 공통 실험 파라미터 기록
        mlflow.log_params({
            "model_type": name,
            "cv_folds": CV_FOLDS,
            "drop_cols": ",".join(drop_cols),
            "train_rows": len(X_train),
            "feature_count": X_train.shape[1]
        })

        # 모델 하이퍼파라미터 기록 (None 제외, 문자열 길이 제한 준수)
        model_params = {
            f"param_{k}": v
            for k, v in model.get_params().items()
            if v is not None and len(str(v)) <= 250 and k != "estimator"
        }
        if model_params:
            mlflow.log_params(model_params)

        # --------------------------------------------------------
        # 전처리 + 모델을 하나의 Pipeline으로 결합
        # --------------------------------------------------------

        pipeline = Pipeline(
            steps=[

                (
                    "preprocessor",
                    preprocessor
                ),

                (
                    "model",
                    model
                )
            ]
        )


        # Pipeline 저장
        pipelines[name] = pipeline


        # --------------------------------------------------------
        # 5-Fold 교차검증
        # --------------------------------------------------------
        #
        # train_titanic.csv를 5개 Fold로 나눠
        # 학습 / Validation을 반복합니다.
        #
        # test_titanic.csv는 이 과정에서 사용하지 않습니다.
        # --------------------------------------------------------

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring="accuracy",
            n_jobs=-1
        )


        # --------------------------------------------------------
        # 전체 Train 데이터로 최종 학습
        # --------------------------------------------------------

        pipeline.fit(
            X_train,
            y_train
        )


        # --------------------------------------------------------
        # 정답 없는 Test 데이터 예측
        # --------------------------------------------------------

        y_pred_test = pipeline.predict(
            X_test
        )


        # --------------------------------------------------------
        # MLflow 메트릭 및 모델 아티팩트 기록
        # --------------------------------------------------------

        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        mlflow.log_metric("cv_accuracy_mean", cv_mean)
        mlflow.log_metric("cv_accuracy_std", cv_std)

        for fold_idx, score in enumerate(cv_scores, start=1):
            mlflow.log_metric(f"cv_fold_{fold_idx}_accuracy", float(score))

        # 학습된 전처리 + 모델 파이프라인 저장
        # MLflow 3.x 기본값(skops)에서 numpy.dtype / XGBoost 타입 차단 오류를 피하기 위해 cloudpickle 사용
        model_artifact_name = f"pipeline_{name.lower().replace(' ', '_')}"
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name=model_artifact_name,
            serialization_format="cloudpickle"
        )


        # --------------------------------------------------------
        # 결과 저장
        # --------------------------------------------------------

        results.append({

            "Model": name,

            "CV Accuracy Mean":
                cv_mean,

            "CV Accuracy Std":
                cv_std
        })


        # --------------------------------------------------------
        # 상세 결과 출력
        # --------------------------------------------------------

        print(f"\n[ MLflow Run Name: {run_name} ]")
        print("\n[ Cross Validation ]")

        print(
            "Fold별 Accuracy:",
            np.round(
                cv_scores,
                4
            )
        )

        print(
            f"평균 Accuracy: "
            f"{cv_mean:.4f}"
        )

        print(
            f"표준편차: "
            f"{cv_std:.4f}"
        )

        print("\n[ Test Prediction ]")

        print(
            "예측 건수:",
            len(y_pred_test)
        )

        print(
            "예측 결과 일부:",
            y_pred_test[:10]
        )

# ============================================================
# 11. 모델 성능 비교
# ============================================================

results_df = pd.DataFrame(
    results
)


# 평균 CV Accuracy가 높은 순서로 정렬

results_df = results_df.sort_values(
    by=["CV Accuracy Mean", "CV Accuracy Std"],
    ascending=[False, True]
).reset_index(
    drop=True
)


print("\n")
print("=" * 70)
print("최종 모델 성능 비교")
print("=" * 70)


# ------------------------------------------------------------
# DataFrame을 보기 좋게 출력
# ------------------------------------------------------------

print(
    results_df.to_string(
        index=False,
        formatters={
            "CV Accuracy Mean":
                "{:.4f}".format,

            "CV Accuracy Std":
                "{:.4f}".format
        }
    )
)

# ============================================================
# 12. 최고 모델 선택
# ============================================================

# CV Accuracy Mean이 높은 모델을 우선 선택하고,
# 평균이 같으면 CV Accuracy Std가 작은 모델을 선택합니다.

best_model_name = (
    results_df.iloc[0]["Model"]
)

best_pipeline = (
    pipelines[best_model_name]
)


print("\n")
print("=" * 70)

print(
    f"최고 모델: {best_model_name}"
)

print(
    f"최고 CV Accuracy: "
    f"{results_df.iloc[0]['CV Accuracy Mean']:.4f}"   # 첫 번째 행
)

print("=" * 70)

# ============================================================
# 13. 최고 모델 최종 예측
# ============================================================

# 정답이 없는 test_titanic.csv에 대해
# 최종 생존 여부를 예측합니다.

final_pred = best_pipeline.predict(
    X_test
)


print("\n")
print("=" * 70)

print(
    f"최고 모델 최종 예측: "
    f"{best_model_name}"
)

print("=" * 70)


print("\nTest 예측 결과:")
print(final_pred)
