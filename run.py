from src.teacher.build_teacher import build_teacher_train, compute_teacher_test
from src.surrogate.train_surrogate import train_surrogate_model
from src.surrogate.predict_reliability import predict_reliability
from src.prediction.export_predictions import export_predictions
from src.evaluation.evaluate_error_detection import evaluate_error_detection


def main():
    print("\n==============================")
    print("Step 1: Build teacher reliability for TRAIN")
    print("==============================")
    build_teacher_train()

    print("\n==============================")
    print("Step 2: Train surrogate model")
    print("==============================")
    train_surrogate_model()

    print("\n==============================")
    print("Step 3: Export model predictions")
    print("==============================")
    export_predictions()

    print("\n==============================")
    print("Step 4: Compute teacher reliability for TEST")
    print("==============================")
    compute_teacher_test()

    print("\n==============================")
    print("Step 5: Predict surrogate reliability on TEST")
    print("==============================")
    predict_reliability()

    print("\n==============================")
    print("Step 6: Evaluate error detection performance")
    print("==============================")
    evaluate_error_detection()

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()