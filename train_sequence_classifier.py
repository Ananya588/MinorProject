import pickle

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    import tensorflow as tf
except ImportError:
    tf = None

INPUT_PATH = "data_words.pickle"
OUTPUT_PATH = "model_words.p"
TF_MODEL_PATH = "model_words.keras"


def get_cv_folds(labels):
    _, counts = np.unique(labels, return_counts=True)
    min_class_count = int(np.min(counts))
    return max(2, min(5, min_class_count))


def filter_rare_classes(data, labels, min_samples=2):
    unique, counts = np.unique(labels, return_counts=True)
    valid_classes = {label for label, count in zip(unique, counts) if count >= min_samples}
    removed_classes = {str(label): int(count) for label, count in zip(unique, counts) if count < min_samples}

    if not removed_classes:
        return data, labels, removed_classes

    keep_mask = np.asarray([label in valid_classes for label in labels], dtype=bool)
    return data[keep_mask], labels[keep_mask], removed_classes


def build_lstm_model(sequence_length, feature_size, num_classes):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(sequence_length, feature_size)),
            tf.keras.layers.Masking(mask_value=0.0),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_lstm(data, labels, label_encoder):
    x_train, x_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=0.2,
        shuffle=True,
        stratify=labels,
        random_state=42,
    )

    model = build_lstm_model(data.shape[1], data.shape[2], len(label_encoder.classes_))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]

    model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=16,
        verbose=1,
        callbacks=callbacks,
    )

    predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
    accuracy = accuracy_score(y_test, predictions)
    print(f"LSTM test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_, zero_division=0))

    model.save(TF_MODEL_PATH)
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(
            {
                "backend": "tensorflow",
                "model_path": TF_MODEL_PATH,
                "classes": label_encoder.classes_.tolist(),
                "sequence_length": data.shape[1],
                "feature_size": data.shape[2],
            },
            f,
        )
    print(f"Saved TensorFlow sequence model metadata to {OUTPUT_PATH}")


def train_sklearn_fallback(data, labels, label_encoder):
    flat_data = data.reshape(data.shape[0], -1)
    x_train, x_test, y_train, y_test = train_test_split(
        flat_data,
        labels,
        test_size=0.2,
        shuffle=True,
        stratify=labels,
        random_state=42,
    )

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=400, random_state=42),
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    cv_folds = get_cv_folds(y_train)
    cv_scores = cross_val_score(model, x_train, y_train, cv=cv_folds)

    print(f"Temporal fallback test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_, zero_division=0))
    print(f"{cv_folds}-fold cross-validation scores:", cv_scores)
    print(f"Mean cross-validation score: {np.mean(cv_scores) * 100:.2f}%")

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(
            {
                "backend": "sklearn",
                "model": model,
                "classes": label_encoder.classes_.tolist(),
                "sequence_length": data.shape[1],
                "feature_size": data.shape[2],
                "flattened": True,
            },
            f,
        )
    print(f"Saved sklearn sequence model to {OUTPUT_PATH}")


def main():
    with open(INPUT_PATH, "rb") as f:
        data_dict = pickle.load(f)

    data = np.asarray(data_dict["data"], dtype=np.float32)
    raw_labels = np.asarray([str(label).strip().upper() for label in data_dict["labels"]])
    data, raw_labels, removed_classes = filter_rare_classes(data, raw_labels, min_samples=2)

    if removed_classes:
        print("Skipping underrepresented classes:", removed_classes)

    if data.size == 0 or len(np.unique(raw_labels)) < 2:
        raise ValueError("Not enough valid sequence classes remain to train model_words.p.")

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(raw_labels)

    print("Sequence data shape:", data.shape)
    print("Classes:", label_encoder.classes_.tolist())

    if tf is not None:
        print("TensorFlow detected. Training LSTM sequence model.")
        train_lstm(data, encoded_labels, label_encoder)
    else:
        print("TensorFlow not available. Training sklearn temporal fallback model.")
        train_sklearn_fallback(data, encoded_labels, label_encoder)


if __name__ == "__main__":
    main()
