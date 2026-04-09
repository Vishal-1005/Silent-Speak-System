#!/usr/bin/env python3
# ---------------------------------------------------------------
# SIGN LANGUAGE DETECTION — MODERN MODULAR SINGLE-FILE VERSION
# ---------------------------------------------------------------

import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
import cv2
import time
import numpy as np
import tensorflow as tf
from dataclasses import dataclass
from typing import List, Optional
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense , Dropout
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score
import mediapipe as mp
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc , classification_report
from sklearn.preprocessing import label_binarize
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# import seaborn as sns

# ===============================================================
# CONFIG CLASS (modifies application behavior)
# ===============================================================
@dataclass
class AppConfig:
    data_path: str = "MP_Data"
    model_path: str = "model.h5"
    model_weights_path: str = "model_weights.h5"

    # Full Mediapipe Holistic feature vector: 1662 values
    feature_vector_length: int = 1662

    # Default values (user can override interactively)
    sequence_length: int = 30
    sequences_per_sign: int = 30
    training_epochs: int = 2000

    # Drawing palette (Material Design)
    palette: dict = None

    def __post_init__(self):
        self.palette = {
            "face": (66, 133, 244),
            "pose": (52, 168, 83),
            "left_hand": (251, 188, 5),
            "right_hand": (234, 67, 53),
            "prob_bg": (33, 150, 243),
        }


# =================================s==============================
# MEDIAPIPE HANDLER
# ===============================================================
class MediapipeHandler:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils

    def detect(self, image, model):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = model.process(rgb)
        rgb.flags.writeable = True
        out_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return out_image, results

    def draw_landmarks(self, image, results, palette):
        draw = self.mp_drawing
        holistic = self.mp_holistic

        # Face
        if results.face_landmarks:
            draw.draw_landmarks(
                image, results.face_landmarks,
                holistic.FACEMESH_TESSELATION,
                draw.DrawingSpec(color=palette["face"], thickness=1, circle_radius=1),
            )

        # Pose
        if results.pose_landmarks:
            draw.draw_landmarks(
                image, results.pose_landmarks,
                holistic.POSE_CONNECTIONS,
                draw.DrawingSpec(color=palette["pose"], thickness=2, circle_radius=2),
            )

        # Left Hand
        if results.left_hand_landmarks:
            draw.draw_landmarks(
                image, results.left_hand_landmarks,
                holistic.HAND_CONNECTIONS,
                draw.DrawingSpec(color=palette["left_hand"], thickness=2, circle_radius=2),
            )

        # Right Hand
        if results.right_hand_landmarks:
            draw.draw_landmarks(
                image, results.right_hand_landmarks,
                holistic.HAND_CONNECTIONS,
                draw.DrawingSpec(color=palette["right_hand"], thickness=2, circle_radius=2),
            )

    @staticmethod
    def extract_keypoints(results):
        # Pose (33 × 4)
        pose = np.array([[p.x, p.y, p.z, p.visibility]
                         for p in results.pose_landmarks.landmark]).flatten() \
            if results.pose_landmarks else np.zeros(33 * 4)

        # Face (468 × 3)
        face = np.array([[f.x, f.y, f.z]
                         for f in results.face_landmarks.landmark]).flatten() \
            if results.face_landmarks else np.zeros(468 * 3)

        # Hands (21 × 3 each)
        lh = np.array([[h.x, h.y, h.z]
                       for h in results.left_hand_landmarks.landmark]).flatten() \
            if results.left_hand_landmarks else np.zeros(21 * 3)

        rh = np.array([[h.x, h.y, h.z]
                       for h in results.right_hand_landmarks.landmark]).flatten() \
            if results.right_hand_landmarks else np.zeros(21 * 3)

        return np.concatenate([pose, face, lh, rh])


# ===============================================================
# DATASET HANDLING
# ===============================================================
class DatasetManager:
    def __init__(self, cfg: AppConfig, signs: List[str]):
        self.cfg = cfg
        self.signs = signs
        self.mp_handler = MediapipeHandler()

        if not os.path.exists(cfg.data_path):
            os.mkdir(cfg.data_path)

    def prepare_folders(self):
        for sign in self.signs:
            sign_dir = os.path.join(self.cfg.data_path, sign)
            os.makedirs(sign_dir, exist_ok=True)

            for seq in range(self.cfg.sequences_per_sign):
                os.makedirs(os.path.join(sign_dir, str(seq)), exist_ok=True)

    def collect(self):
        self.prepare_folders()

        cap = cv2.VideoCapture(0)
        holistic = self.mp_handler.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        with holistic as model:
            for sign in self.signs:
                for seq in range(self.cfg.sequences_per_sign):
                    for frame_num in range(self.cfg.sequence_length):

                        ret, frame = cap.read()
                        if not ret:
                            continue

                        image, results = self.mp_handler.detect(frame, model)
                        self.mp_handler.draw_landmarks(image, results, self.cfg.palette)

                        if frame_num == 0:

                             for i in range(3, 0, -1):
                                 ret, frame = cap.read()
                                 if not ret:
                                     continue
                                 image, results = self.mp_handler.detect(frame, model)
                                 self.mp_handler.draw_landmarks(image, results, self.cfg.palette)

                                 cv2.putText(image, f"Start: {sign} (seq {seq})",
                                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                        1, (0, 255, 0), 3)
                                 cv2.imshow("Collecting Data", image)
                                 cv2.waitKey(1000)

                             ret, frame = cap.read()
                             image, results = self.mp_handler.detect(frame, model)
                             self.mp_handler.draw_landmarks(image, results, self.cfg.palette)

                             cv2.putText(image, "START!",
                                         (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                         1, (0, 255, 0), 3)
                             cv2.imshow("Collecting Data", image)
                             cv2.waitKey(500)

                        keypoints = self.mp_handler.extract_keypoints(results)
                        np.save(os.path.join(self.cfg.data_path, sign, str(seq), f"{frame_num}.npy"), keypoints)

                        cv2.imshow("Collecting Data", image)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            cap.release()
                            return

        cap.release()
        cv2.destroyAllWindows()

    def load_dataset(self):
        sequences, labels = [], []
        label_map = {label: i for i, label in enumerate(self.signs)}

        for sign in self.signs:
            sign_dir = os.path.join(self.cfg.data_path, sign)
            sequences_in_sign = sorted(os.listdir(sign_dir))

            for seq in sequences_in_sign:
                window = []
                for f in range(self.cfg.sequence_length):
                    window.append(np.load(os.path.join(sign_dir, seq, f"{f}.npy")))
                sequences.append(window)
                labels.append(label_map[sign])

        return np.array(sequences), to_categorical(labels).astype(int)


# ===============================================================
# MODEL CREATION + TRAINING
# ===============================================================
class ModelHandler:
    def __init__(self, cfg: AppConfig, num_classes: int):
        self.cfg = cfg
        self.num_classes = num_classes
        self.model = None

    def build_lstm_model(self):
        model = Sequential()
        model.add(LSTM(64, return_sequences=True,
                       activation='relu',
                       input_shape=(self.cfg.sequence_length, self.cfg.feature_vector_length)))
        model.add(Dropout(0.3))
        model.add(LSTM(128, return_sequences=True, activation='relu'))
        model.add(Dropout(0.3))   # ✅ ADD HERE

        model.add(LSTM(64, return_sequences=False, activation='relu'))
        model.add(Dropout(0.3))   # ✅ ADD HERE

        model.add(Dense(64, activation='relu'))
        Dropout(0.2)
        model.add(Dense(32, activation='relu'))
        model.add(Dense(self.num_classes, activation='softmax'))

        optimizer = Adam(
            learning_rate=0.0003,   # 🔽 slower learning → more stable
            clipnorm=1.0            # 🔥 prevents exploding gradients
        )

        model.compile(optimizer=optimizer, loss='categorical_crossentropy',
                      metrics=['categorical_accuracy'])
        self.model = model


    def train(self, X, y):

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42
        )

        print(f"Train shape: {X_train.shape}")
        print(f"Validation shape: {X_val.shape}")
        print(f"Test shape: {X_test.shape}")

        # =========================
        # 2. EARLY STOPPING
        # =========================
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )

        # =========================
        # 3. TRAIN MODEL
        # =========================
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.cfg.training_epochs,
            batch_size=16,
            verbose=1,
            callbacks=[early_stop]
        )

        # =========================
        # 4. TEST EVALUATION
        # =========================
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_test, axis=1)
        print("y_true:", y_true)
        print("y_pred:", y_pred_classes)
        acc = accuracy_score(y_true, y_pred_classes)
        print("✅ Final Test Accuracy:", acc)
        actions = ['hello', 'thanks', 'yes', 'no', 'please', 'fine', 'same']  # your classes
        print("Classification Report:\n")
        print(classification_report(y_true, y_pred_classes, target_names=actions))
        # =========================
        # 5. CONFUSION MATRIX
        # =========================
        cm = confusion_matrix(y_true, y_pred_classes)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap='Blues')
        plt.title("Confusion Matrix")
        plt.show()

        # # =========================
        # # 6. ROC CURVE (BINARY - FINAL)
        # # =========================
        # y_score = self.model.predict(X_test)

        # print("y_score shape:", y_score.shape)

        # plt.figure(figsize=(8,6))

        # # If output is (N,1)
        # if y_score.shape[1] == 1:
        #     y_score_flat = y_score.reshape(-1)
        # else:
        #     # If (N,2) → take probability of class 1
        #     y_score_flat = y_score[:, 1]

        # # ROC
        # fpr, tpr, _ = roc_curve(y_true, y_score_flat)
        # roc_auc = auc(fpr, tpr)

        # plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {roc_auc:.2f}')
        # plt.plot([0, 1], [0, 1], 'k--', linewidth=2)

        # plt.title('ROC Curve', fontsize=14)
        # plt.xlabel('False Positive Rate')
        # plt.ylabel('True Positive Rate')

        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()

        # plt.savefig("roc_curve.png")
        # plt.show()
        # =========================
        # 7. ACCURACY GRAPH
        # =========================
        plt.figure(figsize=(10,6))

        plt.plot(history.history['categorical_accuracy'], label='Training', linewidth=2)
        plt.plot(history.history['val_categorical_accuracy'], label='Validation', linewidth=2)

        plt.title('Training and Validation Accuracy', fontsize=14)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)

        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.tight_layout()

        plt.savefig("accuracy_graph.png")  # 🔥 save for report
        plt.show()
        # =========================
        # 7. LOSS GRAPH
        # =========================
        plt.figure(figsize=(10,6))

        plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
        plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)

        plt.title('Training and Validation Loss', fontsize=14)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)

        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.tight_layout()

        plt.savefig("loss_graph.png")  # 🔥 save
        plt.show()


#         X_train, X_test, y_train, y_test = train_test_split(
#             X, y, test_size=0.2
#         )
# #         early_stop = EarlyStopping(
# #         monitor='val_loss',     # watch validation loss
# #         patience=4,            # wait 10 epochs
# #         restore_best_weights=True
# # )
#         history = self.model.fit(X_train, y_train,epochs=self.cfg.training_epochs,validation_data=(X_test, y_test), batch_size=8,callbacks=[early_stop])
#         predictions = np.argmax(self.model.predict(X_test), axis=1)
#         real = np.argmax(y_test, axis=1)
#         print("Accuracy:", accuracy_score(real, predictions))
#         # 🔥 Get prediction probabilities
#         y_score = self.model.predict(X_test)

#         # Number of classes
#         n_classes = y.shape[1]

#         if y_score.shape[1] != n_classes:
#             print("⚠️ ROC skipped: shape mismatch")
#             return

#         # Convert labels to binary format
#         y_test_bin = label_binarize(np.argmax(y_test, axis=1), classes=range(n_classes))

#         # Plot ROC
#         plt.figure()

#         for i in range(n_classes):
#             fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
#             roc_auc = auc(fpr, tpr)

#             plt.plot(fpr, tpr, label=f'{self.cfg.sequence_length}-Class {i} (AUC = {roc_auc:.2f})')

#         # Random baseline
#         plt.plot([0, 1], [0, 1], 'k--')

#         plt.title('ROC Curve (Multi-Class)')
#         plt.xlabel('False Positive Rate')
#         plt.ylabel('True Positive Rate')
#         plt.legend()
#         plt.grid(True)

#         plt.show()

#         plt.figure(figsize=(8,5))

#         # Plot accuracy
#         plt.plot(history.history['categorical_accuracy'], label='Training', linewidth=2)
#         plt.plot(history.history['val_categorical_accuracy'], label='Validation', linewidth=2)

#         # Titles and labels
#         plt.title('Model Accuracy', fontsize=14)
#         plt.xlabel('Epoch', fontsize=12)
#         plt.ylabel('Accuracy', fontsize=12)

#         # Grid (light)
#         plt.grid(True, linestyle='--', alpha=0.6)

#         # Legend
#         plt.legend()

#         plt.tight_layout()
#         plt.show()
        
        
        # # Get prediction probabilities
        # y_score = self.model.predict(X_test)

        # # Convert labels to binary (one-vs-rest)
        # n_classes = y.shape[1]
        # y_test_bin = label_binarize(np.argmax(y_test, axis=1), classes=range(n_classes))

        # # Plot ROC curve for each class
        # plt.figure()

        # for i in range(n_classes):
        #     fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        #     roc_auc = auc(fpr, tpr)
        #     plt.plot(fpr, tpr, label=f'Class {i} (AUC = {roc_auc:.2f})')

        # # Random guess line
        # plt.plot([0, 1], [0, 1], 'k--')

        # plt.title('ROC Curve (Multi-Class)')
        # plt.xlabel('False Positive Rate')
        # plt.ylabel('True Positive Rate')
        # plt.legend()
        # plt.show()

    def save(self):
        self.model.save(self.cfg.model_path)
        self.model.save_weights(self.cfg.model_weights_path)

    def load(self):
        self.model = tf.keras.models.load_model(self.cfg.model_path)
        self.model.load_weights(self.cfg.model_weights_path)


# ===============================================================
# INFERENCE (webcam or video)
# ===============================================================
class InferenceEngine:
    def __init__(self, cfg: AppConfig, signs: List[str], model):
        self.cfg = cfg
        self.signs = signs
        self.model = model
        self.mp_handler = MediapipeHandler()

    def visualize_probabilities(self, frame, probs):
        bar_h = 25
        spacing = 35

        for i, p in enumerate(probs):
            cv2.rectangle(frame, (10, 10 + i * spacing),
                          (int(10 + p * 300), 10 + i * spacing + bar_h),
                          self.cfg.palette["prob_bg"], -1)
            cv2.putText(frame, f"{self.signs[i]}: {p:.2f}",
                        (15, 10 + i * spacing + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return frame

    def run(self, video_source=0):
        cap = cv2.VideoCapture(video_source)
        holistic = self.mp_handler.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        sequence = []
        display_text = ""
        with holistic as model:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                image, results = self.mp_handler.detect(frame, model)
                self.mp_handler.draw_landmarks(image, results, self.cfg.palette)

                keypoints = self.mp_handler.extract_keypoints(results)
                sequence.append(keypoints)
                sequence = sequence[-self.cfg.sequence_length:]

                # ✅ Always show camera (DO NOT BLOCK THIS)
                h, w, _ = image.shape

                


                if len(sequence) == self.cfg.sequence_length:

                    # ✅ Check if hand is present
                    if results.left_hand_landmarks or results.right_hand_landmarks:

                        res = self.model.predict(np.expand_dims(sequence, axis=0))[0]
                        pred_idx = np.argmax(res)
                        confidence = res[pred_idx]
                        label = self.signs[pred_idx]

                        if confidence > 0.85:
                            display_text = f"{label}: {confidence*100:.1f}%"

                            h, w, _ = image.shape

                            if results.pose_landmarks:
                                landmarks = results.pose_landmarks.landmark

                                x_coords = [int(lm.x * w) for lm in landmarks]
                                y_coords = [int(lm.y * h) for lm in landmarks]

                                x_min, x_max = min(x_coords), max(x_coords)
                                y_min, y_max = min(y_coords), max(y_coords)

                                pad = 20
                                x_min = max(0, x_min - pad)
                                y_min = max(0, y_min - pad)
                                x_max = min(w, x_max + pad)
                                y_max = min(h, y_max + pad)

                                cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                                cv2.rectangle(image, (x_min, y_min - 40), (x_min + 250, y_min), (0, 255, 0), -1)

                                cv2.putText(image, display_text, (x_min + 5, y_min - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

                    # ✅ 👉 ADD THIS BLOCK HERE (VERY IMPORTANT)
                    if not (results.left_hand_landmarks or results.right_hand_landmarks):
                        cv2.putText(image, "Show Hand Gesture",
                                    (30, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 0, 255), 2)

                    # ✅ SHOW FRAME
                    cv2.imshow("Live Detection", image)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break    
                # if len(sequence) == self.cfg.sequence_length:
                #     res = self.model.predict(np.expand_dims(sequence, axis=0))[0]
                #     # image = self.visualize_probabilities(image, res)
                #     pred_idx = np.argmax(res)
                #     confidence = res[pred_idx]
                #     label = self.signs[pred_idx]
                #     if confidence > 0.85:
                #         display_text = f"{label}: {confidence*100:.1f}%"
                #     else:
                #         display_text = ""

                #     # 🔥 OBJECT-DETECTION STYLE UI (BODY BASED)


                #     h, w, _ = image.shape

                #     if results.pose_landmarks:
                #         landmarks = results.pose_landmarks.landmark

                #         x_coords = [int(lm.x * w) for lm in landmarks]
                #         y_coords = [int(lm.y * h) for lm in landmarks]

                #         x_min, x_max = min(x_coords), max(x_coords)
                #         y_min, y_max = min(y_coords), max(y_coords)

                #         # Padding
                #         pad = 20
                #         x_min = max(0, x_min - pad)
                #         y_min = max(0, y_min - pad)
                #         x_max = min(w, x_max + pad)
                #         y_max = min(h, y_max + pad)

                #         # 🔥 Green bounding box
                #         cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                #         # 🔥 Label background (TOP)
                #         label_width = 250
                #         cv2.rectangle(image, (x_min, y_min - 40), (x_min + label_width, y_min), (0, 255, 0), -1)

                #         # 🔥 Text (black like YOLO)
                #         cv2.putText(image, display_text, (x_min + 5, y_min - 10),
                #                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                #         # ❗ No hand detected case
                #         if not (results.left_hand_landmarks or results.right_hand_landmarks):
                #             cv2.putText(image, "Show Hand Gesture",
                #                         (30, 50),
                #                         cv2.FONT_HERSHEY_SIMPLEX,
                #                         1, (0, 0, 255), 2)
                

        cap.release()
        cv2.destroyAllWindows()


# ===============================================================
# GPU SELECTION
# ===============================================================
def configure_gpu():
    choice = input("Use GPU? (y/n): ").strip().lower()
    if choice == "n":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        print("GPU disabled. Running on CPU.")
    else:
        print("GPU enabled (if available).")


# ===============================================================
# MAIN CONSOLE APPLICATION
# ===============================================================
def main():
    print("\n=== SIGN LANGUAGE DETECTION SYSTEM ===\n")

    # GPU Config
    configure_gpu()

    # User selects signs
    signs = input("Enter signs separated by commas: ").split(",")
    signs = [s.strip() for s in signs if s.strip()]

    # User config overrides
    cfg = AppConfig()
    cfg.sequence_length = int(input("Frames per sequence (default 30): ") or 30)
    cfg.sequences_per_sign = int(input("Sequences per sign (default 30): ") or 30)
    cfg.training_epochs = int(input("Training epochs (default 100): ") or 100)

    dataset = DatasetManager(cfg, signs)
    model_handler = ModelHandler(cfg, len(signs))

    print("\nSELECT MODE:")
    print("1. Collect Dataset")
    print("2. Train Model")
    print("3. Live Detection (Webcam)")
    print("4. Video File Detection")
    choice = input("Your choice: ").strip()

    if choice == "1":
        dataset.collect()

    elif choice == "2":
        X, y = dataset.load_dataset()
        X = X / np.max(X)
        model_handler.build_lstm_model()
        model_handler.train(X, y)
        model_handler.save()

    elif choice == "3":
        model_handler.load()
        engine = InferenceEngine(cfg, signs, model_handler.model)
        engine.run(0)

    elif choice == "4":
        path = input("Video file path: ")
        model_handler.load()
        engine = InferenceEngine(cfg, signs, model_handler.model)
        engine.run(path)

    else:
        print("Invalid choice.")


# ---------------------------------------------------------------
if __name__ == "__main__":
    main()