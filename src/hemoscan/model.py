"""MobileNetV2 transfer learning for binary ALL vs Normal cell classification.

Implements Phase 4 of HemoScan:

  * MobileNetV2 backbone with pretrained ImageNet weights (``weights='imagenet'``)
  * A suitable binary classification head (GlobalAveragePooling -> Dropout -> Dense(1, sigmoid))
  * Class-imbalance handling via ``sklearn`` balanced class weights
  * Early stopping (restore best weights), learning-rate scheduling (ReduceLROnPlateau),
    and model checkpoints (best model by val_loss saved to disk)
  * Fully reproducible random seeds (Python, NumPy, TensorFlow, PYTHONHASHSEED)
  * Training on the subject-wise prepared dataset (train/val/test splits from
    :mod:`hemoscan.dataset`), with the Phase-3 image pipeline (validation, RGB,
    224x224 resize, MobileNetV2 normalization, training-only augmentation)
  * Saves the best model (Keras ``.keras``) and training history (JSON)

No training results are fabricated -- all metrics come from actual ``model.fit`` /
``model.evaluate`` runs on the prepared data.

The original dataset under ``data/raw/`` is never modified.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import applications, callbacks, layers, models, optimizers
from sklearn.utils.class_weight import compute_class_weight

from PIL import Image as PILImage

from .model_versioning import ensure_version_for_path
from .pipeline import (
    INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    InferenceTransform,
    Pipeline,
    TrainingAugmenter,
    array_to_image,
    image_to_array,
    load_rgb,
    mobilenetv2_normalize,
    resize_image,
)

LABEL_ALL = "ALL"
LABEL_NORMAL = "Normal"
LABEL_TO_INDEX = {LABEL_NORMAL: 0, LABEL_ALL: 1}
INDEX_TO_LABEL = {0: LABEL_NORMAL, 1: LABEL_ALL}


def set_reproducible_seeds(seed: int = 42) -> None:
    """Set Python/NumPy/TensorFlow seeds and deterministic flags for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"


def auto_batch_size() -> int:
    """Pick a batch size adapted to available system RAM (conservative for CPU-only)."""
    try:
        import psutil  # type: ignore

        available_gb = psutil.virtual_memory().available / 1e9
    except Exception:  # pragma: no cover - psutil may be absent
        available_gb = 2.0

    if available_gb < 4.0:
        return 16
    if available_gb < 8.0:
        return 32
    return 64


@dataclass
class TrainingConfig:
    """Configuration for MobileNetV2 transfer-learning training."""

    input_size: tuple[int, int] = INPUT_SIZE
    batch_size: int = field(default_factory=auto_batch_size)
    epochs: int = 50
    base_learning_rate: float = 1e-4
    fine_tune_learning_rate: float = 1e-5
    patience: int = 7
    lr_patience: int = 3
    lr_factor: float = 0.5
    min_lr: float = 1e-7
    seed: int = 42
    model_dir: str = "models"
    model_name: str = "hemoscan_mobilenetv2_best.keras"
    history_name: str = "training_history.json"
    freeze_base: bool = True
    fine_tune: bool = False
    fine_tune_epochs: int = 10
    fine_tune_unfreeze_top_layers: int = 20
    class_imbalance_handling: bool = True
    validation_split_from_train: float = 0.0  # reserved; we use the provided val split


class HemoScanClassifier:
    """MobileNetV2 transfer-learning classifier for ALL vs Normal blood-smear cells."""

    def __init__(self, config: Optional[TrainingConfig] = None) -> None:
        self.config = config or TrainingConfig()
        set_reproducible_seeds(self.config.seed)
        self.model: Optional[keras.Model] = None
        self.history: Optional[dict] = None
        self.class_names: list[str] = [LABEL_NORMAL, LABEL_ALL]
        self._input_shape = (self.config.input_size[0], self.config.input_size[1], 3)

    # ------------------------------------------------------------------ build
    def build_model(self) -> keras.Model:
        """Build the MobileNetV2 transfer-learning model.

        Architecture:
          * MobileNetV2 backbone, ImageNet weights, include_top=False, pooling=avg
          * (optional freeze of backbone)
          * Dropout(0.3)
          * Dense(1, activation='sigmoid')  -- binary ALL vs Normal
        """
        base_model = applications.MobileNetV2(
            input_shape=self._input_shape,
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )

        if self.config.freeze_base:
            base_model.trainable = False

        inputs = keras.Input(shape=self._input_shape)
        x = base_model(inputs, training=False)
        x = layers.Dropout(0.3, name="head_dropout")(x)
        outputs = layers.Dense(1, activation="sigmoid", name="classification")(x)
        model = models.Model(inputs, outputs, name="hemoscan_mobilenetv2")

        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.base_learning_rate),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                keras.metrics.AUC(name="auc"),
                keras.metrics.Precision(name="precision"),
                keras.metrics.Recall(name="recall"),
            ],
        )

        self.model = model
        return model

    def fine_tune(self, unfreeze_top_layers: Optional[int] = None) -> None:
        """Unfreeze the top ``unfreeze_top_layers`` of the backbone for fine-tuning."""
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build_model() first.")

        # Find the MobileNetV2 base submodel.
        base = None
        for layer in self.model.layers:
            if isinstance(layer, applications.MobileNetV2) or "mobilenetv2" in layer.name.lower():
                base = layer
                break
        if base is None:
            raise RuntimeError("MobileNetV2 base not found in model; cannot fine-tune.")

        base.trainable = True
        n = unfreeze_top_layers or self.config.fine_tune_unfreeze_top_layers
        # Freeze all but the top n layers of the backbone.
        for layer in base.layers[:-n]:
            layer.trainable = False

        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.fine_tune_learning_rate),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                keras.metrics.AUC(name="auc"),
                keras.metrics.Precision(name="precision"),
                keras.metrics.Recall(name="recall"),
            ],
        )

    # ------------------------------------------------------------ data pipeline
    @staticmethod
    def _label_to_index(label: str) -> int:
        if label not in LABEL_TO_INDEX:
            raise ValueError(f"Unknown label {label!r}; expected {sorted(LABEL_TO_INDEX)}")
        return LABEL_TO_INDEX[label]

    def _make_tf_dataset(
        self,
        df: pd.DataFrame,
        training: bool = False,
        augment_seed: Optional[int] = None,
    ) -> tf.data.Dataset:
        """Build a tf.data.Dataset from a split DataFrame using the Phase-3 pipeline.

        Each element is ((224,224,3) float32 normalized image, int label).
        """
        paths = df["image_path"].astype(str).tolist()
        labels = np.array([self._label_to_index(l) for l in df["label"].tolist()], dtype=np.int32)

        # One augmenter per dataset (stateful across the epoch) so augmentations
        # vary per sample instead of being identical.
        augmenter = TrainingAugmenter(seed=augment_seed or self.config.seed)

        def _as_python(value):
            """Convert a tf.numpy_function argument to a plain Python value."""
            if hasattr(value, "numpy"):
                return value.numpy()
            return value

        def _load_and_transform(path_tensor, label_tensor):
            path = _as_python(path_tensor).decode("utf-8")
            image = load_rgb(path)  # validate + RGB
            image = resize_image(image, self.config.input_size)

            if training:
                image = augmenter(image)

            arr = image_to_array(image)
            arr = mobilenetv2_normalize(arr)
            return arr.astype(np.float32), np.int32(_as_python(label_tensor))

        def _tf_wrap(path_tensor, label_tensor):
            out_img, out_lbl = tf.numpy_function(
                _load_and_transform,
                [path_tensor, label_tensor],
                [tf.float32, tf.int32],
            )
            out_img.set_shape((*self.config.input_size, 3))
            out_lbl.set_shape(())
            return out_img, out_lbl

        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=self.config.seed)
        ds = ds.map(_tf_wrap, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(self.config.batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    # ---------------------------------------------------------------- training
    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        class_imbalance_handling: Optional[bool] = None,
    ) -> dict:
        """Train on ``train_df`` with validation on ``val_df``.

        Handles class imbalance via balanced class weights (sklearn). Saves the
        best model by val_loss via ModelCheckpoint, stops early via EarlyStopping,
        and schedules the learning rate via ReduceLROnPlateau.

        Returns the training history dictionary.
        """
        if self.model is None:
            self.build_model()

        if class_imbalance_handling is None:
            class_imbalance_handling = self.config.class_imbalance_handling

        # --- class weights for imbalance handling ---
        class_weight: Optional[dict[int, float]] = None
        if class_imbalance_handling:
            y_train = np.array([self._label_to_index(l) for l in train_df["label"].tolist()])
            classes = np.unique(y_train)
            weights = compute_class_weight("balanced", classes=classes, y=y_train)
            class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
            print(f"Class weights (imbalance handling): {class_weight}")

        # --- datasets ---
        train_ds = self._make_tf_dataset(train_df, training=True, augment_seed=self.config.seed)
        val_ds = self._make_tf_dataset(val_df, training=False)

        # --- callbacks ---
        model_dir = Path(self.config.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = model_dir / self.config.model_name

        cb_early = callbacks.EarlyStopping(
            monitor="val_loss",
            patience=self.config.patience,
            restore_best_weights=True,
            verbose=1,
        )
        cb_lr = callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=self.config.lr_factor,
            patience=self.config.lr_patience,
            min_lr=self.config.min_lr,
            verbose=1,
        )
        cb_checkpoint = callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        )

        print(f"Training for up to {self.config.epochs} epochs, batch_size={self.config.batch_size}")
        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            class_weight=class_weight,
            callbacks=[cb_early, cb_lr, cb_checkpoint],
            verbose=1,
        )

        self.history = history.history
        return self.history

    def fine_tune_fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
    ) -> dict:
        """Unfreeze top backbone layers and fine-tune at a lower learning rate."""
        if self.model is None:
            raise RuntimeError("Model not built/trained yet. Call fit() first.")
        self.fine_tune()

        train_ds = self._make_tf_dataset(train_df, training=True, augment_seed=self.config.seed)
        val_ds = self._make_tf_dataset(val_df, training=False)

        model_dir = Path(self.config.model_dir)
        checkpoint_path = model_dir / self.config.model_name

        cb_early = callbacks.EarlyStopping(
            monitor="val_loss",
            patience=max(3, self.config.patience // 2),
            restore_best_weights=True,
            verbose=1,
        )
        cb_lr = callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=self.config.lr_factor,
            patience=max(2, self.config.lr_patience // 2),
            min_lr=self.config.min_lr,
            verbose=1,
        )
        cb_checkpoint = callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        )

        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.fine_tune_epochs,
            callbacks=[cb_early, cb_lr, cb_checkpoint],
            verbose=1,
        )

        # Merge fine-tune history into stored history.
        if self.history is None:
            self.history = {}
        for key, values in history.history.items():
            self.history.setdefault(key, []).extend(values)
        return self.history

    # -------------------------------------------------------------- evaluate
    def evaluate(self, test_df: pd.DataFrame) -> dict:
        """Evaluate on ``test_df`` and return a metrics dictionary."""
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build_model() / fit() first.")

        test_ds = self._make_tf_dataset(test_df, training=False)
        results = self.model.evaluate(test_ds, verbose=1)
        metric_names = [m.name if hasattr(m, "name") else str(m) for m in self.model.metrics]
        metrics = dict(zip(metric_names, [float(r) for r in results]))
        print("Test metrics:", metrics)
        return metrics

    # --------------------------------------------------------------- predict
    def predict_path(self, image_path: str | Path) -> dict:
        """Predict the class of a single image file using the inference transform."""
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build_model() first.")
        transform = InferenceTransform(size=self.config.input_size)
        image = load_rgb(image_path)
        arr = transform(image)  # normalized (224,224,3)
        arr = np.expand_dims(arr, axis=0).astype(np.float32)
        prob = float(self.model.predict(arr, verbose=0)[0][0])
        label = INDEX_TO_LABEL[int(prob >= 0.5)]
        result = {
            "label": label,
            "probability_all": prob,
            "probability_normal": 1.0 - prob,
        }
        version = getattr(self, "model_version", None)
        if version is not None:
            result["model_version"] = version.version_id
        return result

    # --------------------------------------------------------------- predict
    def predict_image_batch(
        self,
        image_paths: list[str | Path],
    ) -> list[dict]:
        """Predict on a list of image paths (batch prediction for UI / CLI).

        Returns a list of dicts with keys:
          ``image_path``, ``label``, ``probability_all``, ``probability_normal``, ``error`` (optional).
        """
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build_model() first.")
        transform = InferenceTransform(size=self.config.input_size)
        results = []
        for path in image_paths:
            path_str = str(path)
            try:
                image = load_rgb(path)
                arr = transform(image)
                input_arr = np.expand_dims(arr, axis=0).astype(np.float32)
                prob = float(self.model.predict(input_arr, verbose=0)[0][0])
                label = INDEX_TO_LABEL[int(prob >= 0.5)]
                result = {
                    "image_path": path_str,
                    "label": label,
                    "probability_all": prob,
                    "probability_normal": 1.0 - prob,
                }
                version = getattr(self, "model_version", None)
                if version is not None:
                    result["model_version"] = version.version_id
                results.append(result)
            except Exception as exc:
                results.append(
                    {
                        "image_path": path_str,
                        "label": "error",
                        "probability_all": float("nan"),
                        "probability_normal": float("nan"),
                        "error": str(exc),
                    }
                )
        return results

    def predict_batch(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Predict on every row of a labelled DataFrame.

        Returns a DataFrame with columns:
          ``image_path``, ``image_id``, ``true_label``, ``predicted_label``,
          ``probability_all``, ``probability_normal``, ``correct``.
        Uses the inference transform (no augmentation) so results are deterministic.
        """
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build_model() first.")
        transform = InferenceTransform(size=self.config.input_size)
        rows = []
        for _, row in df.iterrows():
            try:
                image = load_rgb(row["image_path"])
                arr = transform(image)
                arr = np.expand_dims(arr, axis=0).astype(np.float32)
                prob = float(self.model.predict(arr, verbose=0)[0][0])
                pred_label = INDEX_TO_LABEL[int(prob >= 0.5)]
                true_label = row["label"]
                rows.append(
                    {
                        "image_path": str(row["image_path"]),
                        "image_id": row["image_id"],
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "probability_all": prob,
                        "probability_normal": 1.0 - prob,
                        "correct": pred_label == true_label,
                    }
                )
            except Exception as exc:  # pragma: no cover - report, don't crash
                rows.append(
                    {
                        "image_path": str(row.get("image_path", "")),
                        "image_id": row.get("image_id", ""),
                        "true_label": row.get("label", ""),
                        "predicted_label": "error",
                        "probability_all": float("nan"),
                        "probability_normal": float("nan"),
                        "correct": False,
                        "error": str(exc),
                    }
                )
        return pd.DataFrame(rows)

    # ----------------------------------------------------------- grad-cam
    def grad_cam(self, image_path: str | Path, layer_name: Optional[str] = None) -> dict:
        """Produce a Grad-CAM heatmap for an image using the actual trained model.

        Grad-CAM computes gradients of the predicted class score with respect to
        the last convolutional layer's feature maps, then weights each map by its
        pooled gradient to localize the regions most responsible for the prediction.

        Parameters
        ----------
        image_path:
            Path to the input image.
        layer_name:
            Name of the target convolutional layer. If None, automatically
            selects the last Conv2D layer of the MobileNetV2 backbone.

        Returns
        -------
        dict with keys:
          ``heatmap`` : np.ndarray (H, W) float32 in [0, 1] — Grad-CAM heatmap
          ``label`` : str — predicted class label
          ``probability_all`` : float — probability of ALL
          ``probability_normal`` : float — probability of Normal
          ``cam_image_path`` : str — path to saved overlay PNG
        """
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build_model() first.")

        transform = InferenceTransform(size=self.config.input_size)
        image = load_rgb(image_path)  # PIL RGB image (original size)
        arr = transform(image)  # normalized (224, 224, 3)
        input_arr = np.expand_dims(arr, axis=0).astype(np.float32)

        # Forward pass to get the prediction.
        prob = float(self.model.predict(input_arr, verbose=0)[0][0])
        label = INDEX_TO_LABEL[int(prob >= 0.5)]
        prob_all = prob
        prob_normal = 1.0 - prob

        # Select the target conv layer: last Conv2D of the MobileNetV2 backbone.
        # Conv2D layers may be nested inside a sub-Functional model (e.g. the
        # MobileNetV2 backbone), so search recursively.
        target_layer = None
        if layer_name is not None:
            try:
                target_layer = self.model.get_layer(layer_name)
            except Exception:
                target_layer = None

        def _find_last_conv2d(model) -> Optional[keras.layers.Layer]:
            found = None
            for layer in model.layers:
                if isinstance(layer, keras.layers.Conv2D):
                    found = layer
                # Recurse into nested Functional/Model layers.
                elif hasattr(layer, "layers") and len(layer.layers) > 0:
                    deeper = _find_last_conv2d(layer)
                    if deeper is not None:
                        found = deeper
            return found

        if target_layer is None:
            target_layer = _find_last_conv2d(self.model)
        if target_layer is None:
            raise RuntimeError("No Conv2D layer found in model; cannot compute Grad-CAM.")

        # Build an extractor from the model input to the target conv layer's
        # output. The backbone is a nested Functional model whose input is
        # connected to the main model input, so we extract via the backbone.
        backbone = None
        for layer in self.model.layers:
            if isinstance(layer, keras.Model) and "mobilenetv2" in layer.name.lower():
                backbone = layer
                break
        if backbone is None:
            raise RuntimeError("MobileNetV2 backbone not found; cannot compute Grad-CAM.")

        conv_extractor = models.Model(inputs=backbone.input, outputs=target_layer.output)

        # Identify the layers between the target conv layer and the final
        # prediction so we can manually chain them under the GradientTape.
        bn_layer = backbone.get_layer(target_layer.name + "_bn") if (target_layer.name + "_bn") in [l.name for l in backbone.layers] else None
        relu_layer = backbone.get_layer("out_relu") if "out_relu" in [l.name for l in backbone.layers] else None
        gap_layer = backbone.get_layer("global_average_pooling2d") if "global_average_pooling2d" in [l.name for l in backbone.layers] else None
        dropout_layer = self.model.get_layer("head_dropout") if "head_dropout" in [l.name for l in self.model.layers] else None
        dense_layer = self.model.get_layer("classification") if "classification" in [l.name for l in self.model.layers] else None

        if bn_layer is None or relu_layer is None or gap_layer is None:
            raise RuntimeError("Could not locate post-conv backbone layers; cannot compute Grad-CAM.")

        # Forward pass for the prediction (used for the reported label/prob).
        prob = float(self.model.predict(input_arr, verbose=0)[0][0])
        label = INDEX_TO_LABEL[int(prob >= 0.5)]
        prob_all = prob
        prob_normal = 1.0 - prob

        # Compute gradients of the class score w.r.t. the conv feature maps.
        with tf.GradientTape() as tape:
            conv_output = conv_extractor(input_arr)
            tape.watch(conv_output)

            # Chain the remaining layers: BN -> ReLU -> GAP -> Dropout -> Dense.
            x = bn_layer(conv_output, training=False)
            x = relu_layer(x, training=False)
            x = gap_layer(x, training=False)
            if dropout_layer is not None:
                x = dropout_layer(x, training=False)
            predictions = dense_layer(x, training=False)

            # Score for the *predicted* class. With a sigmoid output we model
            # P(ALL); P(Normal) = 1 - P(ALL), so for a Normal prediction we use
            # the complementary score so that gradients point at regions that
            # support the predicted class (otherwise ReLU zeroes everything).
            if label == LABEL_ALL:
                class_channel = predictions[:, 0]
            else:
                class_channel = 1.0 - predictions[:, 0]

        # Gradients of the class score w.r.t. conv feature maps.
        grads = tape.gradient(class_channel, conv_output)
        if grads is None:
            raise RuntimeError("Could not compute gradients for Grad-CAM.")

        # Pool gradients over spatial dimensions to get per-channel weights.
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight each feature map by its pooled gradient and sum.
        conv_output = conv_output[0]  # (H, W, C)
        heatmap = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # ReLU + normalize to [0, 1].
        heatmap = tf.maximum(heatmap, 0)
        heatmap_max = tf.reduce_max(heatmap)
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max
        heatmap = heatmap.numpy().astype(np.float32)

        # Resize heatmap to original image dimensions.
        heatmap_img = PILImage.fromarray((heatmap * 255).astype(np.uint8))
        heatmap_img = heatmap_img.resize(image.size, resample=PILImage.BILINEAR)
        heatmap_resized = np.asarray(heatmap_img, dtype=np.float32) / 255.0

        # Build overlay: color-map the heatmap and blend with original.
        overlay_path = self._save_gradcam_overlay(image, heatmap_resized, label, prob_all)

        return {
            "heatmap": heatmap_resized,
            "label": label,
            "probability_all": prob_all,
            "probability_normal": prob_normal,
            "cam_image_path": str(overlay_path),
        }

    def _save_gradcam_overlay(
        self,
        original_image: PILImage.Image,
        heatmap: np.ndarray,
        label: str,
        prob_all: float,
        output_dir: str | Path = "evaluation",
    ) -> Path:
        """Save a Grad-CAM overlay image (heatmap blended over original)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Jet colormap on the heatmap.
        try:
            jet = matplotlib.colormaps["jet"]
        except Exception:
            jet = plt.get_cmap("jet")
        heatmap_colored = jet(heatmap)[:, :, :3]  # (H, W, 3) in [0, 1]
        heatmap_uint8 = (heatmap_colored * 255).astype(np.uint8)
        heatmap_pil = PILImage.fromarray(heatmap_uint8, mode="RGB").resize(
            original_image.size, resample=PILImage.BILINEAR
        )

        # Blend: 60% original + 40% heatmap.
        original_arr = np.asarray(original_image.convert("RGB"), dtype=np.float32)
        heatmap_arr = np.asarray(heatmap_pil, dtype=np.float32)
        blended = 0.6 * original_arr + 0.4 * heatmap_arr
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(original_image.convert("RGB"))
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(blended)
        axes[1].set_title(f"Grad-CAM — {label} (p_ALL={prob_all:.2f})")
        axes[1].axis("off")
        plt.tight_layout()

        out_path = output_dir / f"gradcam_{label}_{os.getpid()}.png"
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return out_path

    # --------------------------------------------------------------- save/load
    def save(self, model_dir: str | Path) -> dict[str, Path]:
        """Save the model and training history under ``model_dir``."""
        if self.model is None:
            raise RuntimeError("No model to save.")
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / self.config.model_name
        self.model.save(str(model_path))

        written: dict[str, Path] = {"model": model_path}
        if self.history is not None:
            history_path = model_dir / self.config.history_name
            serializable = {}
            for key, values in self.history.items():
                serializable[key] = [float(v) for v in values]
            history_path.write_text(json.dumps(serializable, indent=2))
            written["history"] = history_path
        return written

    @classmethod
    def load(cls, model_path: str | Path, config: Optional[TrainingConfig] = None) -> "HemoScanClassifier":
        """Load a saved Keras model into a classifier instance.

        Registers (or reuses) a model-version record for the loaded file and
        stores it on ``instance.model_version`` so predictions can be
        attributed to a specific model version.
        """
        instance = cls(config=config or TrainingConfig())
        instance.model = models.load_model(str(model_path))
        instance.model_version = ensure_version_for_path(model_path, source="load", set_active=True)
        return instance

    @property
    def active_version(self) -> Optional[dict]:
        """The model version this classifier is using, as a dict (or None)."""
        version = getattr(self, "model_version", None)
        return version.to_dict() if version is not None else None


def train_from_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Optional[TrainingConfig] = None,
    fine_tune: bool = False,
) -> tuple[HemoScanClassifier, dict, dict]:
    """Convenience: build, train, optionally fine-tune, evaluate, and save.

    Returns ``(classifier, history, test_metrics)``. The best model and history
    are saved under ``config.model_dir`` (default ``models/``).
    """
    config = config or TrainingConfig()
    classifier = HemoScanClassifier(config=config)
    classifier.build_model()
    history = classifier.fit(train_df, val_df)

    if fine_tune:
        classifier.fine_tune_fit(train_df, val_df)

    test_metrics = classifier.evaluate(test_df)

    written = classifier.save(config.model_dir)
    print(f"Saved model to {written['model']}")
    if "history" in written:
        print(f"Saved training history to {written['history']}")

    return classifier, history, test_metrics


def generate_pdf_report(
    image_path: str | Path,
    prediction: dict,
    gradcam_result: Optional[dict] = None,
    output_path: Optional[str | Path] = None,
) -> Path:
    """Generate a downloadable PDF report for a single prediction.

    The report includes the HemoScan header, image metadata, the prediction
    badge with class probabilities, an optional Grad-CAM overlay image, and a
    research-prototype disclaimer. No patient-identifying information is
    embedded — only the image filename and model outputs.

    Parameters
    ----------
    image_path:
        Path to the original input image.
    prediction:
        Dict from :meth:`HemoScanClassifier.predict_path` with keys
        ``label``, ``probability_all``, ``probability_normal``.
    gradcam_result:
        Optional dict from :meth:`HemoScanClassifier.grad_cam` providing
        ``cam_image_path`` to embed the Grad-CAM overlay.
    output_path:
        Where to write the PDF. Defaults to ``evaluation/report_<stem>_<pid>.pdf``.

    Returns
    -------
    Path to the generated PDF file.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Image as RLImage,
        Table,
        TableStyle,
        HRFlowable,
    )

    image_path = Path(image_path)
    if output_path is None:
        output_path = Path("evaluation") / f"report_{image_path.stem}_{os.getpid()}.pdf"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    label = str(prediction.get("label", "Unknown"))
    prob_all = float(prediction.get("probability_all", 0.0) or 0.0)
    prob_normal = float(prediction.get("probability_normal", 0.0) or 0.0)
    conf = max(prob_all, prob_normal)

    # ------------------------------------------------------------------ styles
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "HemoScanTitle", parent=styles["Title"],
        fontSize=20, leading=24, textColor=colors.HexColor("#0A192F"),
        alignment=TA_CENTER, spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "HemoScanSubtitle", parent=styles["Normal"],
        fontSize=11, leading=14, textColor=colors.HexColor("#64748B"),
        alignment=TA_CENTER, spaceAfter=2,
    )
    h2_style = ParagraphStyle(
        "HemoScanH2", parent=styles["Heading2"],
        fontSize=12, leading=15, textColor=colors.HexColor("#0A192F"),
        spaceBefore=12, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "HemoScanBody", parent=styles["Normal"],
        fontSize=9, leading=12, textColor=colors.HexColor("#1E293B"),
    )
    small_style = ParagraphStyle(
        "HemoScanSmall", parent=styles["Normal"],
        fontSize=7.5, leading=10, textColor=colors.HexColor("#64748B"),
    )
    badge_all_style = ParagraphStyle(
        "BadgeALL", parent=body_style,
        fontSize=13, leading=16, textColor=colors.HexColor("#C0392B"),
        alignment=TA_CENTER,
    )
    badge_normal_style = ParagraphStyle(
        "BadgeNormal", parent=body_style,
        fontSize=13, leading=16, textColor=colors.HexColor("#1E8449"),
        alignment=TA_CENTER,
    )

    # ---------------------------------------------------------------- story
    story = []

    story.append(Paragraph("HemoScan", title_style))
    story.append(Paragraph("Blood-Smear Cell Classification Report", subtitle_style))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#D8DEE7")))
    story.append(Spacer(1, 8))

    # ---- Image / metadata block
    meta_rows = [
        [Paragraph("<b>Image file</b>", body_style), Paragraph(image_path.name, body_style)],
        [Paragraph("<b>Prediction</b>", body_style),
         Paragraph(f"<b>{label}</b>", badge_all_style if label == LABEL_ALL else badge_normal_style)],
        [Paragraph("<b>Confidence</b>", body_style), Paragraph(f"{conf * 100:.1f}%", body_style)],
        [Paragraph("<b>P(ALL)</b>", body_style), Paragraph(f"{prob_all * 100:.1f}%", body_style)],
        [Paragraph("<b>P(Normal)</b>", body_style), Paragraph(f"{prob_normal * 100:.1f}%", body_style)],
    ]
    meta_table = Table(meta_rows, colWidths=[1.35 * inch, 4.65 * inch])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F7FAFC")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8DEE7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # ---- Probability bar block
    story.append(Paragraph("Class Probabilities", h2_style))
    bar_all = Table(
        [[("", "")]], colWidths=[4.0 * inch], rowHeights=[0.14 * inch]
    )
    prob_table = Table(
        [
            [Paragraph("Normal", body_style), Paragraph("ALL", body_style)],
            [
                Paragraph(f"{prob_normal * 100:.1f}%", ParagraphStyle(
                    "pv", parent=body_style, alignment=TA_CENTER, fontSize=10)),
                Paragraph(f"{prob_all * 100:.1f}%", ParagraphStyle(
                    "pv2", parent=body_style, alignment=TA_CENTER, fontSize=10)),
            ],
        ],
        colWidths=[2.0 * inch, 2.0 * inch],
    )
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 1), (0, 1), colors.HexColor("#E8F8F5")),
        ("BACKGROUND", (1, 1), (1, 1), colors.HexColor("#FDECEC")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8DEE7")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 10))

    # ---- Grad-CAM overlay (optional)
    if gradcam_result and gradcam_result.get("cam_image_path"):
        cam_path = Path(gradcam_result["cam_image_path"])
        if cam_path.exists():
            story.append(Paragraph("Grad-CAM Explainability Overlay", h2_style))
            rl_img = RLImage(str(cam_path), width=5.5 * inch, height=2.75 * inch)
            story.append(rl_img)
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                "Grad-CAM highlights the image regions most influential to the "
                "model's prediction (computed from the actual trained MobileNetV2 model).",
                small_style,
            ))
            story.append(Spacer(1, 10))

    # ---- Disclaimer
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#D8DEE7")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Research prototype — not for clinical use.</b> HemoScan is an "
        "educational/research machine-learning prototype. Its predictions are "
        "not a substitute for professional medical diagnosis, advice, or "
        "treatment. Always consult a qualified pathologist or clinician before "
        "making any medical decision.",
        small_style,
    ))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"Generated by HemoScan (MobileNetV2 transfer-learning model) on "
        f"{image_path.name}. No patient-identifying information is stored in "
        "this report.",
        small_style,
    ))

    doc = SimpleDocTemplate(
        str(output_path), pagesize=letter,
        rightMargin=0.75 * inch, leftMargin=0.75 * inch,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
        title="HemoScan Prediction Report",
        author="HemoScan",
    )
    doc.build(story)
    return output_path


def predict_directory(
    model_path: str | Path,
    image_dir: str | Path,
    config: Optional[TrainingConfig] = None,
) -> pd.DataFrame:
    """Predict ALL vs Normal for every image in ``image_dir`` using a saved model."""
    classifier = HemoScanClassifier.load(model_path, config=config)
    image_dir = Path(image_dir)
    rows = []
    for img_path in sorted(image_dir.rglob("*")):
        if img_path.is_file() and img_path.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            try:
                pred = classifier.predict_path(img_path)
                rows.append(
                    {
                        "image_path": str(img_path),
                        "image_id": img_path.name,
                        "predicted_label": pred["label"],
                        "probability_all": pred["probability_all"],
                        "probability_normal": pred["probability_normal"],
                    }
                )
            except Exception as exc:  # pragma: no cover - report, don't crash
                rows.append(
                    {
                        "image_path": str(img_path),
                        "image_id": img_path.name,
                        "predicted_label": "error",
                        "probability_all": float("nan"),
                        "probability_normal": float("nan"),
                        "error": str(exc),
                    }
                )
    return pd.DataFrame(rows)
