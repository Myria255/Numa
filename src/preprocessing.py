"""Module centralisé de prétraitement d'images pour Numa.

Garantit un prétraitement strictement identique entre l'entraînement,
l'évaluation et l'inférence :
- Correction de l'orientation EXIF (photos smartphones).
- Conversion RGB.
- Redimensionnement bilinéaire 224x224 (direct ou avec padding).
- Conservation des valeurs float32 dans [0, 255] pour la couche
  layers.Rescaling(1./127.5, offset=-1) intégrée au modèle MobileNetV2.
"""

from __future__ import annotations

from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

IMAGE_SIZE: tuple[int, int] = (224, 224)


@keras.saving.register_keras_serializable(package="numa")
class OfficialResNet50Preprocess(tf.keras.layers.Layer):
    """Prétraitement officiel ResNet50 intégré au modèle (RGB -> BGR + centrage Caffe)."""

    def call(self, inputs):
        return tf.keras.applications.resnet50.preprocess_input(inputs)


def resize_image_tensor(
    image_tensor: tf.Tensor,
    image_size: tuple[int, int] = IMAGE_SIZE,
    preserve_aspect_ratio: bool = False,
) -> tf.Tensor:
    """Redimensionne un tenseur RGB [H, W, 3] en bilinéaire vers image_size."""
    target_h, target_w = image_size
    if preserve_aspect_ratio:
        resized = tf.image.resize_with_pad(
            image_tensor,
            target_height=target_h,
            target_width=target_w,
            method="bilinear",
        )
    else:
        resized = tf.image.resize(
            image_tensor,
            size=[target_h, target_w],
            method="bilinear",
        )
    return tf.cast(resized, tf.float32)


def load_and_preprocess_image(
    image_path: str | Path,
    image_size: tuple[int, int] = IMAGE_SIZE,
    preserve_aspect_ratio: bool = False,
    add_batch_dim: bool = True,
) -> np.ndarray:
    """Charge une image, corrige l'EXIF, convertit en RGB et redimensionne."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image_array = np.asarray(image, dtype=np.float32)

    tensor = tf.convert_to_tensor(image_array, dtype=tf.float32)
    resized = resize_image_tensor(
        tensor,
        image_size=image_size,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )
    result = resized.numpy().astype(np.float32)

    if add_batch_dim:
        return np.expand_dims(result, axis=0)
    return result
