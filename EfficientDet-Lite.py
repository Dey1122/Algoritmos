import os
import random
import xml.etree.ElementTree as ET
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import numpy as np

# (Opcional) Evita XLA si te dio problemas antes
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import tensorflow as tf
import keras_cv

tf.config.optimizer.set_jit(False)

# -----------------------------
# 1) CONFIG
# -----------------------------
BATCH_SIZE = 8
IMAGE_SIZE = (224, 224)   
MAX_BOXES = 5             
EPOCHS = 20

images_dir = "data_ssd/images"
annotations_dir = "data_ssd/annotations"

# Clases desde 0
clases_dict = {
    "Potato___healthy": 0,
    "Potato___Early_blight": 1,
    "Potato___Late_blight": 2
}
NUM_CLASSES = len(clases_dict)

# -----------------------------
# 2) LECTOR XML (Pascal VOC)
# -----------------------------
def load_data():
    image_paths = []
    boxes_list = []
    classes_list = []

    for xml_file in os.listdir(annotations_dir):
        if not xml_file.endswith(".xml"):
            continue

        xml_path = os.path.join(annotations_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.find("filename").text
        img_path = os.path.join(images_dir, filename)
        if not os.path.exists(img_path):
            continue

        # Puede haber múltiples objetos por imagen
        boxes = []
        cls = []

        for obj in root.findall("object"):
            name = obj.find("name").text
            if name not in clases_dict:
                continue
            class_id = clases_dict[name]

            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)

            boxes.append([xmin, ymin, xmax, ymax])  # xyxy
            cls.append(class_id)

        if len(boxes) == 0:
            continue

        image_paths.append(img_path)
        boxes_list.append(boxes)
        classes_list.append(cls)

    return image_paths, boxes_list, classes_list

image_paths, boxes_list, classes_list = load_data()
print("Muestras encontradas:", len(image_paths))

# -----------------------------
# 3) SPLIT TRAIN/VAL
# -----------------------------
idx = list(range(len(image_paths)))
random.seed(42)
random.shuffle(idx)

split = int(0.8 * len(idx))
train_idx, val_idx = idx[:split], idx[split:]

def subset(lst, ids):
    return [lst[i] for i in ids]

train_paths = subset(image_paths, train_idx)
train_boxes = subset(boxes_list, train_idx)
train_classes = subset(classes_list, train_idx)

val_paths = subset(image_paths, val_idx)
val_boxes = subset(boxes_list, val_idx)
val_classes = subset(classes_list, val_idx)

# -----------------------------
# 4) DATASET TF
# -----------------------------
def load_image_and_boxes(image_path, boxes, classes):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)

    # KerasCV bounding boxes dict
    bounding_boxes = {
        "boxes": tf.cast(boxes, tf.float32),
        "classes": tf.cast(classes, tf.float32),
    }
    return {"images": image, "bounding_boxes": bounding_boxes}

def make_dataset(paths, boxes, classes, training=True):
    ds = tf.data.Dataset.from_tensor_slices((paths, boxes, classes))
    ds = ds.map(load_image_and_boxes, num_parallel_calls=tf.data.AUTOTUNE)

    # Resize con soporte a bbox
    resizer = keras_cv.layers.Resizing(
        IMAGE_SIZE[0], IMAGE_SIZE[1],
        bounding_box_format="xyxy",
        pad_to_aspect_ratio=True
    )
    ds = ds.map(resizer, num_parallel_calls=tf.data.AUTOTUNE)

    # Aumentación (ligera, útil para campo)
    if training:
        augmenter = keras_cv.layers.RandomFlip(
            mode="horizontal",
            bounding_box_format="xyxy"
        )
        ds = ds.map(augmenter, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.shuffle(512) if training else ds
    ds = ds.batch(BATCH_SIZE, drop_remainder=training)

    # Convertir a denso para evitar Ragged
    def format_for_model(inputs):
        dense = keras_cv.bounding_box.to_dense(
            inputs["bounding_boxes"],
            max_boxes=MAX_BOXES
        )
        x = {"images": inputs["images"]}
        y = {
            "boxes": tf.cast(dense["boxes"], tf.float32),
            "classes": tf.cast(dense["classes"], tf.float32),
        }
        return x, y

    ds = ds.map(format_for_model, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_paths, train_boxes, train_classes, training=True)
val_ds = make_dataset(val_paths, val_boxes, val_classes, training=False)

# -----------------------------
# 5) MODELO EfficientDet-Lite
# -----------------------------
print("Construyendo EfficientDet-Lite...")
# Presets comunes: "efficientdet_lite0", "efficientdet_lite1", etc.
# Lite0 suele ser el más liviano.
model = keras_cv.models.EfficientDet.from_preset(
    "efficientdet_lite0",
    num_classes=NUM_CLASSES,
    bounding_box_format="xyxy"
)

# -----------------------------
# 6) COMPILAR Y ENTRENAR
# -----------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    classification_loss="focal",
    box_loss="smoothl1",
    jit_compile=False
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "efficientdet_lite_best.keras",
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
]

print("Entrenando...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("modelo_efficientdet_lite_hojas.keras")
print("Modelo guardado: modelo_efficientdet_lite_hojas.keras")

# -----------------------------
# 7) (OPCIONAL) EXPORTAR A TFLite PARA BAJA LATENCIA
# -----------------------------
# Nota: Exportar un detector puede requerir detalles extra según versión.
# Esto te da un punto de partida para móvil:
try:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # cuantización dinámica
    tflite_model = converter.convert()
    with open("modelo_efficientdet_lite_hojas.tflite", "wb") as f:
        f.write(tflite_model)
    print("Exportado a TFLite: modelo_efficientdet_lite_hojas.tflite")
except Exception as e:
    print("No se pudo exportar a TFLite en este entorno:", e)

# ─── Obtener predicciones ───────────────────────────────────────
# ─── MÉTRICAS SOBRE val_ds ──────────────────────────────────────
y_true = []
y_pred = []

for x_batch, y_batch in val_ds:
    # Predicción del detector
    detections = model.predict(x_batch["images"], verbose=0)
    
    gt_classes = y_batch["classes"].numpy()  # (batch, MAX_BOXES)

    for i in range(len(gt_classes)):
        # Etiqueta real: primera clase válida (distinta de -1)
        real_classes = gt_classes[i]
        real_classes = real_classes[real_classes >= 0]
        if len(real_classes) == 0:
            continue
        true_label = int(real_classes[0])

        # Etiqueta predicha: clase con mayor confidence
        pred_classes  = detections["classes"][i].numpy()
        pred_scores   = detections["confidence"][i].numpy()
        valid = pred_scores > 0.3  # umbral mínimo
        if valid.sum() == 0:
            pred_label = 0
        else:
            pred_label = int(pred_classes[valid][np.argmax(pred_scores[valid])])

        y_true.append(true_label)
        y_pred.append(pred_label)

# ─── Calcular métricas ──────────────────────────────────────────
accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_true, y_pred, average='weighted', zero_division=0)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

class_names = ["Healthy", "Early_Blight", "Late_Blight"]
print("\n", classification_report(y_true, y_pred, target_names=class_names, zero_division=0))