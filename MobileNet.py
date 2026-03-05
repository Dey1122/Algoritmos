import os
import xml.etree.ElementTree as ET

# Evita que TensorFlow intente compilar con XLA operaciones ragged no soportadas.
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import tensorflow as tf
import keras_cv

# ---------------------------------------------------------
# 1. CONFIGURACIÓN Y RUTAS
# ---------------------------------------------------------
# Refuerzo en runtime para mantener XLA JIT desactivado en entrenamiento.
tf.config.optimizer.set_jit(False)

BATCH_SIZE = 8
IMAGE_SIZE = (224, 224) # Tamaño ideal para balancear velocidad y precisión
MAX_BOXES = 1
images_dir = "data_ssd/images"
annotations_dir = "data_ssd/annotations"

# KerasCV prefiere que las clases empiecen en 0
clases_dict = {"Potato___healthy": 0, "Potato___Early_blight": 1, "Potato___Late_blight": 2}

# ---------------------------------------------------------
# 2. FUNCIÓN PARA LEER XML Y CREAR EL DATASET
# ---------------------------------------------------------
def load_data():
    image_paths = []
    bounding_boxes = []
    classes = []

    for xml_file in os.listdir(annotations_dir):
        if not xml_file.endswith('.xml'): continue
        
        # Leer XML
        tree = ET.parse(os.path.join(annotations_dir, xml_file))
        root = tree.getroot()
        
        # Obtener ruta de la imagen
        filename = root.find('filename').text
        img_path = os.path.join(images_dir, filename)
        
        if not os.path.exists(img_path): continue
            
        # Obtener clase y caja
        obj = root.find('object')
        name = obj.find('name').text
        class_id = clases_dict[name]
        
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
        image_paths.append(img_path)
        # KerasCV requiere formato [xmin, ymin, xmax, ymax]
        bounding_boxes.append([[xmin, ymin, xmax, ymax]]) 
        classes.append([class_id])

    return image_paths, bounding_boxes, classes

image_paths, bbox, classes = load_data()

# Crear un tf.data.Dataset
def load_image_and_boxes(image_path, boxes, classes):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    
    # Formato de diccionario estricto que requiere KerasCV
    bounding_boxes = {
        "classes": tf.cast(classes, dtype=tf.float32),
        "boxes": tf.cast(boxes, dtype=tf.float32),
    }
    return {"images": image, "bounding_boxes": bounding_boxes}

dataset = tf.data.Dataset.from_tensor_slices((image_paths, bbox, classes))
dataset = dataset.map(load_image_and_boxes, num_parallel_calls=tf.data.AUTOTUNE)

# ---------------------------------------------------------
# 3. PREPROCESAMIENTO Y AUMENTACIÓN DE DATOS (KERASCV)
# ---------------------------------------------------------
resizer = keras_cv.layers.Resizing(
    IMAGE_SIZE[0], IMAGE_SIZE[1], 
    bounding_box_format="xyxy",
    pad_to_aspect_ratio=True
)

# 3.1 Redimensionar (acepta el diccionario)
dataset = dataset.map(resizer, num_parallel_calls=tf.data.AUTOTUNE)

# 3.2 Como cada muestra tiene una caja, usamos batch denso (evita RaggedTensor).
dataset = dataset.batch(BATCH_SIZE, drop_remainder=True)

# 3.3 Normalizar salida para model.fit: x={"images": ...}, y={"boxes", "classes"}
def format_for_model(inputs):
    dense_bboxes = keras_cv.bounding_box.to_dense(
        inputs["bounding_boxes"],
        max_boxes=MAX_BOXES,
    )
    y = {
        "boxes": tf.cast(dense_bboxes["boxes"], tf.float32),
        "classes": tf.cast(dense_bboxes["classes"], tf.float32),
    }
    x = {"images": inputs["images"]}
    return x, y

dataset = dataset.map(format_for_model, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.prefetch(tf.data.AUTOTUNE)
# ---------------------------------------------------------
# 4. CREAR EL MODELO RETINANET CON MOBILENET
# ---------------------------------------------------------
print("Descargando arquitectura MobileNet y construyendo RetinaNet...")
# Usamos MobileNetV3 como esqueleto (backbone) ligero
backbone = keras_cv.models.MobileNetV3Backbone.from_preset(
    "mobilenet_v3_large_imagenet"
)

model = keras_cv.models.RetinaNet(
    num_classes=3, 
    bounding_box_format="xyxy",
    backbone=backbone,
)

# ---------------------------------------------------------
# 5. COMPILAR Y ENTRENAR
# ---------------------------------------------------------
# Para RetinaNet, Focal Loss es el estándar para clasificación de cajas
# y SmoothL1 (Huber) para la precisión de las coordenadas.
model.compile(
    classification_loss="focal",
    box_loss="smoothl1",
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    jit_compile=False,
)

print("¡Iniciando el entrenamiento!")
# Entrenamos por 15 épocas para empezar (puedes subirlo a 30-50 luego)
model.fit(
    dataset,
    epochs=15
)

# Guardar el modelo entrenado
model.save("modelo_retinanet_mobilenet_hojas.keras")
print("¡Entrenamiento finalizado y modelo guardado!")