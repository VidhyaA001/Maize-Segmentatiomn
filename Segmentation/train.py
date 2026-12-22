import yaml
import tensorflow as tf
from utils.seed import set_seed
from utils.losses import combined_loss
from models.deeplabv3plus import DeeplabV3Plus

with open("config.yaml") as f:
    config = yaml.safe_load(f)

set_seed(config["training"]["seed"])

model = DeeplabV3Plus(
    config["dataset"]["image_size"],
    config["dataset"]["num_classes"]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=config["training"]["learning_rate"]
    ),
    loss=combined_loss(),
    metrics=["accuracy"]
)

print("Model compiled successfully.")
