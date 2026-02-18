import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import requests
from PIL import Image
from io import BytesIO
import warnings
warnings.filterwarnings("ignore")


IMG_SIZE = 224
TOP_K    = 5


def load_model():
    print("Loading MobileNetV2 pretrained on ImageNet...")
    model = MobileNetV2(weights="imagenet", include_top=True, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    print("Model loaded. 1,000 ImageNet classes ready.")
    return model


def load_image_from_path(path):
    img = image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    return img, image.img_to_array(img)


def load_image_from_url(url):
    response = requests.get(url, timeout=10)
    img = Image.open(BytesIO(response.content)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    return img, np.array(img, dtype=np.float32)


def preprocess(img_array):
    img_batch = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_batch)


def predict(model, img_array):
    processed = preprocess(img_array)
    preds     = model.predict(processed, verbose=0)
    decoded   = decode_predictions(preds, top=TOP_K)[0]
    return preds, decoded


def print_results(decoded):
    print(f"\n{'='*45}")
    print(f"  TOP {TOP_K} PREDICTIONS")
    print(f"{'='*45}")
    for rank, (uid, label, prob) in enumerate(decoded, 1):
        bar = "#" * int(prob * 40)
        print(f"  {rank}. {label:<25} {prob*100:5.1f}%  {bar}")
    print(f"{'='*45}\n")


def plot_results(img, decoded, save_path="prediction.png"):
    labels = [d[1].replace("_", " ").title() for d in decoded]
    probs  = [d[2] * 100 for d in decoded]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("ImageNet Classification — MobileNetV2", fontsize=13, fontweight="bold")

    ax1.imshow(img)
    ax1.axis("off")
    ax1.set_title(f"Predicted: {labels[0]}\n{probs[0]:.1f}% confidence", fontsize=11)

    colors = ["#2ca02c" if i == 0 else "#1f77b4" for i in range(TOP_K)]
    bars   = ax2.barh(labels[::-1], probs[::-1], color=colors[::-1])
    ax2.set_xlabel("Confidence (%)")
    ax2.set_title(f"Top {TOP_K} Class Probabilities")
    ax2.set_xlim(0, 100)

    for bar, prob in zip(bars, probs[::-1]):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{prob:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Chart saved as {save_path}")


def classify_image(model, source, source_type="path"):
    if source_type == "path":
        img, img_array = load_image_from_path(source)
    elif source_type == "url":
        img, img_array = load_image_from_url(source)
    else:
        raise ValueError("source_type must be 'path' or 'url'")

    preds, decoded = predict(model, img_array)
    print_results(decoded)
    plot_results(img, decoded)
    return decoded


def batch_classify(model, sources, source_type="path"):
    results = {}
    n    = len(sources)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    fig.suptitle("Batch Classification Results", fontsize=14, fontweight="bold")

    if n == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]

    for i, source in enumerate(sources):
        row, col = divmod(i, cols)
        ax = axes[row][col]

        try:
            if source_type == "path":
                img, img_array = load_image_from_path(source)
            else:
                img, img_array = load_image_from_url(source)

            _, decoded = predict(model, img_array)
            top_label  = decoded[0][1].replace("_", " ").title()
            top_prob   = decoded[0][2] * 100

            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"{top_label}\n{top_prob:.1f}%", fontsize=9)
            results[source] = decoded

        except Exception as e:
            ax.axis("off")
            ax.set_title(f"Error: {str(e)[:30]}", fontsize=8, color="red")

    for i in range(n, rows * cols):
        row, col = divmod(i, cols)
        axes[row][col].axis("off")

    plt.tight_layout()
    plt.savefig("batch_predictions.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Batch chart saved as batch_predictions.png")
    return results


model = load_model()

print("\n--- Single image from URL ---")
sample_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Cute_dog.jpg/1200px-Cute_dog.jpg"
classify_image(model, sample_url, source_type="url")

print("\n--- To classify your own image file ---")
print("  classify_image(model, 'path/to/your/image.jpg', source_type='path')\n")

print("--- To classify multiple images at once ---")
print("  batch_classify(model, ['img1.jpg', 'img2.jpg'], source_type='path')\n")

print("--- To classify images from URLs ---")
print("  batch_classify(model, ['https://...', 'https://...'], source_type='url')\n")
