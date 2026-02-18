# ImageNet Image Classifier — MobileNetV2

A Python image classification tool powered by MobileNetV2, a lightweight deep learning model pretrained by Google on the ImageNet dataset. Unlike classifiers trained on small custom datasets, this project can identify **1,000 real-world object categories** out of the box — no training required. Point it at any image, from a file path or a URL, and it returns the top predictions with confidence scores and a saved chart.

---

## What is ImageNet?

ImageNet is one of the largest and most influential image datasets in the history of machine learning. It contains over 14 million labeled images spanning 1,000 categories including:

- Animals — dogs, cats, birds, fish, insects, reptiles
- Vehicles — cars, trucks, planes, boats, bicycles
- Food — pizza, sushi, ice cream, bread, coffee
- Household objects — chairs, lamps, keyboards, phones
- Nature — mountains, volcanoes, coral reefs, glaciers
- People and clothing — suits, dresses, helmets, sunglasses
- And hundreds more

Models trained on ImageNet have learned rich, generalizable visual features that transfer well to real-world images, making them the go-to foundation for image classification tasks.

---

## What is MobileNetV2?

MobileNetV2 is a convolutional neural network architecture developed by Google and designed to be fast and memory-efficient while maintaining strong accuracy. It was built specifically for deployment on resource-constrained devices like phones and edge hardware, which also makes it ideal for running locally on a laptop without a GPU.

Key characteristics:
- 3.4 million parameters (lightweight compared to ResNet or VGG)
- Trained on 1.2 million ImageNet images
- Top-5 accuracy of ~91% on ImageNet validation set
- Runs in milliseconds per image on CPU

---

## How It Works

1. **Model Loading** — MobileNetV2 is downloaded automatically from Keras on first run and cached locally. No manual setup needed.
2. **Image Loading** — Images can be loaded from a local file path or directly from a URL. They are resized to 224x224 pixels, which is the input size MobileNetV2 was trained on.
3. **Preprocessing** — Pixel values are scaled to the range [-1, 1] using MobileNetV2's built-in preprocessing function, matching the format used during training.
4. **Inference** — The model outputs a probability distribution across all 1,000 ImageNet classes.
5. **Decoding** — The top-K predictions are decoded from class indices into human-readable labels using Keras's `decode_predictions` utility.
6. **Visualization** — Results are displayed as a side-by-side chart showing the image and a horizontal bar graph of the top 5 class probabilities, saved as a PNG file.

---

## Features

- Classify any image from a **local file path** or **URL**
- **Batch classification** — process multiple images at once in a single grid chart
- Top-5 predictions with confidence scores printed to terminal
- ASCII confidence bar display in terminal output
- Charts automatically saved as PNG files
- Clean, modular functions — easy to import into other projects

---

## Requirements

```
numpy
matplotlib
tensorflow
pillow
requests
```

Install all dependencies:

```bash
pip install numpy matplotlib tensorflow pillow requests
```

---

## Usage

### Classify a single image from a file

```python
model = load_model()
classify_image(model, "path/to/your/image.jpg", source_type="path")
```

### Classify a single image from a URL

```python
model = load_model()
classify_image(model, "https://example.com/photo.jpg", source_type="url")
```

### Classify multiple images at once

```python
model = load_model()

images = ["dog.jpg", "cat.jpg", "car.jpg", "pizza.jpg"]
batch_classify(model, images, source_type="path")
```

### Run the script directly

```bash
python image_classifier.py
```

This runs a demo classification on a sample image from Wikipedia and saves the output chart as `prediction.png`.

---

## Output

### Terminal

```
Loading MobileNetV2 pretrained on ImageNet...
Model loaded. 1,000 ImageNet classes ready.

=============================================
  TOP 5 PREDICTIONS
=============================================
  1. Labrador_retriever       87.3%  ###################################
  2. golden_retriever          6.1%  ##
  3. kuvasz                    2.4%  #
  4. Great_Pyrenees            1.8%
  5. Brittany_spaniel          0.9%
=============================================
```

### Charts saved

| File | Contents |
|---|---|
| `prediction.png` | Image + top 5 probability bar chart |
| `batch_predictions.png` | Grid of all images with top prediction label |

---

## Configuration

Two constants at the top of the script control behaviour:

```python
IMG_SIZE = 224   # Input image size (do not change for MobileNetV2)
TOP_K    = 5     # Number of top predictions to display
```

Increase `TOP_K` to see more predictions per image.

---

## Limitations

- MobileNetV2 was trained on ImageNet, so it performs best on objects and scenes that resemble its training data. Abstract images, heavily edited photos, or uncommon subjects may produce low-confidence or incorrect results.
- All images are resized to 224x224 before classification. Very small or very large images may lose detail during resizing.
- The model outputs probabilities across all 1,000 classes regardless of what is in the image — it does not have an "I don't know" option. Low confidence scores across all classes are a signal the image may not match any known category well.

---

## Extending the Project

A few directions to take this further:

- **Fine-tuning** — Freeze MobileNetV2's base layers and add a custom classification head to train on your own dataset of custom categories
- **Swap the backbone** — Replace MobileNetV2 with EfficientNetB0, ResNet50, or InceptionV3 for different accuracy/speed tradeoffs
- **Build a web app** — Wrap `classify_image` in a Flask or FastAPI endpoint and build a simple frontend for drag-and-drop classification
- **Real-time webcam classification** — Use OpenCV to feed live webcam frames through the model

---

## Disclaimer

This project is built for educational and experimental purposes. Classification results should not be used in production systems without proper validation and testing.
