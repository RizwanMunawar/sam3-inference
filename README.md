# SAM 3: Segment Anything 3

![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4B2B?logo=PyTorch&logoColor=white) ![CUDA 12.2+](https://img.shields.io/badge/CUDA-12.2%2B-green?style=plastic&logo=nvidia&logoColor=white) ![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue?logo=python&logoColor=white) [![Explore sam3-inference via DeepWiki](https://img.shields.io/badge/DeepWiki-sam3--inference-blue.svg?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==)](https://deepwiki.com/RizwanMunawar/sam3-inference) ![Visitors](https://visitor-badge.laobi.icu/badge?page_id=RizwanMunawar.sam3-inference) [![Download SAM3 Weights](https://img.shields.io/badge/🤗-Download%20SAM3%20Weights-yellow)](https://huggingface.co/facebook/sam3)

![SAM 3.1 new](https://capsule-render.vercel.app/api?type=soft&color=gradient&text=SAM3.1%20support%20added&fontSize=35&animation=scaleIn)

![sam3-architecture](assets/sam3-architecture.png)

SAM 3 is a unified foundation model for promptable segmentation in images and videos. It can detect, 
segment, and track objects using text or visual prompts such as points, boxes, and masks. Compared to its predecessor 
[SAM 2](https://github.com/facebookresearch/sam2), SAM 3 introduces the ability to exhaustively segment all instances of an open-vocabulary concept specified 
by a short text phrase or exemplars. Unlike prior work, SAM 3 can handle a vastly larger set of open-vocabulary prompts. 

https://github.com/user-attachments/assets/47fa9fa6-487e-4965-b628-ba9168c7bbdd

## Features supported (in this repo):

- [Inference on image](#inference-on-image-) 🚀
- [Auto annotation in YOLO format](#auto-annotation-) 🥳
- [Inference on video](#inference-on-video-) 😍

## Prerequisites

- ✅ Python 3.12 or higher
- ✅ PyTorch 2.7 or higher
- ✅ CUDA 12.2 or greater (not necessarily required, you can also use CPU)

## Model Weights

| Model          | Download                                                   |
|----------------|------------------------------------------------------------|
| SAM3 Weights   | [Download from 🤗](https://huggingface.co/facebook/sam3)   |
| SAM3.1 Weights | [Download from 🤗](https://huggingface.co/facebook/sam3.1) |

## Installation 👨‍💻

1. **Create a new virtual environment:**

    ```bash
    python3 -m venv "sam3test"
    source sam3test/bin/activate
    ```

2. **Install PyTorch with CUDA support (CUDA>=12.2):**

    ```bash
    pip install torch==2.7.0 torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu126
    ```

3. **Clone the repository and install the package:**

    ```bash
    git clone https://github.com/RizwanMunawar/sam3-inference
    cd sam3-inference
    pip install -e .
    ```

⚠️ **Note:** Access to the `sam3.pt` checkpoint must be requested via the SAM 3 Hugging Face [repository](https://huggingface.co/facebook/sam3).
Once your request is approved, you’ll be able to download and use the `sam3.pt` model for inference with the example shown below.

## Quick Start: SAM 3 Python API

After installation and checkpoint access, run image inference with a single text prompt or multiple prompts:

```python
from sam3 import SAM3

model = SAM3("sam3.pt")  # or SAM3() to download the default gated checkpoint
results = model.predict("assets/images/dogs.jpg", prompts=["white dog", "black dog"], conf=0.5)
results.save("output.jpg")
```

The new API accepts image paths, PIL images, and uint8 RGB NumPy arrays (HWC).
It automatically selects CUDA when available, otherwise CPU, or accepts an explicit
`device="cpu"`. CPU compatibility depends on the underlying model operations.

Results expose `boxes` (pixel XYXY), `masks` (N, H, W), `scores`, `class_ids`
(CPU tensors), `names`, and `labels`. Use `results.plot()` for a PIL image,
`results.show()` for a local viewer, or `results.save("output.png")`.
The image embedding is computed once per image, and each prompt is evaluated separately.
Overlapping predictions from different prompts are retained.

This high-level API currently supports SAM 3 image inference; the original low-level
interfaces remain available for advanced workflows.

## Real image inference CI

The checkpoint integration job uses official SAM3 weights and the repository's
raw dog, apple and car images. Each image must produce at least one prediction
above the configured confidence threshold, with valid boxes, nonempty masks,
finite scores and an annotated image. The job also checks repeated dog inference.

Download the `sam3-real-image-predictions` artifact from the GitHub Actions run
to inspect input images, annotated predictions and JSON detection summaries.
These are smoke/regression checks, not an annotated accuracy benchmark.

Run the same test locally with an approved checkpoint:

```bash
SAM3_TEST_CHECKPOINT=/path/to/sam3.pt SAM3_TEST_OUTPUT_DIR=inference-results python -m pytest -v -ra -s integration/test_checkpoint.py
```

## Inference on Image 🎉

![image-inference-readme-demo.jpg](/assets/image-inference-demo.jpg)

```python
import cv2
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualize.utils import draw_box_and_masks

label_to_predict = "white dog"  # this will be used as prompt for inference.

url = "assets/images/dogs.jpg"
image = Image.open(url)  # Image load

# SAM3 model load
processor = Sam3Processor(build_sam3_image_model(checkpoint_path="sam3.pt"))

# Run inference with text prompt
results = processor.set_text_prompt(state=processor.set_image(image), 
                                    prompt=label_to_predict)

# Visualization
result_image = draw_box_and_masks(cv2.imread(url, cv2.COLOR_RGB2BGR),  # PIL -> OpenCV
                                  results=results,
                                  show_boxes=True,
                                  show_masks=True,
                                  line_width=4,
                                  label=label_to_predict)

cv2.imwrite("sam3_results.png", result_image)  # Save (optional)
```

## Auto annotation 🔥

![sam3 auto annotation workflow](assets/sam3-autoannotate.png)

```python
import os
import cv2
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualize.utils import draw_box_and_masks

# SAM3 model load (cpu inference also supported)
processor = Sam3Processor(build_sam3_image_model(checkpoint_path="sam3.pt"))

images_dir = "assets/images"
yolo_ann_dir = "assets/images/yolo_labels"
if not os.path.exists(yolo_ann_dir):
    os.mkdir(yolo_ann_dir)

# Auto annotation
label_to_predict = "bird"
for i, img in enumerate(os.listdir(images_dir)):
    url = os.path.join(images_dir, img)
    image = Image.open(url)  # Image load

    # Run inference with text prompt
    results = processor.set_text_prompt(state=processor.set_image(image),
                                        prompt=label_to_predict)

    # Visualization and auto annotation in YOLO format.
    result_image = draw_box_and_masks(
        cv2.imread(url, cv2.COLOR_RGB2BGR), # PIL -> OpenCV
        results=results,                    # SAM3 predictions
        show_boxes=True,                    # Display bounding boxes on output image
        show_masks=True,                    # Display masks on output image
        mask_alpha=0.4,                     # Adjust mask overlay value, range [0.0 - 1.0]
        show_conf=True,                     # Bool: display object confidence score.
        show_label=True,                    # Bool: display class label. 
        line_width=4,                       # Int: Adjust label, box, and mask fontsize.
        label=label_to_predict,             # Str: Bounding box/mask label
        save_yolo=True,                     # Bool: Write annotations in YOLO format.
        filename=os.path.join(yolo_ann_dir, img[:-4]+".txt"),  # Str: Annotation file name.
        class_id=0                          # only useful for bbox and mask color selection.
    )
    print(f"{i+1} Images processed, annotations saved in {yolo_ann_dir}")
```

## Inference on video 😍

⚠️  Currently, video processing runs frame-by-frame. This means the model does not retain object information from previous frames yet. 

```python
import cv2
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualize.utils import draw_box_and_masks

# === Settings ===
label_to_predict = "dog"
input_video = "path/to/video.mp4"
output_video = "output_sam3.avi"
model_path = "sam3.pt"

# === LOAD MODEL ===
print("[INFO] Loading SAM3 model...")
processor = Sam3Processor(build_sam3_image_model(checkpoint_path=model_path))

# === VIDEO CAPTURE ===
cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    print("Error opening video file")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"XVID")
writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

frame_count = 0

# === PROCESS VIDEO ===
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    print(f"[INFO] Processing frame {frame_count}")

    # OpenCV (BGR) -> PIL (RGB)
    image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Run inference
    state = processor.set_image(image_pil)
    results = processor.set_text_prompt(state=state, prompt=label_to_predict)

    # Draw bbox + mask
    output_frame = draw_box_and_masks(frame, results=results, show_boxes=True,
                                      show_masks=True, line_width=3, label=label_to_predict)

    writer.write(output_frame)  # Write processed frame
  
# === CLEANUP ===
cap.release()
writer.release()
cv2.destroyAllWindows()
```

## License

This project is licensed under the SAM License - see the [LICENSE](LICENSE) file for details.

## References

- [SAM3 offical implementation](https://github.com/facebookresearch/sam3)
- [OpenCV repository](https://github.com/opencv/opencv)
