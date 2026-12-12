# Advanced-Object-Detection-Project-

# Design, Optimization, and Comparative Evaluation of Modern YOLO Models for Real-World Object Detection (VisDrone)

## 📝 How to Run & Reproduce

### Data Source
The dataset comes from the **VisDrone2019 Object Detection in Images (DET)** dataset (`VisDrone2019-DET-train.zip`, `VisDrone2019-DET-val.zip`, and `VisDrone2019-DET-test-challenge.zip`), stored in a shared Google Drive folder (`cmpe401_visdrone`) and converted to YOLO format (`/content/visdrone_yolo/visdrone.yaml`) in Colab.

### Basic Setup & Running
1. **Mount Google Drive & set paths:** Open the notebook in Google Colab (with a GPU runtime enabled), mount Drive, and point your path variables to the `cmpe401_visdrone` folder (or shortcut path).
2. **Install / import Ultralytics:** Make sure `ultralytics` is available and verify your dataset YAML path (`/content/visdrone_yolo/visdrone.yaml`).
3. **Train or evaluate:** Run `YOLO(...).train(...)` with your desired model (`yolo26n.pt`, `yolo26s.pt`, `yolo11s.pt`), `imgsz=800`, `batch=16`, and `epochs`, or run `YOLO(best_pt).predict(...)` on the unzipped `test-challenge` images to save sample prediction visuals.

### 🗜️ Project Pipeline Overview 

```mermaid
flowchart TD
    A["VisDrone2019-DET Archives<br/>train.zip · val.zip · test-challenge.zip<br/>(Google Drive: cmpe401_visdrone)"] --> B["Colab Setup & Path Resolution<br/>Mount Drive + Shortcut Mapping<br/>Convert train/val to YOLO + visdrone.yaml"]

    B --> C["Baseline (yolo26n)<br/>imgsz=640 · batch=16 · 30 epochs<br/>mAP50: 0.28867 · mAP50-95: 0.15964<br/>~72.6 min"]
    C --> D["Experiment 1 (yolo26n)<br/>imgsz=800 · batch=16 · 15 epochs<br/>mAP50: 0.32188 · mAP50-95: 0.18113<br/>~45.2 min"]
    D --> E["Part IV: Model Scaling (yolo26s)<br/>imgsz=800 · batch=16 · 12 epochs<br/>mAP50: 0.41552 · mAP50-95: 0.24602<br/>~38.8 min · Saves best.pt"]

    E --> F["Part V: Benchmark Comparison (yolo11s)<br/>imgsz=800 · batch=16 · 12 epochs<br/>mAP50: 0.40515 · mAP50-95: 0.23781<br/>~34.2 min"]
    F --> G["Comparison Chart & Metrics Table<br/>Accuracy vs. Training Time Across Runs"]

    A -->|"Extract 1,580 images locally<br/>(/content/visdrone_test_challenge)"| H["Unlabeled Test-Challenge Inference<br/>Part IV yolo26s best.pt · imgsz=800<br/>conf=0.25 · iou=0.45"]
    E -.->|"Loads best.pt"| H
    H --> I["Qualitative Visual Review<br/>5 Sample Scenes (Busy, Overhead,<br/>Low-Light, Crowd, Night Traffic)"]

    G --> J["README Documentation<br/>Parts I–V · Comparison Plot · Test-Challenge Notes<br/>Summary & How to Reproduce"]
    I --> J
```
## ▶️ Part I - Baseline Model and Observations

### Dataset & Setup
* **Dataset:** VisDrone-DET (Task 1: Object Detection in Images). Use dense aerial/drone scenes featuring small objects and crowded targets across 10 classes (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`).
* **Baseline Model:** `yolo26n.pt` trained for 30 epochs at `imgsz=640` and `batch=16` on Google Colab with GPU.

insert dataset sample image here
<img width="1600" height="1600" alt="labels" src="https://github.com/user-attachments/assets/05f03e5a-91d3-4ac5-b8b9-1f35edb31b2e" />


### Training & Validation Results
Across 30 epochs (~4,358 seconds total), the baseline model progressed steadily without diverging:
* **Final Training Losses (Epoch 30):** `box_loss = 2.03506`, `cls_loss = 1.43702`, `l1_loss = 0.00276`
* **Final Validation Losses (Epoch 30):** `box_loss = 2.06043`, `cls_loss = 1.53440`, `l1_loss = 0.00357`
* **Validation Metrics (Epoch 30):** `Precision = 0.40674`, `Recall = 0.30647` (peak `0.30772` at epoch 27), `mAP50 = 0.28867`, `mAP50-95 = 0.15964`

<img width="2400" height="1200" alt="results" src="https://github.com/user-attachments/assets/fba90435-cc42-405e-b0bd-fbfce028c186" />

### Sample Validation & Confusion Matrix Observations

<img width="1920" height="1100" alt="val_batch1_labels" src="https://github.com/user-attachments/assets/40b0248d-b6a2-4510-919c-7ae8d6ac1d28" />



<img width="3000" height="2250" alt="confusion_matrix" src="https://github.com/user-attachments/assets/05982125-59e0-41eb-8897-8caca062e896" />

<img width="3000" height="2250" alt="confusion_matrix_normalized" src="https://github.com/user-attachments/assets/b51f25d2-6fe2-47c2-a817-0c82af3c154a" />


---

## 📈 Part II - Loss Curve and Fitting Analysis

* **Convergence Behavior:** Both training and validation losses (`box_loss`, `cls_loss`, and `l1_loss`) fall sharply over roughly the first 10–15 epochs and flatten out smoothly toward epoch 30 as the learning rate decays, while `mAP50` and `mAP50-95` plateau near `0.289` and `0.160`.
* **Overfitting vs. Underfitting Diagnosis:** There is no severe overfitting—validation losses continue trending downward alongside training losses rather than rising, and validation `cls_loss` (`1.53440`) remains close to training `cls_loss` (`1.43702`). However, `val/l1_loss` (`0.00357`) sits higher than `train/l1_loss` (`0.00276`), and recall stays around `~0.31` compared to `~0.41` precision, pointing to **moderate underfitting / resolution and capacity limitations** rather than memorization.
* **Dataset Size & Model Capacity:** VisDrone contains crowded, small-scale objects where fine visual details matter heavily. A compact `n` model at `imgsz=640` has limited capacity and downsamples small targets, making it harder to recall dense/small objects even when precision on detected objects is moderate.


<img width="1344" height="756" alt="Gemini_Generated_Image_4l0tx84l0tx84l0t" src="https://github.com/user-attachments/assets/497da7d8-0eeb-4c8d-81ad-084b848ea31e" />


Having a fairly large dataset with lots of crowded objects helps keep the nano model from just memorizing the training set, so validation loss doesn't blow up even as the learning rate decays over 30 epochs. At the same time, a small model at imgsz=640 only has so much capacity and resolution to work with, which is likely why recall stays lower and the curves flatten out before catching all the tiny targets. Overall, it feels like a classic case of needing more capacity, higher resolution, or more tuning rather than fighting overfitting.



---

## 🛠️ Part III - Structured Experimental Design

### Experimental Setup & Key Changes
Since the initial 30-epoch baseline run at `imgsz=640` took over an hour (~72.6 minutes) to finish, running higher-resolution experiments across a full 30 epochs would push training time closer to two hours due to the 1.56x increase in input pixel area. To test whether higher resolution helps the model pick up tiny, dense VisDrone targets without blowing up training time, Experiment 1 increases `imgsz` to `800` while trimming the training budget down to `15` epochs so we can observe the performance trajectory efficiently:

* **Increased Input Resolution (`imgsz: 640 → 800`):** Provides ~56% more pixel area per image so small objects like distant pedestrians, bicycles, and cars retain more spatial detail before downsampling.
* **Adjusted Training Budget (`epochs: 30 → 15`):** Cuts total runtime from ~72.6 minutes down to ~45.2 minutes (~2,714.5s), keeping experimentation practical in a single Colab session while capturing rapid early-to-mid convergence.
* **Fixed Controls (`yolo26n.pt`, `batch=16`):** Keeps the model architecture and batch size identical to the baseline so we can isolate the impact of higher resolution under a shorter epoch schedule.

### Quantitative Results & Analysis
| Experiment Run | Controlled Change | Precision | Recall | mAP50 | mAP50-95 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | `yolo26n`, `imgsz=640`, `batch=16`, `epochs=30` | 0.40674 | 0.30647 | 0.28867 | 0.15964 | Initial baseline (~72.6 min) |
| **Experiment 1** | `yolo26n`, `imgsz=800`, `batch=16`, `epochs=15` | 0.43215 | 0.33795 | 0.32188 | 0.18113 | Higher resolution, halved epochs (~45.2 min) |

<img width="2400" height="1200" alt="results" src="https://github.com/user-attachments/assets/b060b671-164e-455c-b14f-d5b55a289a0b" />


Increasing input resolution to `800` noticeably improved bounding box localization (`val/box_loss` fell to `1.95324`) and boosted both recall (`0.33795`) and `mAP50-95` (`0.18113`) even with half as many epochs, thus confirming that small-object detail at `imgsz=640` was holding back the baseline. Because epochs were also reduced from `30` to `15` to save time, this run pairs a resolution change with a shorter training schedule rather than isolating `imgsz` under an identical epoch count.

---


## 🔧 Part IV - Iterative Model Improvement

### Improvement Idea & Reasoning
After seeing how long the earlier runs took and that bumping resolution to `800` helped, a simple thought was to try a slightly bigger model (`yolo26s.pt` instead of `yolo26n.pt`) while cutting the epoch count down to `12` so it wouldn't sit training forever. The basic idea was that a model with a bit more capacity might learn crowded VisDrone objects faster, and trimming epochs from `15` to `12` would keep runtime reasonable—ideally saving time while keeping accuracy around the same level or even better.

* **Model Capacity (`yolo26n.pt` → `yolo26s.pt`):** Gives the network more parameters/capacity to handle busy scenes with lots of small objects without needing a huge number of epochs.
* **Shorter Run (`epochs=12` at `imgsz=800`):** Keeps the extra resolution from Experiment 1 while cutting down epochs to save time and Colab usage.

### Results & Comparison
| Run | Setup | Precision | Recall | mAP50 | mAP50-95 | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `yolo26n`, `imgsz=640`, `batch=16`, `epochs=30` | 0.40674 | 0.30647 | 0.28867 | 0.15964 | ~72.6 min (4358.3s) |
| **Experiment 1** | `yolo26n`, `imgsz=800`, `batch=16`, `epochs=15` | 0.43215 | 0.33795 | 0.32188 | 0.18113 | ~45.2 min (2714.5s) |
| **Part IV (Imp. 1)** | `yolo26s`, `imgsz=800`, `batch=16`, `epochs=12` | 0.52483 | 0.40679 | 0.41552 | 0.24602 | ~38.8 min (2327.4s) |

<img width="2400" height="1200" alt="results (1)" src="https://github.com/user-attachments/assets/0d4a0a74-5529-4e48-b6e6-4b662c85916a" />


### Takeaways
* **Better accuracy in less time:** Even though `epochs` was lowered to `12`, switching to `yolo26s.pt` at `imgsz=800` beat both the baseline and Experiment 1 on every metric (`Precision = 0.52483`, `Recall = 0.40679`, `mAP50 = 0.41552`, `mAP50-95 = 0.24602`) and finished in ~38.8 minutes.
* **Lower losses:** Validation box loss (`1.74144`) and validation classification loss (`1.32260`) both dropped noticeably compared to the earlier runs, showing better localization and class predictions.
* **Practical trade-off:** For a student project with limited GPU time, pairing a slightly larger model (`yolo26s`) and `imgsz=800` with a shorter `12`-epoch run turned out to be a great balance of training time and detection quality—though giving it even more epochs could be tested next if extra runtime isn't an issue.

## ⚖️ Part V - Comparative Model Benchmark (`YOLO11s`)

### Setup & Comparison Goal
To see how our `yolo26s` run from Part IV stacks up against a different YOLO version, we ran `yolo11s` (`9,416,670` parameters, `21.4` GFLOPs) using the exact same training settings (`imgsz=800`, `batch=16`, `epochs=12`). Keeping resolution, batch size, and epochs the same makes it a fair side-by-side comparison of the two architectures on VisDrone.

### Results Comparison
| Run | Model / Setup | Precision | Recall | mAP50 | mAP50-95 | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `yolo26n`, `imgsz=640`, `batch=16`, `epochs=30` | 0.40674 | 0.30647 | 0.28867 | 0.15964 | ~72.6 min (4358.3s) |
| **Experiment 1** | `yolo26n`, `imgsz=800`, `batch=16`, `epochs=15` | 0.43215 | 0.33795 | 0.32188 | 0.18113 | ~45.2 min (2714.5s) |
| **Part IV** | `yolo26s`, `imgsz=800`, `batch=16`, `epochs=12` | 0.52483 | 0.40679 | 0.41552 | 0.24602 | ~38.8 min (2327.4s) |
| **Part V** | `yolo11s`, `imgsz=800`, `batch=16`, `epochs=12` | 0.50622 | 0.40167 | 0.40515 | 0.23781 | ~34.2 min (2052.2s) |

<img width="1600" height="640" alt="part5_comparison" src="https://github.com/user-attachments/assets/ac820b49-be52-4416-b62d-6450ba7bb840" />

### Takeaways
* **Very close performance:** `yolo11s` came within ~`0.010` of `yolo26s` on `mAP50` (`0.40515` vs. `0.41552`) and ~`0.008` on `mAP50-95` (`0.23781` vs. `0.24602`), while still crushing the original `yolo26n` baseline.
* **Slightly faster training run:** `yolo11s` finished all 12 epochs in ~`34.2` minutes (`0.570` hours) compared to ~`38.8` minutes for `yolo26s`, with validation speed around `4.9ms` inference per image (`0.4ms` preprocess, `2.3ms` postprocess) on the Tesla T4.
* **Class-level pattern:** Just like earlier runs, larger/clearer targets like `car` (`0.798` mAP50) and `bus` (`0.539` mAP50) were detected much better than tight/small categories like `bicycle` (`0.164` mAP50) and `awning-tricycle` (`0.144` mAP50).
* **Overall verdict:** Both `yolo26s` and `yolo11s` at `imgsz=800` for 12 epochs work well—`yolo26s` edged out slightly higher accuracy, while `yolo11s` was a little quicker to train.


### 📝 Test-Challenge Inference (`yolo26s`, Unlabeled Split)
Since the VisDrone `test-challenge` split does not include local ground-truth labels, we cannot report `mAP` on it. Instead, we ran inference (`imgsz=800`, `conf=0.25`, `iou=0.45`) across the `test-challenge` images using our best `yolo26s` weights from Part IV and visually inspected sample outputs—especially busy scenes and tricky scenarios with lots of traffic going on. Overall, predictions looked solid in simple-to-medium scenarios, capturing basically everything in sight. Once we got to more tricky and busy scenarios or in lower light, it still essentially captured everything but sometimes would miss clumps of objects or people. This is still overall great performance as those hard-to-understand scenarios of dark and blurry objects or big groups of objects that are indistinguishable from each other are even hard to recognise for humans. In the end the performance was great and satisfactory. 

* **Busy & Open Scene (`0000231_04500_d_0000010.jpg`):** Captures a wide, packed street and plaza view—shows that at farther distances the model struggles to reliably tell apart tiny/crowded objects and misses some nearby bikes.
  <img width="1920" height="1080" alt="0000231_04500_d_0000010" src="https://github.com/user-attachments/assets/b1315fb3-1b1c-42ab-80fa-af18eee5c5d6" />

* **Overhead / High-Angle Scene (`0000009_01723_d_0000006.jpg`):** Looks strong overall, picking up most of the cars, vans, and pedestrians across the frame from above.
  <img width="1360" height="765" alt="0000009_01723_d_0000006" src="https://github.com/user-attachments/assets/c76ceee0-43b0-4e63-ba04-0deb51bf650e" />

* **Low-Light Street Scene (`0000119_02380_d_0000084.jpg`):** Handles nighttime road lighting fairly well, catching the main vehicles and nearby road users with decent confidence.
  <img width="1360" height="765" alt="0000119_02380_d_0000084" src="https://github.com/user-attachments/assets/521def36-3d13-4916-a12a-06a359a052bf" />

  
* **Low-Light Crowd Scene (`0000075_01634_d_0000005.jpg`):** Tracks pedestrians and some riders in a busy lit street at night, though it misclassifies a street bench/structure as a `tricycle`.
  <img width="1920" height="1080" alt="0000075_01634_d_0000005" src="https://github.com/user-attachments/assets/4c6517ed-1998-42d6-a5c7-73491b35461f" />

* **Busy Evening / Night Traffic (`0000104_02076_d_0000064.jpg`):** Heavy traffic environment where major cars and vans are tracked well, while some motorbikes (`motor`) in dense/distant spots get missed.
  <img width="1360" height="765" alt="0000104_02076_d_0000064" src="https://github.com/user-attachments/assets/090eefe8-7fe5-40e9-b35c-a259a75f0d43" />



## Summary & Reflections

Working through this project gave a pretty real look at how much time and trial-and-error goes into training object detection models on a busy dataset like VisDrone. Even with solid GPU hardware, training runs still take a big chunk of time, especially when you start pushing image resolution higher or running longer epoch counts, so you quickly learn to plan runs carefully and watch out for usage limits.

One of the biggest takeaways for me was that you don't always need complicated tweaks or massive runtimes to get strong results. Stepping up to a slightly bigger model at higher resolution with fewer epochs actually cut down training time compared to the longer baseline while bumping up accuracy, and comparing against `yolo11s` showed how close two solid models can be under the exact same setup. At the end of the day, finding a straightforward setup that keeps performance high while cutting out extra complexity and saving time is a huge win on a student project.
