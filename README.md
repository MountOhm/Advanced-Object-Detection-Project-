# Advanced-Object-Detection-Project-

# Design, Optimization, and Comparative Evaluation of Modern YOLO Models for Real-World Object Detection (VisDrone)

## Part I - Baseline Model and Observations

### Dataset & Setup
* **Dataset:** VisDrone-DET (Task 1: Object Detection in Images) — dense aerial/drone scenes featuring small objects and crowded targets across 10 classes (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`).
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

## Part II - Loss Curve and Fitting Analysis

* **Convergence Behavior:** Both training and validation losses (`box_loss`, `cls_loss`, and `l1_loss`) fall sharply over roughly the first 10–15 epochs and flatten out smoothly toward epoch 30 as the learning rate decays, while `mAP50` and `mAP50-95` plateau near `0.289` and `0.160`.
* **Overfitting vs. Underfitting Diagnosis:** There is no severe overfitting—validation losses continue trending downward alongside training losses rather than rising, and validation `cls_loss` (`1.53440`) remains close to training `cls_loss` (`1.43702`). However, `val/l1_loss` (`0.00357`) sits higher than `train/l1_loss` (`0.00276`), and recall stays around `~0.31` compared to `~0.41` precision, pointing to **moderate underfitting / resolution and capacity limitations** rather than memorization.
* **Dataset Size & Model Capacity:** VisDrone contains crowded, small-scale objects where fine visual details matter heavily. A compact `n` model at `imgsz=640` has limited capacity and downsamples small targets, making it harder to recall dense/small objects even when precision on detected objects is moderate.

Having a fairly large dataset with lots of crowded objects helps keep the nano model from just memorizing the training set, so validation loss doesn't blow up even as the learning rate decays over 30 epochs. At the same time, a small model at imgsz=640 only has so much capacity and resolution to work with, which is likely why recall stays lower and the curves flatten out before catching all the tiny targets. Overall, it feels like a classic case of needing more capacity, higher resolution, or more tuning rather than fighting overfitting.



---

## Part III - Structured Experimental Design

### Experimental Setup & Controlled Variable
* **Controlled Variable:** *(e.g., Image resolution `imgsz`, model size `n/s/m`, data augmentation, learning rate schedule, batch size, or epochs)*
* **Experimental Settings:** *(Document exact hyperparameters kept fixed vs. varied)*

### Quantitative Results & Analysis
| Experiment Run | Controlled Change | Precision | Recall | mAP50 | mAP50-95 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | `yolo26n`, `imgsz=640`, `batch=16`, `epochs=30` | 0.40674 | 0.30647 | 0.28867 | 0.15964 | Initial baseline |
| **Experiment 1** | *(TBD)* | - | - | - | - | *(TBD)* |

insert experiment results plot or comparison image here

---

## Part IV - Iterative Model Improvement

### Improvement Cycle #1
* **Baseline:** *(Reference Part I baseline metrics)*
* **Experimental Settings:** *(TBD)*
* **Controlled Modification:** *(TBD)*
* **Evaluation:** *(TBD)*
* **Analysis:** *(TBD)*
* **Conclusion:** *(TBD)*

| Configuration | Precision | Recall | mAP50 | mAP50-95 | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | 0.40674 | 0.30647 | 0.28867 | 0.15964 | Starting point |
| **Improved Model** | *(TBD)* | - | - | - | *(TBD)* |

insert improvement cycle image here

---

## Part V - Multi-Version YOLO Comparison & Challenge Evaluation (Optional)

### Multi-Version Comparison
| Model Version | Model Size | Precision | Recall | mAP50 | mAP50-95 | Inference / Training Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **YOLOv26n (Baseline)** | Nano | 0.40674 | 0.30647 | 0.28867 | 0.15964 | Baseline run |
| **Comparison Model** | *(TBD)* | - | - | - | - | *(TBD)* |

insert comparison chart image here

### Challenge Test Set Notes (Optional)
* *(Add notes/results if evaluating on `testset-challenge`)*

insert challenge evaluation image here
