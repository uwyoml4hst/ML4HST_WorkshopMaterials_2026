# Machine Learning for High School Teachers (ML4HST) 2026

Workshop materials for **ML4HST 2026**, a four-day professional development workshop held **July 13–16, 2026**. It introduces high school teachers to artificial intelligence and machine learning through no-code tools, Python notebooks and hands-on robotics projects that can be brought back to the classroom.

The full daily schedule is in [ML4HST_Schedule_2026_Final.pdf](ML4HST_Schedule_2026_Final.pdf).

---

## Repository layout

```
WorkshopMaterials_2026/
├── 1 - Monday/      Slides, notebooks and project files for each Monday session
├── 2 - Tuesday/
├── 3 - Wednesday/
├── 4 - Thursday/
├── Code/            Code-only copies (notebooks, scripts, trained models), organized by day
└── ML4HST_Schedule_2026_Final.pdf
```

Within each day, folders are numbered in session order and named by time slot (for example, `3 - 1245-145` is the 12:45–1:45 PM session).

Notebooks often come in two versions:
- **`*_template.ipynb` / `*_temp.ipynb`**: the participant version, with blanks to fill in
- **`*.ipynb`**: the completed reference solution

---

## Sessions

### Day 1 – Monday: Foundations
| Session | Topic | Materials |
|---|---|---|
| 8:45–9:45 | Introduction to AI and ML | Slides |
| 10:00–11:00 | ML Fundamentals (Neural Network Playground) | Slides |
| 12:45–1:45 | Logistic Regression with scikit-learn (Iris) | Slides, Jupyter notebooks |
| 2:00–2:30 | Introduction to CNNs | Slides, Jupyter notebooks |
| 2:45–4:30 | MechDog Gesture Recognition | Slides, Arduino sketches, Python data collection & Colab training notebook |

### Day 2 – Tuesday: No-code ML & Edge AI
| Session | Topic | Materials |
|---|---|---|
| 8:15–9:15 | K-Means Football Score Clustering with KNIME | Slides, KNIME workflow, `scores.csv` |
| 9:30–10:00 | Bayes Diabetes Prediction with KNIME | Slides, KNIME workflow, `diabetes.csv` |
| 10:15–11:00 | Perceptron & MLP | Slides, notebooks, activity PDF, data |
| 12:45–1:45 | Object Detection with PictoBlox | Slides, PictoBlox project, test images. *Training dataset available on request (see below)* |
| 2:00–3:00 | Edge AI Applications using Arduino and PictoBlox | Slides, PictoBlox project, test images |
| 3:15–4:30 | SpiderPi Gesture Recognition | Slides, CNN training notebook, ONNX model, inference script |

### Day 3 – Wednesday: Applied Projects
| Session | Topic | Materials |
|---|---|---|
| 8:15–9:15 | Smart Home AI Weather Reporter with PictoBlox | Slides, PictoBlox project, trained model, sensor dataset |
| 9:30–10:00 | Seed Identification with PictoBlox | Slides. *Image datasets available on request (see below)* |
| 10:15–11:15 | Decision Tree & Ice Cream Sales Linear Regression with KNIME | Slides, KNIME workflows, CSV data |
| 12:15–1:15 | Muscle Sensor Activity Detection for DVT | Slides, KNIME workflow, EMG data (`Code/`) |
| 1:30–2:30 | Intro to TurboPi | Slides |
| 2:45–4:30 | Maze Training & Implementation | Slides, training notebook. *Maze dataset available on request (see below)* |

### Day 4 – Thursday: LLMs & Classroom Implementation
| Session | Topic | Materials |
|---|---|---|
| 8:15–9:15 | LLM Usage for Teachers | Slides |
| 9:30–11:15 | LLM Programming with Raspberry Pi AI HAT | Slides, plant classifier notebook, ONNX model. *Plant dataset available on request (see below)* |
| 12:15–1:15 | TonyPi Digit Classification (MNIST) | Slides, PyTorch notebook, inference script |
| 1:30–2:30 | Classroom Module and Lesson Planning | Slides |

---

## Software and hardware

**Software**
- [KNIME Analytics Platform](https://www.knime.com/) for the `.knwf` workflows
- [PictoBlox](https://thestempedia.com/product/pictoblox/) for the `.sb3` projects
- Python 3 with Jupyter or [Google Colab](https://colab.research.google.com/) for the `.ipynb` notebooks (scikit-learn, PyTorch, ONNX)
- [Arduino IDE](https://www.arduino.cc/en/software) for the `.ino` sketches
- Microsoft PowerPoint (or a compatible viewer) for the slides

**Hardware used in the workshop**
- Hiwonder MechDog, SpiderPi, TurboPi and TonyPi robots
- Raspberry Pi with AI HAT
- Arduino-compatible boards and a muscle (EMG) sensor

You can still follow most of the activities without the hardware by using the slides, notebooks and KNIME/PictoBlox projects.

---

## Large files available on request

Some datasets and archives are too large to store on GitHub (GitHub's per-file limit is 100 MB). They are **not included in this repository**, but a `README.md` has been left in each spot where they belong.

| File / folder | Size | Used in |
|---|---|---|
| `Code/3 - Wednesday/6 - 245 - 430/1 - Maze Training/Maze.zip` | ~1.7 GB | Wednesday – Maze Training |
| `2 - Tuesday/4 - 1245-145/Classroom Waste Detection.zip` | ~147 MB | Tuesday – Object Detection with PictoBlox |
| `3 - Wednesday/2 - 930 - 1000/seed_training/` | ~920 MB (300 images) | Wednesday – Seed Identification |
| `3 - Wednesday/2 - 930 - 1000/seed_testing/` | ~450 MB (150 images) | Wednesday – Seed Identification |
| `Code/4 - Thursday/2 - 930 - 1000/Plant_dataset/` | ~480 MB (3,000+ images) | Thursday – Plant classifier |

**To request these files**, contact **Dr. Suresh Muknahallipatna ([sureshm@uwyo.edu](mailto:sureshm@uwyo.edu))**. Please include your name, school and which files you need.

---

## Acknowledgments

ML4HST 2026 was hosted by the **University of Wyoming**.
