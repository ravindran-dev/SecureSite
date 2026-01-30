"""
Instructions to get a real PPE detection model:

Since public PPE models are not readily available via direct download,
here are your options:

OPTION 1: Roboflow Universe (Recommended)
1. Visit: https://universe.roboflow.com/
2. Search: "construction ppe" or "hard hat safety vest"
3. Good datasets:
   - "Construction Site Safety" by Roboflow
   - "Hard Hat Detection" by various authors
   - "PPE Detection" datasets
4. Click on a dataset → "Download Dataset" → Choose "YOLOv8" format
5. You may need to create a free account
6. Download and extract the weights file (best.pt or similar)
7. Copy to: models/yolov8_ppe.pt

OPTION 2: Train Your Own
1. Collect/download construction site images
2. Label them with: person, helmet, vest
3. Use Roboflow or Label Studio for annotation
4. Train with: yolo train data=your_dataset.yaml model=yolov8n.pt epochs=50

OPTION 3: Use Kaggle Models
1. Visit: https://www.kaggle.com/
2. Search: "hard hat detection yolov8"
3. Download pre-trained weights
4. Place in models/yolov8_ppe.pt

CURRENT STATUS:
- Using YOLOv8m (better person detection)
- Can detect workers but NOT helmets/vests
- For demo purposes, this shows the detection capability
"""

print(__doc__)
