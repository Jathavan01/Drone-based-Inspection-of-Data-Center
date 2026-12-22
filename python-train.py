from ultralytics import YOLO

# Path to the dataset YAML file (lists the training/validation image folders and class names)
dataset_yaml = './datasets/data.yaml'

# Pre-trained weights to start from (YOLO11 nano)
weights = 'yolo11n.pt'

# Create a YOLO model object
model = YOLO(weights)

# Start the training process
model.train(
    data=dataset_yaml,  # Path to dataset YAML
    epochs=50,          # Number of epochs
    batch=16,           # Batch size
    imgsz=640,          # Image size
)
