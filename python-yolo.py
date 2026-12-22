from ultralytics import YOLO
import os

# Folder of test images to run the trained model on
folder_path = './datasets/test/images'

# Trained broken-wire detection weights (included in this repository)
model = YOLO('best.pt')

for filename in os.listdir(folder_path):
    file_path = os.path.join(folder_path, filename)

    if os.path.isfile(file_path):
        try:
            results = model(file_path)
            for i, result in enumerate(results):
                print(f'Displaying results for image {i + 1}')
                result.show()

            input('Press enter for next file...')
        except Exception as e:
            print(f'Could not open {filename}: {e}')
