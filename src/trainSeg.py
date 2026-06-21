from ultralytics import YOLO

if __name__ == "__main__":
    data_yaml = "./Datasets/Crosswalks/data.yaml"
    model = YOLO("yolov8m-seg.pt")

    augmentations = {
        'fliplr': 0.5,
        'degrees': 5.0,    
        'translate': 0.3,    
        'scale': 0.5,       
        'shear': 5.0,        
    }

    results = model.train(
        data=data_yaml,
        epochs=100,
        batch=8,
        save_period=20,
        imgsz=640,
        augment=True,
        **augmentations,
        device='0',
    )

    model.save('model_road_seg.pt')