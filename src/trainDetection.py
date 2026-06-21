from ultralytics import YOLO

if __name__ == "__main__":
    data_yaml = "./Datasets/Humans/data.yaml"
    model = YOLO('yolo11m.pt')

    augmentations = {
        'fliplr': 0.5,
        'degrees': 15.0,
        'translate': 0.3, 
        'scale': 0.5, 
        'shear': 30.0,    
    }

    results = model.train(
        data=data_yaml,
        epochs=1000,
        batch=28,
        save_period=100,
        imgsz=640,
        augment=True,
        **augmentations,
        device='0',
    )

    model.save('model_peshehod.pt')