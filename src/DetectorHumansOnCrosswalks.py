import cv2
import numpy as np
from ultralytics import YOLO


class Human:
    def __init__(self, x1, y1, x2, y2, conf, id):
        self.id = id
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.confidence = conf
        self.width = x2-x1
        self.height = y2-y1

class HumanDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def detect_people(self, image, conf_threshold=0.5) -> list[Human]:
        results = self.model.track(
            image, 
            persist=True,
            conf=conf_threshold,
            classes=[0],
            verbose=False
        )

        people = []
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, conf, id in zip(boxes, confidences, ids):
                x1, y1, x2, y2 = map(int, box)
                people.append(Human(x1, y1, x2, y2, conf, id))

        return people
    
    def visualize(self, image, people: list[Human], color=(125, 125, 125)):
        vis_image = image.copy()
        for person in people:
            cv2.rectangle(vis_image, (person.x1, person.y1), (person.x2, person.y2), color, 2)
            cv2.putText(vis_image, f"ID: {person.id}", (person.x1, person.y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return vis_image

class RoadSegmentation:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.results = None
        self.mask = None
        self.class_encoding = {
            "road": 1,        
            "zebra": 2
        }
    
    def segment(self, image, conf_threshold: float = 0.5):
        self.results = self.model.predict(image, conf=conf_threshold, verbose=False)
        self.mask = self.create_mask()
    
    def create_mask(self) -> np.ndarray:
        if not self.results or not self.results[0].masks:
            return np.zeros((self.results[0].orig_img.shape[:2]), dtype=np.uint8)
        
        result = self.results[0]
        h, w = result.orig_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if result.masks is None:
            return mask
        
        for mask_data, class_id in zip(result.masks.data.cpu().numpy(), result.boxes.cls.cpu().numpy()):
            class_name = result.names[int(class_id)]
            if class_name in self.class_encoding:
                resized_mask = cv2.resize(mask_data.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                mask[resized_mask > 0.5] = self.class_encoding[class_name]
        
        return mask
    
    def visualize(self, image, road_color = (0,0,255), zebra_color = (0,255,0), alpha: float = 0.4):
        mask = self.mask
        if mask.sum() == 0:
            return image
        
        vis_image = image.copy()
        color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        color_mask[mask == self.class_encoding["road"]] = road_color
        color_mask[mask == self.class_encoding["zebra"]] = zebra_color
        
        return cv2.addWeighted(vis_image, 1-alpha, color_mask, alpha, 0)
    
class HumansOnCrosswalk:
    def get_people(self, people: list[Human], mask: np.ndarray):
        people_on_crosswalks = []
        people_on_road = []

        
        for person in people:
            check_points = [
                ((person.x1 + person.x2) // 2, person.y2),  # Центр нижней границы
                (person.x1 + int(0.25 * person.width), person.y2),  # 25% от левого края снизу
                (person.x2 - int(0.25 * person.width), person.y2),  # 25% от правого края снизу
                
                ((person.x1 + person.x2) // 2, (person.y1 + person.y2) // 2),  # Центр
                (person.x1 + int(0.25 * person.width), (person.y1 + person.y2) // 2),  # 25% слева по центру
                (person.x2 - int(0.25 * person.width), (person.y1 + person.y2) // 2),  # 25% справа по центру
                
                ((person.x1 + person.x2) // 2, person.y1),  # Центр верхней границы
                (person.x1 + int(0.25 * person.width), person.y1),  # 25% от левого края сверху
                (person.x2 - int(0.25 * person.width), person.y1)   # 25% от правого края сверху
            ]
            
            on_crosswalk = False
            on_road = False
        
            for x, y in check_points:
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                    pixel_value = mask[y, x]
                    if pixel_value == 2:  # Пешеходный переход
                        on_crosswalk = True
                    elif pixel_value == 1:  # Дорога
                        on_road = True
        
            if on_crosswalk:
                people_on_crosswalks.append(person)
            elif on_road:
                people_on_road.append(person)
    
        return people_on_crosswalks, people_on_road
    
    def visualize(self, image, people_on_crosswalks: list[Human], people_on_road: list[Human], color_on_road = (0,0,255), color_on_zebra = (0,255,0)):
        vis_image = image.copy()
        
        for person in people_on_road:
            cv2.rectangle(vis_image, (person.x1, person.y1), (person.x2, person.y2), color_on_road, 2)
            cv2.putText(vis_image, f"ID: {person.id}", (person.x1, person.y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_on_road, 2)
        
        for person in people_on_crosswalks:
            cv2.rectangle(vis_image, (person.x1, person.y1), (person.x2, person.y2), color_on_zebra, 2)
            cv2.putText(vis_image, f"ID: {person.id}", (person.x1, person.y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_on_zebra, 2)
        
        return vis_image

def main():
    cap = cv2.VideoCapture("input.mp4")
    
    detector = HumansOnCrosswalk()
    humans = HumanDetector("./models/human_detect8m.pt")
    road = RoadSegmentation("./modelsroad_segmentation8m.pt")

    frame_counter = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_counter += 1

        if frame_counter == 1:
            road.segment(frame)

        people = humans.detect_people(frame, 0.5)
        people_on_cross, people_on_road = detector.get_people(people, road.mask)

        img = road.visualize(frame)
        img = detector.visualize(img, people_on_cross, people_on_road)
         
        cv2.imshow("Detection", img)
        cv2.waitKey(20)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
