import cv2
import matplotlib.pyplot as plt

def load_image(path):
    image = cv2.imread(path)
    if image is None:
        raise ValueError("Не удалось загрузить изображение")
    return image

def show(image, title="Image"):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.title(title)
    plt.axis("off")
    plt.show()
