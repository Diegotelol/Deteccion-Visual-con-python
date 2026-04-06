from tkinter import *
from PIL import Image, ImageTk
import imutils
import cv2
import numpy as np
from ultralytics import YOLO
import math

def images(img, imgtxt): 
    img = np.array(img, dtype='uint8')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img_ = ImageTk.PhotoImage(image=img)
    lblimg.configure(image=img_)
    lblimg.image = img_

    imgtxt = np.array(imgtxt, dtype='uint8')
    imgtxt = cv2.cvtColor(imgtxt, cv2.COLOR_BGR2RGB)
    imgtxt = Image.fromarray(imgtxt)
    img_txt = ImageTk.PhotoImage(image=imgtxt)
    lblimgtxt.configure(image=img_txt)
    lblimgtxt.image = img_txt

def Scanning(): 
    global lblimg, lblimgtxt
    lblimg = Label(pantalla)
    lblimg.place(x=75, y=260)
    lblimgtxt = Label(pantalla)
    lblimgtxt.place(x=995, y=310)

    if cap is not None:
        ret, frame = cap.read()
        frame_show = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if ret:

            results = model(frame, stream=True, verbose=False)
            highest_conf_box = None
            highest_conf = 0

            # Get highest-confidence prediction
            for res in results:
                for box in res.boxes:
                    conf = float(box.conf[0])
                    if conf > highest_conf:
                        highest_conf = conf
                        highest_conf_box = box

            if highest_conf_box and highest_conf > 0.5:
                x1, y1, x2, y2 = highest_conf_box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = max(0, x2), max(0, y2)

                cls = int(highest_conf_box.cls[0])
                conf_percent = int(highest_conf * 100)

                # Define properties for each class
                class_info = {
                    0: {"name": "Metal",   "color": (255, 255, 0),   "img": img_metal,   "txt": img_metaltxt},
                    1: {"name": "Glass",   "color": (255, 255, 255), "img": img_glass   ,   "txt": img_glasstxt},
                    2: {"name": "Plastic", "color": (0, 0, 255),     "img": img_plastic, "txt": img_plastictxt},
                    3: {"name": "Carton",  "color": (150, 150, 150), "img": img_carton,  "txt": img_cartontxt},
                    4: {"name": "Medical", "color": (255, 0, 0),     "img": img_medical, "txt": img_medicaltxt}
                }

                # Retrieve info
                name = class_info[cls]["name"]
                color = class_info[cls]["color"]
                img = class_info[cls]["img"]
                imgtxt = class_info[cls]["txt"]

                # Draw bounding box
                cv2.rectangle(frame_show, (x1, y1), (x2, y2), color, 2)
                text = f'{name} {conf_percent}%'
                sizetext = cv2.getTextSize(text, cv2.FONT_ITALIC, 1, 2)
                dim, baseline = sizetext[0], sizetext[1]
                cv2.rectangle(frame_show, (x1, y1 - dim[1] - baseline), (x1 + dim[0], y1 + baseline), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame_show, text, (x1, y1 - 5), cv2.FONT_ITALIC, 1, color, 2)

                # Show related images
                images(img, imgtxt)

            # Resize frame
            frame_show = imutils.resize(frame_show, width=640)
            im = Image.fromarray(frame_show)
            img_display = ImageTk.PhotoImage(image=im)

            lblVideo.configure(image=img_display)
            lblVideo.image = img_display
            lblVideo.after(10, Scanning)
        else:
            cap.release()

def ventana_principal(): 
    global model, img_metal, img_plastic, img_glass, img_carton, img_medical, lblVideo 
    global img_metaltxt, img_glasstxt, img_plastictxt, img_cartontxt, img_medicaltxt, pantalla, cap

    pantalla = Tk()
    pantalla.title('Reciclaje Inteligente')
    pantalla.geometry("1280x720")

    # Background
    imagenF = PhotoImage(file="SetUp/Canva.png")
    background = Label(image=imagenF)
    background.place(x=0, y=0, relwidth=1, relheight=1)

    # YOLO model
    model = YOLO("Modelos/best.pt")

    # Load reference images
    img_metal = cv2.imread('SetUp/metal.png')
    img_glass = cv2.imread('SetUp/Vidrio.png')
    img_plastic = cv2.imread('SetUp/plastico.png')
    img_carton = cv2.imread('SetUp/carton.png')
    img_medical = cv2.imread('SetUp/medical.png')
    img_metaltxt = cv2.imread("SetUp/metaltxt.png")
    img_glasstxt = cv2.imread("SetUp/vidriotxt.png")
    img_plastictxt = cv2.imread("SetUp/plasticotxt.png")
    img_cartontxt = cv2.imread("SetUp/cartontxt.png")
    img_medicaltxt = cv2.imread("SetUp/medicaltxt.png")

    lblVideo = Label(pantalla)
    lblVideo.place(x=319, y=118)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(3, 640)
    cap.set(4, 480)

    Scanning()
    pantalla.mainloop()

if __name__ == '__main__':
    ventana_principal()
