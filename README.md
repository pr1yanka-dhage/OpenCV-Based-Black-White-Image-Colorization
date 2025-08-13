# Colorize Black & White Image

This Deep Learning project aims to colorize black & white images using Python.
We will use OpenCV's Deep Neural Network (DNN) for this task.


## Lab Color Space

Lab is another three-channel color space, similar to RGB:

* **L channel**: Lightness
* **a channel**: Green–Red
* **b channel**: Blue–Yellow

In Lab, the grayscale information is only in the L channel. This makes Lab ideal for colorization tasks.

---

## Problem Statement

We want to **predict the `a` and `b` channels** given a grayscale image.
We will use OpenCV DNN architecture trained on ImageNet:

* **Input**: L channel (grayscale)
* **Target**: a, b channels (color)

---

## Steps to Implement Image Colorization

We will use a **pre-trained Caffe model**, along with a `.prototxt` file and a `.npy` file:

1. Create a directory named `models`:

```python
!mkdir models
```

2. Download necessary files:

```python
!wget https://github.com/richzhang/colorization/blob/caffe/colorization/resources/pts_in_hull.npy?raw=true -O ./pts_in_hull.npy
!wget https://raw.githubusercontent.com/richzhang/colorization/caffe/colorization/models/colorization_deploy_v2.prototxt -O ./models/colorization_deploy_v2.prototxt
!wget http://eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/files/demo_v2/colorization_release_v2.caffemodel -O ./models/colorization_release_v2.caffemodel
```

---

## Import Essential Libraries

```python
import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt
import os.path
```

---

## Read B\&W Image and Load the Caffe Model

```python
frame = cv.imread("new.jpg")

numpy_file = np.load('./pts_in_hull.npy')
Caffe_net = cv.dnn.readNetFromCaffe(
    "./models/colorization_deploy_v2.prototxt",
    "./models/colorization_release_v2.caffemodel"
)

rgb_img = cv.cvtColor(frame, cv.COLOR_BGR2RGB)  # Convert BGR to RGB
plt.imshow(rgb_img)
plt.show()
```

---

## Add Layers to the Caffe Model

```python
numpy_file = numpy_file.transpose().reshape(2, 313, 1, 1)
Caffe_net.getLayer(Caffe_net.getLayerId('class8_ab')).blobs = [numpy_file.astype(np.float32)]
Caffe_net.getLayer(Caffe_net.getLayerId('conv8_313_rh')).blobs = [np.full([1, 313], 2.606, np.float32)]
```

---

## Extract L Channel and Resize

```python
input_width, input_height = 224, 224

rgb_img = (frame[:, :, [2, 1, 0]] * 1.0 / 255).astype(np.float32)
lab_img = cv.cvtColor(rgb_img, cv.COLOR_RGB2Lab)
l_channel = lab_img[:, :, 0]

l_channel_resize = cv.resize(l_channel, (input_width, input_height))
l_channel_resize -= 50
```

---

## Predict `ab` Channel and Save Result

```python
Caffe_net.setInput(cv.dnn.blobFromImage(l_channel_resize))
ab_channel = Caffe_net.forward()[0, :, :, :].transpose((1, 2, 0))

original_height, original_width = rgb_img.shape[:2]
ab_channel_us = cv.resize(ab_channel, (original_width, original_height))

lab_output = np.concatenate((l_channel[:, :, np.newaxis], ab_channel_us), axis=2)
bgr_output = np.clip(cv.cvtColor(lab_output, cv.COLOR_Lab2BGR), 0, 1)

cv.imwrite("./result.png", (bgr_output * 255).astype(np.uint8))
```

---

## Output

```python
frame1 = cv.imread("result.png")
rgb_img = cv.cvtColor(frame1, cv.COLOR_BGR2RGB)
plt.imshow(rgb_img)
plt.show()
```

---

## GUI for Colorization

```python
%%writefile gui.py
import tkinter as tk
from tkinter import *
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2 as cv
import matplotlib
matplotlib.use('Agg')

numpy_file = np.load('./pts_in_hull.npy')
Caffe_net = cv.dnn.readNetFromCaffe(
    "./models/colorization_deploy_v2.prototxt",
    "./models/colorization_release_v2.caffemodel"
)
numpy_file = numpy_file.transpose().reshape(2, 313, 1, 1)

class Window(Frame):
    def __init__(self, master=None):
        Frame.__init__(self, master)
        self.master = master
        self.master.title("B&W Image Colorization")
        self.pack(fill=BOTH, expand=1)
        self.canvas = tk.Canvas(self)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.image = None
        self.image2 = None
        self.createMenu()

    def createMenu(self):
        menu = Menu(self.master)
        self.master.config(menu=menu)
        file = Menu(menu)
        file.add_command(label="Upload Image", command=self.uploadImage)
        file.add_command(label="Color Image", command=self.color)
        menu.add_cascade(label="File", menu=file)

    def uploadImage(self):
        filename = filedialog.askopenfilename(initialdir=os.getcwd())
        if not filename:
            return
        self.processImage(filename)

    def processImage(self, filename):
        frame = cv.imread(filename)
        Caffe_net.getLayer(Caffe_net.getLayerId('class8_ab')).blobs = [numpy_file.astype(np.float32)]
        Caffe_net.getLayer(Caffe_net.getLayerId('conv8_313_rh')).blobs = [np.full([1, 313], 2.606, np.float32)]

        input_width, input_height = 224, 224
        rgb_img = (frame[:, :, [2, 1, 0]] * 1.0 / 255).astype(np.float32)
        lab_img = cv.cvtColor(rgb_img, cv.COLOR_RGB2Lab)
        l_channel = lab_img[:, :, 0]
        l_channel_resize = cv.resize(l_channel, (input_width, input_height))
        l_channel_resize -= 50

        Caffe_net.setInput(cv.dnn.blobFromImage(l_channel_resize))
        ab_channel = Caffe_net.forward()[0, :, :, :].transpose((1, 2, 0))
        ab_channel_us = cv.resize(ab_channel, (frame.shape[1], frame.shape[0]))
        lab_output = np.concatenate((l_channel[:, :, np.newaxis], ab_channel_us), axis=2)
        bgr_output = np.clip(cv.cvtColor(lab_output, cv.COLOR_Lab2BGR), 0, 1)

        cv.imwrite("./result.png", (bgr_output * 255).astype(np.uint8))

    def color(self):
        load = Image.open("./result.png").resize((480, 360), Image.ANTIALIAS)
        self.render3 = ImageTk.PhotoImage(load)
        self.canvas.create_image(240, 180, image=self.render3)

root = tk.Tk()
root.geometry("980x600")
root.title("B&W Image Colorization GUI")
app = Window(root)
app.pack(fill=tk.BOTH, expand=1)
root.mainloop()
```
