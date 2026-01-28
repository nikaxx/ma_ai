import os
import cv2
from pathlib import Path
from PIL import Image, ExifTags, ImageOps
import imageio.v3 as iio
import torchvision
import argparse

# returns height (rows) and width (columns)
# in that order
# based on image id
def get_image_shape(original_image):
    base_image = cv2.imread(root_images + original_image)
    height, width, depth = base_image.shape #image ...e5.jpg height = 640, width = 853
    return height, width


# path to dataset
# paths from command line
parser = argparse.ArgumentParser()
parser.add_argument(
"root_dataset",
help="Path to dataset folder (must contain an 'images' subfolder)",
)
args = parser.parse_args()
# path to dataset
root_dataset = args.root_dataset.rstrip("/") + "/"

# path to images
root_images = root_dataset + "images/"


# path to image file 
# checking if the file exists
image_file_name = "mosquito_mobile_portrait.jpg"

list_of_filenames = []

my_image_file_path = os.path.join(root_images, image_file_name)
my_image_file = Path(my_image_file_path)
if my_image_file.is_file():

    # openCV reading
    base_image = cv2.imread(my_image_file_path)
    #cv2.imshow("Original", base_image)
    # add wait key. window waits until user presses a key
    #cv2.waitKey(0)
    # and finally destroy/close all open windows
    #cv2.destroyAllWindows()
    print("OpenCV reading of dimensions")
    height, width, depth = base_image.shape 
    print(f'Image: {image_file_name} has height: {height} and width: {width} when reading with opencv library')

    # Pillow reading
    img = Image.open(my_image_file_path)
    #cv2.imshow("Original", base_image)
    # add wait key. window waits until user presses a key
    #cv2.waitKey(0)
    # and finally destroy/close all open windows
    #cv2.destroyAllWindows()
    print("Pillow reading of dimensions")
    width2, height2 = img.size 
    print(f'Image: {image_file_name} has height: {height2} and width: {width2} when reading with Pillow library')

     # imageio reading
    imgage_io = iio.imread(my_image_file_path)
    #cv2.imshow("Original", base_image)
    # add wait key. window waits until user presses a key
    #cv2.waitKey(0)
    # and finally destroy/close all open windows
    #cv2.destroyAllWindows()
    print("ImageIO reading of dimensions")
    #print(imgage_io.shape)
    width3, height3, depth3 = imgage_io.shape 
    print(f'Image: {image_file_name} has height: {height3} and width: {width3} when reading with ImageIO library')

    #skimage, imagemagic, file from cmnd line, metadata read
    # matplot lib for showing image
    

    # transposing image 
    img_exif = img.getexif()
    if img_exif is not None:
        for key, val in img_exif.items():
            if key in ExifTags.TAGS and key == 274:
                    orientation = val
    if orientation > 1:
        img_transposed = ImageOps.exif_transpose(img)
        print("Pillow reading of dimensions - transposed image")
        width4, height4 = img_transposed.size 
        print(f'Image: {image_file_name} has height: {height4} and width: {width4} when transposing and reading with Pillow library')

    imageTensor = torchvision.transforms.ToTensor()(img_transposed)
    