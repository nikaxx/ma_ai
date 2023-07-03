import cv2
import os
from PIL import Image, ExifTags, ImageOps
import shutil
from PIL.ExifTags import TAGS 

def copy_image_and_label(original_image_file, image_label_file):

    # copy image file
    #head_file_image, tail_file_image = os.path.split(original_image_file)
    images_destination_folder = os.path.join(selected_images_images)
    shutil.copy(original_image_file, images_destination_folder)
    
    # copy label file
    #head, tail = os.path.split(image_label_file)
    labels_destination_folder = os.path.join(selected_images_labels)
    shutil.copy(image_label_file, labels_destination_folder)

# find exi if orientation metadata of an image
def find_image_exif_orientation(original_image_file):
    orientation = None
    with Image.open(original_image_file) as pilImg:
        img_exif = pilImg.getexif()
        if img_exif is not None:
            for key, val in img_exif.items():
                if key in ExifTags.TAGS and key == 274:
                    orientation = val
                #print('{}: {} key number:{}'.format(TAGS[key], val, key))
    return orientation


# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# finding corresponding txt file with annotation
def find_image_label(image_id):
    image_label_file = ''
    for filename in os.listdir(root_annots):
        f = os.path.join(root_annots, filename)
        # checking if it is a file
        if os.path.isfile(f):
            # find correcponding label file
            image_label_id = find_image_id(filename)
            if image_id == image_label_id:
                image_label_file = f
    return image_label_file


# path to dataset
#root_dataset = "/home/monika/Documents/datasets/datasets_for_manipulations/testingbb/"
root_dataset = "/home/monika/Documents/datasets/datasets_for_manipulations/ma_images_v2/"

# path to images
root_images = root_dataset + "images/"

# path to annotations
root_annots = root_dataset + "labels/"


# create selected_images folder
selected_images = root_dataset + "selected_images"
if not os.path.exists(selected_images):
    os.makedirs(selected_images)

# create images folder inside selected_images folder
selected_images_images = os.path.join(selected_images, "images")
if not os.path.exists(selected_images_images):
    os.makedirs(selected_images_images)

# create labels inside selected_images folder
selected_images_labels = os.path.join(selected_images, "labels")
if not os.path.exists(selected_images_labels):
    os.makedirs(selected_images_labels)

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

all_annotations = os.listdir(root_annots)
print(f"Total annotations : {len(all_annotations)}")

# counter for correctly recognized images
selected_images_counter = 0
found_orientation_counter = 0
selected_labels_counter = 0

# iterate over files in
# that directory
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # find correcponding exif metadata (orientation)
            image_id = find_image_id(original_image)
            image_label_file = find_image_label(image_id)
            if os.path.isfile(original_image_file):
                image_exif_orientation = find_image_exif_orientation(original_image_file)
                if image_exif_orientation is not None:
                    found_orientation_counter += 1
                    #print(image_exif_orientation)
                    print(f"Orientation of image {original_image} is: {image_exif_orientation}")
                    #check if orientation is equal to 0 or to 1   
                    if image_exif_orientation < 2:
                        print(f"image {original_image} is going to be selected") 
                        copy_image_and_label(original_image_file, image_label_file)
                        selected_images_counter += 1 
                        selected_labels_counter += 1
                else:
                    print(f'No orientation value for image {original_image}')

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Found orientations tags: {found_orientation_counter} from {len(all_images)} images and from {len(all_annotations)} labels, \
which gives us {selected_images_counter} images with orientation eqaul to "0" or "1", \
and {selected_images_counter} labels, \
that are copied into {selected_images} directory.')
