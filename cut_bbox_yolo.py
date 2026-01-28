# cutting bounding boxes from images
# Bounding boxes are in YOLO v5 Pytorch format
import cv2
import os
import argparse

# create new image name for cropped image
# there can be more bounding boxes hence
# more than one image can be created
# they need distinctive names
# original_image_without_extension_prefix.jpg
def create_cropped_image_name(original_image, prefix):
    image_name, extension = os.path.splitext(original_image)
    new_name = image_name + "_v" + str(prefix) + extension
    return new_name

# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# save already cropped image
def save_image(original_image, cropped_image):
    #print(original_image)
    # new cropped image name
    newFilename = f"{original_image}"
    destinationPath = cropped_images + "/" + newFilename
    cv2.imwrite(destinationPath, cropped_image)
    cv2.waitKey(0)

# crop image according to the bounding box created externally, written in annotation
# simple case, bboxes are parallel to the image
def crop_image(original_image, bbox):
    # base, original image downloaded from cvat (horizontal)
    base_image = cv2.imread(root_images + original_image)  # 20220208_204417.jpg [2805.76, 2144.86, 198.84, 384.74]
    # rotating image as labels are matching images that are horizontal (-90 degrees, counterclockwise)
    image = base_image #cv2.rotate(base_image, cv2.ROTATE_90_COUNTERCLOCKWISE) no need to rotate
    #  bbox[xmin, ymin, xmax, ymax] -> #[y1:y2, x1:x2]

    print(image.shape)  # (3024, 4032, 3) height, width, depth
    #cv2.imshow("Original", image)
    xmin, ymin, xmax, ymax = bbox
    #  bbox[xmin, ymin, xmax, ymax] -> #[y1:y2, x1:x2]
    #      image[startY:endY, startX:endX]
    cropped_image_temp = image[int(ymin):int(ymax), int(xmin):int(xmax)]
    #cv2.imshow("Cropped", cropped_image_temp)
    return cropped_image_temp


# Convert Yolo bb to Pascal_voc bb
def yolo_to_pascal_voc(x_center, y_center, w, h,  image_w, image_h):
    w = w * image_w
    h = h * image_h
    x1 = ((2 * x_center * image_w) - w)/2
    y1 = ((2 * y_center * image_h) - h)/2
    x2 = x1 + w
    y2 = y1 + h
    bbox = [x1, y1, x2, y2]
    return bbox

# find bounding box corresponding to the image id
# there might be the cases where two bounding boxes are found
# at the beginning we are going to cut external bbox (bigger one)
# The Pascal Vox bounding box format is:
#coordinates are represented as [xmin, ymin, xmax, ymax]
#where they correspond to (x, y) coordinates of top-left and bottom-right positions of an object.

# returns height (rows) and width (columns)
# in that order
# based on image id
def get_image_shape(original_image):
    base_image = cv2.imread(root_images + original_image)
    height, width, depth = base_image.shape #image ...e5.jpg height = 640, width = 853
    return height, width

# <object-class> - integer number of object from 0 to (classes-1)
# <x> <y> <width> <height> - float values relative to width and height of image,
# it can be equal from (0.0 to 1.0]
# for example: <x> = <absolute_x> / <image_width> or <height> = <absolute_height> / <image_height>
# atention: <x> <y> - are center of rectangle (are not top-left corner)
def find_bboxes(original_image, image_id):
    filename = image_id + '.txt'
    fullname = os.path.join(root_annots, filename)
    height, width = get_image_shape(original_image)
    boxes = list()
    with open(fullname, 'rt') as fd:
        for text_line in fd:
            splited = text_line.split()
            try:
                x_center = float(splited[1])
                y_center = float(splited[2])
                w = float(splited[3])
                h = float(splited[4])
                xmin, ymin, xmax, ymax = yolo_to_pascal_voc(x_center, y_center, w, h, width, height)
                coors = [xmin, ymin, xmax, ymax]
                boxes.append(coors)
            except:
                print("File is in incorrect format! (Probably not output from YOLOv5)")
    fd.close()
    return boxes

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

# path to annotations
root_annots = root_dataset + "labels/"

# create cropped_images folder
cropped_images = root_dataset + "cropped_images"
if not os.path.exists(cropped_images):
    os.makedirs(cropped_images)

all_images = os.listdir(root_images)
print(f"Total images: {len(all_images)}")

annotations = os.listdir(root_annots)
print(f"Total annotation : {len(annotations)}")

# counter for correctly recognized images
counter = 0
null_images_counter = 0

for original_image in all_images:
    try:
        image_id = find_image_id(original_image)
        bboxes = find_bboxes(original_image, image_id)
        prefix = 0
        if len(bboxes) > 0:
            for bbox in bboxes:
                counter += 1
                prefix += 1
                cropped_image = crop_image(original_image, bbox)
                cropped_image_name = create_cropped_image_name(original_image, prefix)
                save_image(cropped_image_name, cropped_image)
        else:
            null_images_counter += 1
            print(f"Label for file {original_image} not found!!!")

    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Correctly cropped images: {counter} from {len(all_images)} images and from {len(annotations)} labels, which gives us {null_images_counter} images marked as null')