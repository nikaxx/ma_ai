import cv2
import os
from PIL import Image, ExifTags

# returns height (rows) and width (columns)
# in that order
# based on image id
# library used Pillow
def get_image_shape_pillow(original_image):
    base_image = Image.open(original_image)
    width, height = base_image.size #image ...e5.jpg height = 640, width = 853
    return height, width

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

#function to validate bounding box
# if bounding box is equal to x1, x2, y1, y2 = 0, 0, 0, 0
# funtion returned 0 as bounding box area
# bounding box in notation
# xmin, ymin, xmax, ymax
def validate_bbox(bbox):
    bbox_area = 0
    xmin, ymin, xmax, ymax = bbox
    bbox_height = xmax - xmin
    bbox_width = ymax -ymin
    if bbox_height > 0 and bbox_width > 0:
        bbox_area = bbox_width * bbox_height
    return bbox_area



# create new image name for cropped image
# there can be more bounding boxes hence
# more than one image can be created
# they need distinctive names
# original_image_without_extension_prefix.jpg
def create_cropped_image_name(original_image, prefix):
    image_name, extension = os.path.splitext(original_image)
    new_name = image_name + "_v" + str(prefix) + extension
    return new_name

# save already cropped image
def save_image(original_image, cropped_image):
    #print(original_image)
    # new cropped image name
    newFilename = f"{original_image}"
    destinationPath = cropped_images + "/" + newFilename
    cv2.imwrite(destinationPath, cropped_image)
    cv2.waitKey(0)

# find image id
def find_image_id(original_image):
    image_name = os.path.splitext(original_image)[0]
    return image_name

# <object-class> - integer number of object from 0 to (classes-1)
# <x> <y> <width> <height> - float values relative to width and height of image,
# it can be equal from (0.0 to 1.0]
# for example: <x> = <absolute_x> / <image_width> or <height> = <absolute_height> / <image_height>
# atention: <x> <y> - are center of rectangle (are not top-left corner)
def find_bboxes(original_image_file, image_label_file):
    height, width = get_image_shape(original_image_file)
    boxes = list()
    with open(image_label_file, 'rt') as fd:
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

# returns height (rows) and width (columns)
# in that order
# based on image id
def get_image_shape(original_image):
    base_image = cv2.imread(original_image)
    height, width, depth = base_image.shape #image ...e5.jpg height = 640, width = 853
    return height, width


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

# cutting bboxes from yolov5 notation
# to check if they are drawn correclty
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


# crop image according to the bounding box created externally, written in annotation yolov5
# boxes are parallel to the image
def crop_image(original_image_file, bbox):
    # base, original image downloaded from server
    base_image = cv2.imread(original_image_file)  
    #base_image_name = os.path.basename(original_image_file)
    # rotating image as labels are matching images that are horizontal (-90 degrees, counterclockwise)
    #image = base_image #cv2.rotate(base_image, cv2.ROTATE_90_COUNTERCLOCKWISE) no need to rotate
    #  bbox[xmin, ymin, xmax, ymax] -> #[y1:y2, x1:x2]
    #image_height, image_width = get_image_shape(original_image_file)
    #print(f'Img name: {base_image_name}, {base_image.shape}, image height: {image_height}, image width: {image_width}')  # (3024, 4032, 3) height, width, depth
    #pillow_image_height, pillow_image_width = get_image_shape_pillow(original_image_file)
    #print(f'Img name: {base_image_name}, {base_image.shape}, Pillow image height: {pillow_image_height}, Pillow image width: {pillow_image_width}')  # (3024, 4032, 3) height, width, depth

    # base_image = cv2.imread(original_image_file)  
    # #base_image_name = os.path.basename(original_image_file)
    # #  bbox[xmin, ymin, xmax, ymax] -> #[y1:y2, x1:x2]
    # image_height, image_width = get_image_shape(original_image_file)
    # print(f'Img name: {original_image_file}, {base_image.shape}, image height: {image_height}, image width: {image_width}')  # (3024, 4032, 3) height, width, depth
    # pillow_image_height, pillow_image_width = get_image_shape_pillow(original_image_file)
    # print(f'Img name: {original_image_file}, {base_image.shape}, Pillow image height: {pillow_image_height}, Pillow image width: {pillow_image_width}')  # (3024, 4032, 3) height, width, depth


    # try:
    #     pil_img = Image.open(original_image_file)
    #     #print(pil_img.size)  # (300, 100)
    #     pil_img.show()

    #     cv2.imshow('cv_img', base_image)
    #     cv2.waitKey()
    #     cv2.destroyAllWindows()
    # except Exception as e:
    #     print(f'Unable to show file: {original_image}!')
    #     print(f'Exception: {e}!')
  



    #cv2.imshow("Original", base_image)
    #cv2.waitKey(0) 

    xmin, ymin, xmax, ymax = bbox
    #  bbox[xmin, ymin, xmax, ymax] -> #[y1:y2, x1:x2]
    #      image[startY:endY, startX:endX]
    cropped_image_temp = base_image[int(ymin):int(ymax), int(xmin):int(xmax)]
    #cv2.imshow("Cropped", cropped_image_temp)
    #cv2.destroyAllWindows()
    return cropped_image_temp

# path to dataset
#root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/goldQ_2023_v2/ma/"
#root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/challenge_23v0.1-rc_baseline_full/private_test/"
root_dataset = "/home/monika/datasets_not_sync/datasets_for_manipulations/temp/"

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

all_annotations = os.listdir(root_annots)
print(f"Total annotations : {len(all_annotations)}")

# counter for correctly recognized images
correctly_cropped_counter = 0
null_images_counter = 0
incorrectly_labeled_counter = 0
found_orientation_counter = 0

# iterate over files in
# that directory
for original_image in all_images:
    try:
        original_image_file = os.path.join(root_images, original_image)
        # checking if it is a file
        if os.path.isfile(original_image_file):
            # find correcponding label file
            image_id = find_image_id(original_image)
            image_label_file = find_image_label(image_id)
            if os.path.isfile(image_label_file):
                bboxes = find_bboxes(original_image_file, image_label_file)
                prefix = 0
            # check if there are bounding boxes    
            if len(bboxes) > 0:
                for bbox in bboxes:
                    #validation of the bouding boxes, check if boubding boxes are not 0, 0, 0, 0
                    bbox_area = validate_bbox(bbox)
                    if bbox_area > 0:
                        correctly_cropped_counter += 1
                        prefix += 1

                        image_exif_orientation = find_image_exif_orientation(original_image_file)
                        #check if orientation is equal to 0 or to 1
                        if image_exif_orientation is not None:   
                            if image_exif_orientation < 2:
                                found_orientation_counter += 1

                        cropped_image = crop_image(original_image_file, bbox)
                        cropped_image_name = create_cropped_image_name(original_image, prefix)
                        save_image(cropped_image_name, cropped_image)
                    else:
                        incorrectly_labeled_counter += 1
                        print(f"Invalid bounding box with area equal to zero!")
            else:
                null_images_counter += 1
                print(f"Label for file {original_image} not found!!!")


    except Exception as e:
        print(f'Unable to process file: {original_image}!')
        print(f'Exception: {e}!')

print(f'Correctly cropped images: {correctly_cropped_counter} from {len(all_images)} images and from {len(all_annotations)} labels, \
which gives us {null_images_counter} images marked as null and {incorrectly_labeled_counter} incorrect labeled images with empty bounding boxes.')
print(found_orientation_counter) # 1197 with different rotation than 0 or 1

# fName,width,height,x_tl,y_tl,x_br,y_br,xc,yc,bbox_w,bbox_h,target
# 88d107de-d1d4-4e0b-8882-f272870d6139.jpeg,1024,2215,329,963,544,1370,0.42627,0.526637,0.209961,0.183747,japonicus-koreicus
