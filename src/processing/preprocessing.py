import cv2
import numpy as np
from math import sqrt
from PIL import Image
from io import BytesIO
import base64
from processing.image_config import image_settings

def crop_and_get_boxes(image, offset = 0):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    except:
        gray = image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Find contours in the binary image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Sort contours by area in descending order
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    # Extract the largest contour (page)
    if len(contours) == 0:
        return image, (0,0)
    min_x = 10000000
    max_x = 0
    min_y = 10000000
    max_y = 0
    max_area = cv2.contourArea(contours[0])
    main_contour = [cnt  for cnt in contours if cv2.contourArea(cnt) > max_area*0.80]
    for cnt in main_contour:
        page_contour = cnt
        epsilon = 0.05 * cv2.arcLength(page_contour, True)
        page_contour = cv2.approxPolyDP(page_contour, epsilon, True)
        # Calculate the minimum and maximum x and y coordinates
        min_x = min(min(page_contour[:, :, 0].flatten())+15, min_x)
        max_x = max(max(page_contour[:, :, 0].flatten())-15, max_x)
        min_y = min(min(page_contour[:, :, 1].flatten())+15, min_y)
        max_y = max(max(page_contour[:, :, 1].flatten())-15, max_y)
    top_left = (min_x-offset, min_y-offset)
    top_right = (max_x+offset, min_y-offset)
    bottom_left = (min_x-offset, max_y+offset)
    bottom_right = (max_x+offset, max_y+offset)

    # Print the four points of the bounding box
    # Create a mask for the page contour
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [page_contour], 0, 255, -1)
    # Apply the mask to the original image
    page = cv2.bitwise_and(image, image, mask=mask)
    image = image[min_y:max_y, min_x:max_x]
    return image, (min_y, min_x)

# Reshape gère a la fois le reshape de l'image mais aussi les ratio 
# pour passer de la sortie qwen a la taille d'origine
def reshape_image(image, qwen_version="qwen25", *, patch_size=None, max_patches=None):
    img_width, img_height = image.size
    settings = image_settings(qwen_version, patch_size=patch_size, max_patches=max_patches)
    patch_size, max_patches = settings["patch_size"], settings["max_patches"]
    max_pixels = max_patches * patch_size**2
    min_pixels = min(960, max_patches) * patch_size**2
    if img_width*img_height < min_pixels:
        ratio = min_pixels / (img_width* img_height)
    elif img_width*img_height > max_pixels:
        ratio = max_pixels / (img_width* img_height)
    else:
        ratio = 1.0
    grid_w, grid_h = (max(1, int(dim * sqrt(ratio) / patch_size)) for dim in image.size)
    if grid_w * grid_h > max_patches:
        if grid_w >= grid_h:
            grid_w = max_patches // grid_h
        else:
            grid_h = max_patches // grid_w
    new_size = grid_w * patch_size, grid_h * patch_size
    image = image.resize(new_size, Image.LANCZOS)
    new_img_width, new_img_height = image.size
    if qwen_version=="qwen25":
        ratios = (new_img_width/img_width, new_img_height/img_height)
    elif qwen_version=="qwen35":
        ratios = (1000/img_width, 1000/img_height)
    return image, ratios

def cut_image(image):
    if image.size[0]>image.size[1]:
        milieu = image.size[0]/2
        image = np.array(image)
        g_image = Image.fromarray(image[:,:int(milieu*1.03),:])
        d_image = Image.fromarray(image[:,int(milieu*0.97):,:])
        images = [g_image,d_image]
        offsets = [0,int(milieu*0.97)]
    else:
        images = [image]
        offsets = [0]
    return images, offsets

def _iter_resized_crops(image, qwen_version="qwen25", *, patch_size=None, max_patches=None):
    image = image.convert('RGB')
    images, offsets = cut_image(image)
    for crop, offset in zip(images, offsets):
        resized, ratios = reshape_image(crop, qwen_version, patch_size=patch_size, max_patches=max_patches)
        yield resized, ratios, offset


def prepare_image(image, qwen_version="qwen25", *, patch_size=None, max_patches=None):
    for crop, ratios, offset in _iter_resized_crops(
        image, qwen_version, patch_size=patch_size, max_patches=max_patches,
    ):
        buffered = BytesIO()
        crop.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        yield img_str, ratios, offset


def get_inputs(image, tokenizer, PROMPT, SYSTEM, qwen_version="qwen25", *,
               enable_thinking=False, patch_size=None, max_patches=None):
    image = Image.open(BytesIO(image))
    settings = image_settings(qwen_version, patch_size=patch_size, max_patches=max_patches)
    for crop, ratios, offset in _iter_resized_crops(image, qwen_version, **settings):
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": SYSTEM},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": crop,
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        # Pass the resized lossless RGB PIL crop directly (no JPEG round-trip that
        # burns CPU and blurs ink pixels before pre_prune mask computation).
        image_inputs = [crop]
        # Appliquer le chat template
        template_options = {"enable_thinking": enable_thinking} if qwen_version == "qwen35" else {}
        text_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        # Construire l'input pour generate()
        inputs = {
            "prompt": text_prompt,
            "multi_modal_data": {
                "image": image_inputs  # Liste d'images PIL ou tensors
            }
        }
        yield inputs, ratios, offset
