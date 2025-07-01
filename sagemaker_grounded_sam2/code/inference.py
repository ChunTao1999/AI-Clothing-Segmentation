import os
import json
import torch
import torchvision.transforms as T
import numpy as np
import base64
import cv2
from io import BytesIO
from PIL import Image
from torchvision.ops import box_convert

# Import SAM2 and Grounding DINO
import sys
sys.path.append("/opt/program/Grounded-SAM-2")
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from grounding_dino.groundingdino.util.inference import load_model, load_image, predict, annotate
# from omegaconf import OmegaConf
import hydra
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Load models at startup
def model_fn(model_dir):
    print("Starting model loading...")
    print(f"Contents of model_dir: {os.listdir(model_dir)}")
    
    print("Loading SAM2 model...")
    SAM2_CHECKPOINT = os.path.join(model_dir, "sam2.1_hiera_base_plus.pt")  # sam2.1 base_plus
    SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml" # important!

    # Load SAM2
    sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
    sam2_predictor = SAM2ImagePredictor(sam2_model)
    print("SAM2 model loaded successfully")
    
    print("Loading Grounding DINO model...")
    GROUNDING_DINO_CONFIG = os.path.join(model_dir, "GroundingDINO_SwinB_cfg.py")
    GROUNDING_DINO_CHECKPOINT = os.path.join(model_dir, "groundingdino_swinb_cogcoor.pth")  # Fixed checkpoint filename
    
    # Load Grounding DINO
    grounding_model = load_model(
        model_config_path=GROUNDING_DINO_CONFIG,
        model_checkpoint_path=GROUNDING_DINO_CHECKPOINT,
        device=DEVICE
    )
    print("Grounding DINO model loaded successfully")
    
    return {"sam2_predictor": sam2_predictor, "grounding_model": grounding_model}


# Process input
def input_fn(request_body, request_content_type):
    if request_content_type == 'application/json':
        request = json.loads(request_body)
        
        # Get image from base64
        img_b64 = request['image']
        img_bytes = base64.b64decode(img_b64)
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        img_np = np.array(img)
        # Convert to format needed by Grounding DINO
        grounding_image = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        transform = T.Compose([T.ToTensor(),
                               T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        image_tensor = transform(grounding_image).to(DEVICE)
        
        # Get text prompt (use your fashion text prompt as default)
        text_prompt = request.get('text_prompt', "t-shirt, polo shirt, shirt, blouse, sweater, jacket, coat, hat, skirt, pants, shorts, accessories.")
        box_threshold = request.get('box_threshold', 0.35)
        text_threshold = request.get('text_threshold', 0.25)
        
        return {
            'image': img_np,
            'image_tensor': image_tensor,  # Use tensor for Grounding DINO
            'text_prompt': text_prompt,
            'box_threshold': box_threshold, 
            'text_threshold': text_threshold
        }
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


# Inference
def predict_fn(input_data, model):
    sam2_predictor = model["sam2_predictor"]
    grounding_model = model["grounding_model"]
    
    # Extract inputs
    image = input_data['image']
    image_tensor = input_data['image_tensor']  # Use tensor for Grounding DINO
    text_prompt = input_data['text_prompt']
    box_threshold = input_data['box_threshold']
    text_threshold = input_data['text_threshold']
    
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float32):
        # Prepare image for SAM2
        sam2_predictor.set_image(image)
        # Object detection with Grounding DINO
        boxes, confidences, labels = predict(
            model=grounding_model,
            image=image_tensor, # use tensor
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
    
    results = {"detections": []}
    
    if len(boxes) > 0:
        # Convert to proper format for SAM2
        h, w, _ = image.shape
        boxes = boxes * torch.Tensor([w, h, w, h])
        input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()
        input_boxes_tensor = torch.tensor(input_boxes, dtype=torch.float32).to(DEVICE)
        
        # Segment objects using SAM2
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float32):
            masks, scores, logits = sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes_tensor,
                multimask_output=False,
            )
        
        # Format masks correctly
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        
        # Convert to serializable format
        for i in range(len(boxes)):
            # Convert mask to compressed base64
            mask_bytes = np.packbits(masks[i].astype(bool))
            mask_b64 = base64.b64encode(mask_bytes).decode('utf-8')
            
            results["detections"].append({
                "box": input_boxes[i].tolist(),
                "label": labels[i],
                "confidence": confidences[i].item(),
                "mask": {
                    "counts": mask_b64,
                    "size": list(masks[i].shape)
                }
            })
    
    return results


# Format output
def output_fn(prediction, response_content_type):
    if response_content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {response_content_type}")