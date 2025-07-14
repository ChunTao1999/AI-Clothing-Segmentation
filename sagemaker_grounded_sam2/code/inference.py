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
        
        # Store original size for scaling back later
        original_width, original_height = img.size
        
        # RESIZE IMAGE for better performance
        max_size = 800  # Standard size for object detection
        width, height = img.size
        print(f"Original image size: {width}x{height}")
        
        # Calculate scale to maintain aspect ratio
        scale = min(max_size / width, max_size / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        resized_img = img.resize((new_width, new_height), Image.BILINEAR)
        print(f"Resized image to: {new_width}x{new_height}")
        
        # Convert to numpy for processing
        img_np = np.array(resized_img)
        
        # Convert to format needed by Grounding DINO
        grounding_image = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        transform = T.Compose([T.ToTensor(),
                              T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        image_tensor = transform(grounding_image).to(DEVICE)
        
        # Get text prompt (use your fashion text prompt as default)
        text_prompt = request.get('text_prompt', "t-shirt. polo shirt. shirt. blouse. sweater. jacket. coat. hat. skirt. pants. shorts.")
        box_threshold = request.get('box_threshold', 0.18) # 0.35
        text_threshold = request.get('text_threshold', 0.15) # 0.25
        
        return {
            'image': img_np,
            'image_tensor': image_tensor,
            'text_prompt': text_prompt,
            'box_threshold': box_threshold, 
            'text_threshold': text_threshold,
            'original_size': (original_width, original_height),
            'resized_size': (new_width, new_height)
        }
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


# Inference
def predict_fn(input_data, model):
    sam2_predictor = model["sam2_predictor"]
    grounding_model = model["grounding_model"]
    
    # Extract inputs
    image = input_data['image']
    image_tensor = input_data['image_tensor']
    text_prompt = input_data['text_prompt']
    box_threshold = input_data['box_threshold']
    text_threshold = input_data['text_threshold']
    original_size = input_data['original_size']
    resized_size = input_data['resized_size']
    
    # Debug image tensor
    print(f"Image tensor shape: {image_tensor.shape}")
    print(f"Image tensor device: {image_tensor.device}")
    print(f"Image tensor range: {image_tensor.min().item()}-{image_tensor.max().item()}")
    
    # Ensure model is in eval mode
    grounding_model.eval()
    
    results = {"detections": []}
    
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float32):
            # Prepare image for SAM2
            sam2_predictor.set_image(image)
            
            # Object detection with Grounding DINO
            boxes, confidences, labels = predict(
                model=grounding_model,
                image=image_tensor,
                caption=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
            )
        
        # Debug detection results
        print(f"Found {len(boxes)} boxes with text prompt: {text_prompt}")
        if len(boxes) > 0:
            print(f"Boxes shape: {boxes.shape}")
            print(f"Labels: {labels}")
            print(f"Confidences: {confidences}")
        
        if len(boxes) > 0:
            # Convert to proper format for SAM2
            h, w, _ = image.shape
            boxes = boxes * torch.Tensor([w, h, w, h])
            input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()
            input_boxes_tensor = torch.tensor(input_boxes, dtype=torch.float32).to(DEVICE)
            
            # Calculate scaling factors to restore to original image size
            orig_w, orig_h = original_size
            resize_w, resize_h = resized_size
            scale_w = orig_w / resize_w
            scale_h = orig_h / resize_h
            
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
                
                # Scale boxes back to original image size
                orig_box = [
                    input_boxes[i][0] * scale_w,  # x1
                    input_boxes[i][1] * scale_h,  # y1
                    input_boxes[i][2] * scale_w,  # x2
                    input_boxes[i][3] * scale_h   # y2
                ]
                
                results["detections"].append({
                    "box": orig_box,
                    "label": labels[i],
                    "confidence": confidences[i].item(),
                    "mask": {
                        "counts": mask_b64,
                        "size": list(masks[i].shape)
                    }
                })
                
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        # Return empty results rather than failing completely
        results["error"] = str(e)
    
    return results


# Format output
def output_fn(prediction, response_content_type):
    if response_content_type == 'application/json':
        # Convert NumPy types to native Python types for JSON serialization
        if "detections" in prediction:
            for i in range(len(prediction["detections"])):
                # Convert box coordinates to native Python floats
                if "box" in prediction["detections"][i]:
                    prediction["detections"][i]["box"] = [
                        float(x) for x in prediction["detections"][i]["box"]
                    ]
                    
                # Ensure mask size is native Python integers
                if "mask" in prediction["detections"][i] and "size" in prediction["detections"][i]["mask"]:
                    prediction["detections"][i]["mask"]["size"] = [
                        int(x) for x in prediction["detections"][i]["mask"]["size"]
                    ]
        
        # Use custom encoder for any remaining NumPy types
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super(NumpyEncoder, self).default(obj)
                
        return json.dumps(prediction, cls=NumpyEncoder)
    else:
        raise ValueError(f"Unsupported content type: {response_content_type}")