#!/usr/bin/env python3

import boto3
import json
import base64
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def encode_image(image_path):
    """Encode image to base64 string"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def decode_mask(mask_data):
    """Decode mask from base64 compressed format"""
    mask_bytes = base64.b64decode(mask_data['counts'])
    mask_array = np.frombuffer(mask_bytes, dtype=np.uint8)  # <- ensure correct dtype
    mask_bits = np.unpackbits(mask_array)
    h, w = mask_data['size']
    mask = mask_bits[:h*w].reshape(h, w).astype(bool)
    return mask

def test_endpoint(endpoint_name, image_path, text_prompt="shirt, pants, shoes, watch, bracelet, necklace"):
    """Test the deployed SageMaker endpoint"""
    
    # Initialize SageMaker runtime client
    runtime = boto3.client('sagemaker-runtime')
    
    # Prepare the request
    img_b64 = encode_image(image_path)
    
    payload = {
        'image': img_b64,
        'text_prompt': text_prompt,
        'box_threshold': 0.35,
        'text_threshold': 0.25
    }
    
    print(f"Testing endpoint: {endpoint_name}")
    print(f"Text prompt: {text_prompt}")
    
    # Invoke endpoint
    try:
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps(payload)
        )
        
        # Parse response
        result = json.loads(response['Body'].read().decode())
        
        print(f"Found {len(result['detections'])} objects")
        
        # Load original image for visualization
        img = Image.open(image_path)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
        
        # Original image
        ax1.imshow(img)
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        # Draw bounding boxes on original
        for i, detection in enumerate(result['detections']):
            box = detection['box']
            label = detection['label']
            confidence = detection['confidence']
            
            # Draw bounding box
            rect = patches.Rectangle(
                (box[0], box[1]), 
                box[2] - box[0], 
                box[3] - box[1],
                linewidth=2, 
                edgecolor='red', 
                facecolor='none'
            )
            ax1.add_patch(rect)
            
            # Add label
            ax1.text(
                box[0], box[1] - 5, 
                f'{label}: {confidence:.2f}',
                color='red', 
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7)
            )
        
        # Segmentation masks
        ax2.imshow(img)
        
        # Overlay masks
        for i, detection in enumerate(result['detections']):
            mask = decode_mask(detection['mask'])
            
            # Create colored mask
            colored_mask = np.zeros((*mask.shape, 4))
            color = plt.cm.tab10(i % 10)
            colored_mask[mask] = color
            
            ax2.imshow(colored_mask, alpha=0.6)
        
        ax2.set_title('Segmentation Results')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig('inference_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return result
        
    except Exception as e:
        print(f"Error testing endpoint: {str(e)}")
        return None

if __name__ == "__main__":
    # Replace with your endpoint name and test image
    endpoint_name = "grounded-sam2-endpoint-1"  # Update this!
    # image_path = "./FullSizeRender.png"  # Update this path!
    image_path = "./wardrobe1.jpg"  # Update this path to your test image
    
    result = test_endpoint(endpoint_name, image_path, text_prompt="t-shirt. polo shirt. shirt, blouse. tunic. sweater. cardigan. jacket. vest. coat. suit jacket. blazer. dress. jumpsuit, romper. shorts. trousers, pants. jeans. overalls. skirt. leggings. socks. stockings. underwear. bra. swimsuit. scarf. tie. gloves. hat. cap. sunglasses. belt. handbag. backpack. wallet. shoes. sandals. boots. slippers. loafers. high heels. watches. jewelry. umbrella. hair accessory. other accessories. other clothing items.")
    
    if result:
        print("\nDetection Results:")
        for i, detection in enumerate(result['detections']):
            print(f"  {i+1}. {detection['label']} (confidence: {detection['confidence']:.3f})")
