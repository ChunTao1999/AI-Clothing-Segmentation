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
        'box_threshold': 0.17,
        'text_threshold': 0.15,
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
        
        # Filter detections to only those with a non-empty label
        filtered_detections = [
            d for d in result['detections'] if d.get('label') and d['label'].strip()
        ]

        # Omit items that are too small (e.g., area < x pixels)
        MIN_AREA = 500
        filtered_detections = [
            d for d in filtered_detections
            if (d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]) >= MIN_AREA
        ]

        print(f"Found {len(filtered_detections)} labeled objects (after size filter)")

        # Use filtered_detections instead of result['detections'] below
        # Load original image for visualization
        img = Image.open(image_path)
        img_array = np.array(img)
        
        # Create visualization with a fixed figure size - keep aspect ratio the same
        fig = plt.figure(figsize=(20, 10), constrained_layout=True)
        
        # Create two side-by-side subplots with equal size
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        
        # Original image
        ax1.imshow(img_array)
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        # Draw bounding boxes on original
        for i, detection in enumerate(filtered_detections):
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
        
        # NEW CODE: Create a combined segmentation image
        white_bg = np.ones_like(img_array) * 255
        segmentation_img = white_bg.copy()
        
        # Process all masks onto a single image
        for i, detection in enumerate(filtered_detections):
            # Get the mask
            mask = decode_mask(detection['mask'])
            
            # Resize mask to match the original image
            from PIL import Image as PILImage
            if mask.shape != img_array.shape[:2]:
                h, w = img_array.shape[:2]
                mask_pil = PILImage.fromarray(mask.astype(np.uint8) * 255)
                mask_pil = mask_pil.resize((w, h), PILImage.NEAREST)
                mask = np.array(mask_pil) > 127
            
            # Get color from colormap (as RGB values)
            color = plt.cm.tab10(i % 10)
            r, g, b = int(color[0]*255), int(color[1]*255), int(color[2]*255)
            
            # Apply the mask with this color
            segmentation_img[mask, 0] = r
            segmentation_img[mask, 1] = g
            segmentation_img[mask, 2] = b
        
        # Display the final segmentation image
        ax2.imshow(segmentation_img.astype(np.uint8))
        ax2.set_title('Segmentation Results')
        ax2.axis('off')
        
        # Add labels to segmentation
        for i, detection in enumerate(filtered_detections):
            box = detection['box']
            label = detection['label']
            confidence = detection['confidence']
            
            # Calculate center position for the label
            center_x = (box[0] + box[2]) / 2
            center_y = (box[1] + box[3]) / 2
            
            # Add label with better visibility
            ax2.text(
                center_x, center_y,
                f'{label}: {confidence:.2f}',
                color='black',
                fontsize=12,
                weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9),
                ha='center',
                va='center'
            )
        
        # Save the result
        plt.savefig('inference_results.png', dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.show()
        
        return result
        
    except Exception as e:
        print(f"Error testing endpoint: {str(e)}")
        return None

if __name__ == "__main__":
    # Replace with your endpoint name and test image
    endpoint_name = "grounded-sam2-endpoint-1"  # Update this!
    # image_path = "./FullSizeRender.png"  # Update this path!
    image_path = "./resized.png"  # Update this path to your test image

    result = test_endpoint(endpoint_name, image_path, text_prompt="t-shirt . polo shirt . shirt . blouse . tunic . sweater . cardigan . jacket . vest . coat . suit jacket . blazer . dress . jumpsuit, romper . shorts . trousers, pants . jeans . overalls . skirt . leggings . socks . stockings . underwear . bra . swimsuit . scarf . tie . gloves . hat . cap . sunglasses . belt . handbag . backpack . wallet . shoes . sandals . boots . slippers . loafers . high heels . watches . jewelry . umbrella . hair accessory . other accessories . other clothing items .")

    if result:
        print("\nDetection Results:")
        for i, detection in enumerate(result['detections']):
            print(f"  {i+1}. {detection['label']} (confidence: {detection['confidence']:.3f})")
