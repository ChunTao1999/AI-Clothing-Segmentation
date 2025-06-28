# !pip install opencv-python-headless
import os
import logging
import sys
import boto3
import json
from typing import List, Dict
import numpy as np
import cv2
import colorsys
from typing import Optional, Union
from pathlib import Path
import base64
import zlib
import matplotlib.pyplot as plt
import time
from datetime import datetime
from IPython.display import Image, display

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)
class StreamParser:
    """
    Parses streaming JSON responses with nested structure support.
    Maintains a buffer (max 10MB) and accumulates valid JSON dictionaries.
    """
    def __init__(self, max_size: int = 10 * 1024 * 1024):
        self.buffer = bytearray()
        self.parsed_responses: List[Dict] = []
        self.max_size = max_size
        self.decoder = json.JSONDecoder()

    def write(self, event: dict) -> None:
        """Processes streaming event and extracts JSON objects."""
        try:
            if payload := event.get("PayloadPart", {}).get("Bytes"):
                self.buffer.extend(payload)
                self._process_buffer()
        except Exception as e:
            logger.error(f"Processing error: {e}")

    def _process_buffer(self) -> None:
        """Extracts and parses complete JSON objects from buffer."""
        if len(self.buffer) > self.max_size:
            logger.warning("Buffer exceeded max size, clearing")
            self.buffer.clear()
            return

        try:
            index = 0
            buffer_str = self.buffer.decode('utf-8')
            buffer_len = len(buffer_str)
            complete_objects = 0
            incomplete_objects = 0

            while index < buffer_len:
                try:
                    # Look for start of JSON object
                    while index < buffer_len and buffer_str[index] not in '{[':
                        index += 1
                    
                    if index >= buffer_len:
                        break

                    # Try to parse JSON object
                    try:
                        result, end = self.decoder.raw_decode(buffer_str[index:])
                        if isinstance(result, dict):                            
                            self.parsed_responses.append(result)
                            complete_objects += 1
                        index += end
                    except json.JSONDecodeError as e:
                        # Check if we might have an incomplete object
                        if buffer_str[index] == '{' and buffer_str[-1] != '}':
                            incomplete_objects += 1
                            break
                        index += 1

                except Exception as e:
                    logger.error(f"Error processing buffer at position {index}: {e}")
                    index += 1

            # Remove processed data if we found complete objects
            if complete_objects > 0:
                processed_bytes = len(buffer_str[:index].encode('utf-8'))
                del self.buffer[:processed_bytes]

        except UnicodeDecodeError as e:
            logger.warning(f"Unicode decode error: {e}. Buffer might contain incomplete UTF-8 sequences.")

    def get_responses(self) -> List[Dict]:
        """Returns accumulated parsed JSON responses."""
        return self.parsed_responses
def encode_image(image_path):
    """Encode image to base64."""
    try:
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
            logger.debug(f"Successfully encoded image: {image_path}")
            return encoded
    except Exception as e:
        logger.error(f"Failed to encode image {image_path}: {str(e)}")
        raise

def get_random_colors(n):
    """Generate n distinct colors."""
    colors = []
    for i in range(n):
        # Use golden ratio to generate well-distributed hues
        hue = (i * 0.618033988749895) % 1
        # Use fixed saturation and value for visibility
        saturation = 0.7
        value = 0.95
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        # Add alpha
        rgba = list(rgb) + [0.6]
        colors.append(rgba)
    return colors

def decompress_mask(mask_data: Union[Dict, np.ndarray]) -> Optional[np.ndarray]:
    """Decompress mask from zlib+base64 format."""
    try:
        if isinstance(mask_data, np.ndarray):
            return mask_data.astype(bool)
            
        if isinstance(mask_data, dict):
            if "compression" in mask_data and mask_data["compression"] == "zlib_base64":
                counts = mask_data.get("counts")
                shape = mask_data.get("shape")
                dtype = mask_data.get("dtype")
                
                if not all([counts, shape, dtype]):
                    logger.warning(f"Missing required mask data fields: counts={bool(counts)}, shape={bool(shape)}, dtype={bool(dtype)}")
                    return None
                    
                try:
                    compressed = base64.b64decode(counts)
                    decompressed = zlib.decompress(compressed)
                    array = np.frombuffer(decompressed, dtype=np.dtype(dtype))
                    
                    # Reshape array to target shape and convert to boolean
                    mask = array.reshape(shape) > 0.0
                    
                    return mask
                except Exception as e:
                    logger.error(f"Failed to decompress mask: {e}")
                    logger.error(f"Mask data: counts_len={len(counts) if counts else 'None'}, shape={shape}, dtype={dtype}")
                    return None
            else:
                logger.warning(f"Mask data is not in compressed format: {mask_data.keys()}")
                return None
        else:
            logger.warning(f"Invalid mask data type: {type(mask_data)}")
            return None
    except Exception as e:
        logger.error(f"Mask decompression failed: {e}")
        return None
        
def load_image(image_path: str) -> np.ndarray:
    """Load and convert image to RGB."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def draw_mask(image: np.ndarray, mask: np.ndarray, color: List[float]) -> np.ndarray:
    """Draw a single mask on the image."""
    result = image.copy()
    if mask is not None:
        # Blend mask
        overlay = np.zeros_like(result, dtype=np.float32)
        overlay[mask] = [c * 255 for c in color[:3]]
        result = cv2.addWeighted(result, 1.0, overlay.astype(np.uint8), 0.5, 0)
        
        # Draw contours
        contours = cv2.findContours(mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(result, contours, -1, (255,255,255), 2)
    return result

def draw_prompts(image: np.ndarray, prompts: List[Dict]) -> np.ndarray:
    """Draw prompts on the image."""
    result = image.copy()
    if prompts:
        for p in prompts:
            if p["type"] == "point":
                cv2.drawMarker(result, tuple(map(int, p["coordinates"])),
                    (0,255,0) if p.get("label",1) == 1 else (0,0,255),
                    cv2.MARKER_STAR, 20, 2)
            elif p["type"] == "box":
                cv2.rectangle(result, tuple(map(int, p["coordinates"][:2])),
                    tuple(map(int, p["coordinates"][2:])), (0,255,0), 2)
    return result

def show_predictions(image_path: str, results: List[Dict], prompts: List[Dict] = None, output_dir: str = None):
    """Show prediction results in the notebook and optionally save to disk."""
    vis_start_time = datetime.now()
    
    image = load_image(image_path)
    
    # Create output directory if needed
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    def save_and_show(fig, title, filename=None):
        """Helper to save and display a figure."""
        if output_dir and filename:
            fig.savefig(os.path.join(output_dir, filename), 
                       bbox_inches='tight', pad_inches=0.1, dpi=150)
        plt.show()
        plt.close(fig)

    # Show input image with prompts
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(draw_prompts(image, prompts))
    plt.title("Input Image with Prompts")
    plt.axis('off')
    save_and_show(fig, "Input Image with Prompts", "input_with_prompts.png")
    
    if not results:
        return
        
    # Show individual masks
    colors = get_random_colors(len(results))
    for idx, (mask_data, color) in enumerate(zip(results, colors)):
        fig = plt.figure(figsize=(10, 10))
        mask = decompress_mask(mask_data["segmentation"])
        result = draw_mask(image, mask, color)
        result = draw_prompts(result, prompts)
        
        title = f"Mask {idx}\n"
        title += f"Area: {mask_data.get('area', 'N/A')}\n"
        title += f"IoU: {mask_data.get('predicted_iou', 'N/A'):.3f}\n"
        title += f"Stability: {mask_data.get('stability_score', 'N/A'):.3f}"
        plt.title(title)
        plt.imshow(result)
        plt.axis('off')
        save_and_show(fig, title, f"mask_{idx}.png")
    
    # Show combined visualization
    fig = plt.figure(figsize=(10, 10))
    result = image.copy()
    for mask_data, color in zip(results, colors):
        mask = decompress_mask(mask_data["segmentation"])
        result = draw_mask(result, mask, color)
    result = draw_prompts(result, prompts)
    plt.title("All Masks")
    plt.imshow(result)
    plt.axis('off')
    save_and_show(fig, "All Masks", "all_masks.png")
    
    vis_duration = (datetime.now() - vis_start_time).total_seconds()
    logger.info(f"Visualization completed in {vis_duration:.2f} seconds")
def send_and_check_request(runtime_client, endpoint_name, request, session_id=None):
    """Send request to endpoint and check response."""
    request_type = request.get("type", "unknown")
    logger.info(f"Sending {request_type} request to endpoint {endpoint_name}")
    try:
        session_id, response = _handle_request(runtime_client, endpoint_name, request, session_id)
        return response, session_id
    except Exception as e:
        _handle_error(e, request, request_type, session_id)
        raise

def _handle_request(runtime_client, endpoint_name, request, session_id):
    request_type = request.get("type", "unknown")
    
    if request_type == "start_session":
        session_id = "NEW_SESSION"
    elif request_type == "add_points" and "clear_old_points" not in request:
        request["clear_old_points"] = False

    if request_type in ["start_session", "end_session"]:
        return _handle_non_streaming_request(runtime_client, endpoint_name, request, session_id)
    else:
        return _handle_streaming_request(runtime_client, endpoint_name, request, session_id)

def _handle_streaming_request(runtime_client, endpoint_name, request, session_id):
    response = runtime_client.invoke_endpoint_with_response_stream(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Body=json.dumps(request),
        SessionId=session_id,
        Accept="application/jsonlines"
    )
    
    parser = StreamParser()
    for event in response['Body']:
        parser.write(event)
    
    parsed_responses = parser.get_responses()
    logger.info(f"Total responses received: {len(parsed_responses)}")
    
    headers = response['ResponseMetadata']['HTTPHeaders']
    session_id = _get_session_id(headers, request.get("type"), session_id)
    
    return session_id, parsed_responses

def _handle_non_streaming_request(runtime_client, endpoint_name, request, session_id):
    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Body=json.dumps(request),
        SessionId=session_id
    )
    
    response_body = json.loads(response['Body'].read())
    headers = response['ResponseMetadata']['HTTPHeaders']
    logger.info(f"Response headers: {headers}")
    
    session_id = _get_session_id(headers, request.get("type"), session_id)
    
    return session_id, response_body

def _get_session_id(headers, request_type, current_session_id):
    if request_type == "start_session":
        session_id = headers.get('x-amzn-sagemaker-new-session-id', '')
        if session_id and '; Expires=' in session_id:
            session_id, expiry = session_id.split('; Expires=')
            logger.info(f"New session created: {session_id} (expires: {expiry})")
    else:
        session_id = headers.get('x-amzn-sagemaker-session-id', current_session_id)
        if headers.get('x-amzn-sagemaker-closed-session-id'):
            logger.info(f"Session closed: {session_id}")
    
    if not session_id and request_type == "start_session":
        raise RuntimeError("No session ID returned for new session request")
    
    return session_id

def _handle_error(error, request, request_type, session_id):
    logger.error(f"Request failed: {str(error)}")
    logger.error(f"Request details: type={request_type}, session_id={session_id}")
class ImagePredictorTests:
    """Test suite for image predictor."""
    
    def __init__(self, runtime_client, endpoint_name, image_path="truck.jpg"):
        self.runtime_client = runtime_client
        self.endpoint_name = endpoint_name
        self.image_path = image_path

    def _start_session(self):
        """Start a new session and return session ID."""
        start_request = {
            "type": "start_session",
            "input_type": "image",
            "path": encode_image(self.image_path)
        }
        response_body, session_id = send_and_check_request(
            self.runtime_client, self.endpoint_name, start_request
        )
        return session_id

    def _end_session(self, session_id):
        """End the session."""
        close_request = {
            "type": "close_session",
            "session_id": session_id
        }
        send_and_check_request(
            self.runtime_client, self.endpoint_name, close_request, session_id
        )

    def _predict_and_visualize(self, session_id, prompts, test_type: str, multimask_output=True):
        """Predict masks and save visualization."""
        # Time prediction
        pred_start_time = datetime.now()
        
        # Predict masks
        predict_request = {
            "type": "predict",
            "session_id": session_id,
            "multimask_output": multimask_output,
            "return_logits": True
        }
        
        response_body, _ = send_and_check_request(
            self.runtime_client, self.endpoint_name, predict_request, session_id
        )
        
        pred_duration = (datetime.now() - pred_start_time).total_seconds()
        logger.info(f"Prediction completed in {pred_duration:.2f} seconds")
        
        # Show and save predictions
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("outputs", "image_predictor", f"{test_type}_{timestamp}")
        show_predictions(self.image_path, response_body, prompts, output_dir)
        
    def _add_points(self, session_id, points, clear_old_points=True):
        """Add points to the image."""
        request = {
            "type": "add_points",
            "session_id": session_id,
            "points": [p["coordinates"] for p in points],
            "labels": [p["label"] for p in points],
            "clear_old_points": clear_old_points
        }
        response_body, _ = send_and_check_request(
            self.runtime_client, self.endpoint_name, request, session_id
        )

    def _add_box(self, session_id, box_prompt, clear_old_boxes=True):
        """Add box to the image."""
        request = {
            "type": "add_box",
            "session_id": session_id,
            "box": box_prompt["coordinates"],
            "clear_old_boxes": clear_old_boxes
        }
        response_body, _ = send_and_check_request(
            self.runtime_client, self.endpoint_name, request, session_id
        )
s3 = boto3.client('s3')
region = boto3.Session().region_name
s3_bucket = f"jumpstart-cache-prod-{region}"
key_prefix = "inference-notebook-assets"

def download_from_s3(key_filenames):
    for key_filename in key_filenames:
        s3.download_file(s3_bucket, f"{key_prefix}/{key_filename}", key_filename)

truck_jpg = "truck.jpg"

#Download images and label-mapping file.
download_from_s3(key_filenames=[truck_jpg])

display(Image(filename=truck_jpg))
os.makedirs("outputs/image_predictor", exist_ok=True)
runtime_client = boto3.client('sagemaker-runtime')
endpoint_name = "jumpstart-dft-meta-vs-sam-2-1-hiera-20250615-003005"
img_tests = ImagePredictorTests(runtime_client, endpoint_name, image_path="wardrobe1.jpg")
"""Test single point prompt."""
logger.info("\n=== Testing Single Point Prompt ===")

try:
    test_start_time = datetime.now()
    
    # Start session
    session_id = img_tests._start_session()
    
    # Add single point
    point_prompt = {
        "type": "point",
        "coordinates": [500, 375],
        "label": 1
    }
    img_tests._add_points(session_id, [point_prompt])
    
    # Predict and visualize
    img_tests._predict_and_visualize(session_id, [point_prompt], "single_point")
    
    # End session
    img_tests._end_session(session_id)
    
    test_duration = (datetime.now() - test_start_time).total_seconds()
    logger.info(f"Single point test completed successfully in {test_duration:.2f} seconds")
    
except Exception as e:
    logger.error(f"Single point test failed: {str(e)}")
    raise
"""Test multiple point prompts."""
logger.info("\n=== Testing Multiple Point Prompts ===")

try:
    test_start_time = datetime.now()
    
    # Start session
    session_id = img_tests._start_session()
    
    # Add multiple points
    points = [
        {"type": "point", "coordinates": [500, 375], "label": 1},
        {"type": "point", "coordinates": [1125, 625], "label": 1}
    ]
    img_tests._add_points(session_id, points)
    
    # Predict and visualize
    img_tests._predict_and_visualize(session_id, points, "multi_point", multimask_output=False)
    
    # End session
    img_tests._end_session(session_id)
    
    test_duration = (datetime.now() - test_start_time).total_seconds()
    logger.info(f"Multiple points test completed successfully in {test_duration:.2f} seconds")
    
except Exception as e:
    logger.error(f"Multiple points test failed: {str(e)}")
    raise
"""Test box prompt."""
logger.info("\n=== Testing Box Prompt ===")

try:
    test_start_time = datetime.now()
    
    # Start session
    session_id = img_tests._start_session()
    
    # Add box
    box_prompt = {
        "type": "box",
        "coordinates": [425, 600, 700, 875]
    }
    img_tests._add_box(session_id, box_prompt)
    
    # Predict and visualize
    img_tests._predict_and_visualize(session_id, [box_prompt], "box")
    
    # End session
    img_tests._end_session(session_id)
    
    test_duration = (datetime.now() - test_start_time).total_seconds()
    logger.info(f"Box test completed successfully in {test_duration:.2f} seconds")
    
except Exception as e:
    logger.error(f"Box test failed: {str(e)}")
    raise
"""Test combined box and point prompts."""
logger.info("\n=== Testing Combined Box and Point Prompts ===")

try:
    test_start_time = datetime.now()
    
    # Start session
    session_id = img_tests._start_session()
    
    # Add box
    box_prompt = {
        "type": "box",
        "coordinates": [425, 600, 700, 875]
    }
    img_tests._add_box(session_id, box_prompt)
    
    # Add point
    point_prompt = {
        "type": "point",
        "coordinates": [575, 750],
        "label": 0
    }
    img_tests._add_points(session_id, [point_prompt], clear_old_points=False)
    
    # Predict and visualize
    img_tests._predict_and_visualize(session_id, [box_prompt, point_prompt], "combined", multimask_output=False)
    
    # End session
    img_tests._end_session(session_id)
    
    test_duration = (datetime.now() - test_start_time).total_seconds()
    logger.info(f"Combined prompts test completed successfully in {test_duration:.2f} seconds")
    
except Exception as e:
    logger.error(f"Combined prompts test failed: {str(e)}")
    raise
"""Test background/foreground prediction with prompts."""
logger.info("\n=== Testing background/foreground Prediction ===")

try:
    test_start_time = datetime.now()
    
    # Start session
    session_id = img_tests._start_session()
    
    # Add foreground and background points
    points = [
        {"type": "point", "coordinates": [500, 375], "label": 1},  # Foreground
        {"type": "point", "coordinates": [100, 99], "label": 0}   # Background
    ]
    img_tests._add_points(session_id, points)
    
    # Predict and img_tests
    img_tests._predict_and_visualize(session_id, points, "backforward")
    
    # End session
    img_tests._end_session(session_id)
    
    test_duration = (datetime.now() - test_start_time).total_seconds()
    logger.info(f"background/foreground prediction test completed successfully in {test_duration:.2f} seconds")
    
except Exception as e:
    logger.error(f"background/foreground prediction test failed: {str(e)}")
    raise
