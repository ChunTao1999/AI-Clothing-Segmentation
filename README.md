# clothing_ai
AI model training and inference for clothing classification, recommendation, and other downstream tasks

## Semantic Segmentation for Outfit Items
### Model checkpoints
To obtain the detection model GroundingDINO and segmentation model SAM-2 model checkpoints, please follow the below steps:  
1. Download the Grounded-SAM-2 repo from IDEA-Research  
    ```bash
    git clone https://github.com/IDEA-Research/Grounded-SAM-2.git
    cd Grounded-SAM-2
    ```  
2. Download the pretrained `SAM-2` checkpoints
    ```bash
    cd checkpoints
    bash download_ckpts.sh
    ```  
3. Download the pretrained `Grounding DINO` checkpoints
    ```bash
    cd gdino_checkpoints.sh
    bash download_ckpts.sh
    ```  

### Datasets
#### Train Split
#### Test Split
[fashionpedia_test_images](https://drive.google.com/drive/folders/14aKySuFUMmKBpt7eNXdziyJE81m8qIqe?usp=sharing)  


### Training

### Inference
[fashionpedia_test_results](https://drive.google.com/drive/folders/13za6K-OkX24lOFYLZcOJl24Aac9_jCvf?usp=sharing)   

### Serving and Deployment
We use AWS SageMaker to serve the AI segmentation model.


## Acknowledgments
This project makes use of [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2.git), an open-source detection and segmentation model. Thanks to its contributors for their work!  
