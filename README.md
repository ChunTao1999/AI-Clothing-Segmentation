# Fashion Clothing AI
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
The dataset we used to finetune the SAM-2 model and test it on is called FashionPedia. You can find information about this dataset [here](https://fashionpedia.github.io/home/index.html). The dataset size is 48k, comprised of everyday and celebrity event fashion images annotated with segmentation masks and their associated per-mask fine-grained attributes, built upon an ontology by fashion experts containing 27 main apparel categories, 19 apparel parts, and 294 fine-grained attributes and their relationships.   
#### Train Split
#### Test Split
[fashionpedia_test_images](https://drive.google.com/drive/folders/14aKySuFUMmKBpt7eNXdziyJE81m8qIqe?usp=sharing)  

### Training (Finetuning)

### Inference
[fashionpedia_test_results](https://drive.google.com/drive/folders/13za6K-OkX24lOFYLZcOJl24Aac9_jCvf?usp=sharing)   

In the below, we show a demo result of the combination of pretrained GroundingDINO and SAM-2 models:  
| Input Image | Output Image |
|------------|------------|
| ![Input](assets/demo_images/image.png) | ![Output](assets/demo_images/image-1.png) | 

### Serving and Deployment
We use AWS SageMaker to serve the AI segmentation model. Follow `sagemaker.ipynb` notebook to set up the code in AI studio page under the Sagemaker domain.  

## Acknowledgments
This project makes use of [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2.git), an open-source detection and segmentation model. Thanks to its contributors for their work!  
The author referred to materials in [krishnaik06/Generative-AI-With-Cloud](https://github.com/krishnaik06/Generative-AI-With-Cloud) for setting up the SageMaker deployment for the AI model involved.