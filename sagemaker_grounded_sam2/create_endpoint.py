import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker.predictor import Predictor

# Set up SageMaker session
session = boto3.Session(region_name='us-west-2')
sagemaker_session = sagemaker.Session(boto_session=session)
# role = sagemaker.get_execution_role()
role = "arn:aws:iam::288761752721:role/service-role/AmazonSageMaker-ExecutionRole-20250317T180971"

# Create model
model = Model(
    image_uri='288761752721.dkr.ecr.us-west-2.amazonaws.com/grounded-sam2:latest',
    model_data='s3://sagemaker-groundedsam2-west2/sagemaker/grounded-sam2/model.tar.gz',
    role=role,
    sagemaker_session=sagemaker_session,
    predictor_cls=Predictor,
    # entry_point='code/inference.py',  # 👈 This tells SageMaker what to run
    # source_dir='code',            # 👈 This uploads code/ as /opt/ml/code
)

# Deploy model to an endpoint
predictor = model.deploy(
    initial_instance_count=1,
    instance_type='ml.g5.2xlarge',  # More cost-effective than 24xlarge
    endpoint_name='grounded-sam2-endpoint-1',
    inference_ami_version='al2-ami-sagemaker-inference-gpu-3-1',  # NVIDIA driver 550, CUDA 12.4
    wait=True,
    timeout=1800  # 30 minute timeout for model loading
)

#
# Instance Size	vCPUs	Instance Memory (GiB)	GPU Model	GPUs	Total GPU memory (GB)	Memory per GPU (GB)	Network Bandwidth (Gbps)	Instance Storage (GB)	EBS Bandwidth (Gbps)
# ml.g4dn.xlarge	4	16	NVIDIA T4	1	16	16	Up to 25	1 x 125 NVMe SSD	Up to 3.5
# ml.g5n.xlarge	4	16	NVIDIA A10G	1	24	24	Up to 10	Up to 3.5	1x250
# ml.g5.xlarge	4	16 GiB	$1.408
# ml.g5.2xlarge	8	32 GiB	$1.515
# ml.g4dn.4xlarge	16	64 GiB	$1.686
# ml.g4dn.8xlarge	32	128 GiB	$3.046
# ml.g4dn.12xlarge	48	192 GiB	$5.477