from setuptools import find_packages, setup

setup(
    name="deflate3d",
    version="1.0.0",
    description="Adapting pretrained 3D segmentation networks to thick-slice MRI without retraining",
    packages=find_packages(include=["deflate3d*", "scripts*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "nibabel>=5.0.0",
        "safetensors>=0.4.0",
    ],
)
