from setuptools import setup, find_packages

setup(
    name="llm-hybrid-compressor",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.3.0",
        "transformers>=4.40.0",
        "accelerate",
        "constriction>=0.4.0",
        "zstd",
        "numpy",
        "tqdm",
        "huggingface_hub"
    ],
    entry_points={
        'console_scripts': [
            'llm-zip=llm_compressor.cli:main',
        ],
    },
    author="Your Name",
    description="State-of-the-art Lossless Text Compression using Llama-3 and Hybrid Routing",
)
