"""
Windows 兼容的 PyTorch CUDA 扩展编译脚本

使用方法:
    cd evaluation/pytorch_structural_losses
    python setup_windows.py install

或者开发模式:
    python setup_windows.py develop
"""

import os
import sys
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 获取当前目录
cur_dir = os.path.dirname(os.path.abspath(__file__))

# 获取 GPU 计算能力
def get_cuda_arch():
    """获取当前 GPU 的 CUDA 架构"""
    try:
        import torch
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            arch = f"{cc[0]}{cc[1]}"
            return arch
    except:
        pass
    return "86"  # 默认 RTX 30 系列

cuda_arch = get_cuda_arch()
print(f"Detected CUDA compute capability: {cuda_arch}")

# CUDA 架构标志
# RTX 5060 是 Blackwell 架构 (sm_120), 但 CUDA 12.9 可能不完全支持
# 使用兼容模式
nvcc_flags = [
    '-O3',
    f'-gencode=arch=compute_{cuda_arch},code=sm_{cuda_arch}',
]

# 对于较新的架构，添加 PTX 以支持前向兼容
if int(cuda_arch) >= 80:
    nvcc_flags.append(f'-gencode=arch=compute_{cuda_arch},code=compute_{cuda_arch}')

# Windows 特定的编译标志
if sys.platform == 'win32':
    extra_compile_args = {
        'cxx': ['/O2', '/D_USE_MATH_DEFINES'],
        'nvcc': nvcc_flags + ['-Xcompiler', '/O2']
    }
else:
    extra_compile_args = {
        'cxx': ['-O3', '-std=c++17'],
        'nvcc': nvcc_flags + ['-std=c++17']
    }

setup(
    name='StructuralLossesBackend',
    version='0.2.0',
    author='Christopher B. Choy (modified for Windows)',
    description='PyTorch CUDA extension for structural losses (CD, EMD)',
    ext_modules=[
        CUDAExtension(
            name='StructuralLossesBackend',
            sources=[
                'src/structural_loss_win.cpp',
                'src/approxmatch.cu',
                'src/nndistance.cu',
            ],
            include_dirs=[
                cur_dir,
                os.path.join(cur_dir, 'src'),
                os.path.join(cur_dir, 'pybind'),
            ],
            extra_compile_args=extra_compile_args,
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    },
    zip_safe=False,
)
