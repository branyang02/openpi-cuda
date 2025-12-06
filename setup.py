from setuptools import setup
from torch.utils.cpp_extension import BuildExtension
from torch.utils.cpp_extension import CUDAExtension

setup(
    name="openpi_cuda",
    ext_modules=[
        CUDAExtension(
            name="openpi_cuda",
            sources=[
                "cuda/extension.cpp",
                "cuda/extension_kernel.cu",
                "cuda/preprocessing.cpp",
                "cuda/preprocessing_kernel.cu",
            ],
            extra_compile_args={"cxx": ["-g", "-O3"], "nvcc": ["-O3", "--use_fast_math", "-lineinfo"]},
            extra_link_args=["-Wl,--no-as-needed", "-lcuda"],
            include_dirs=["cuda"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
