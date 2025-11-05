import os
import glob
import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


if __name__ == '__main__':
    cxx_flags = ['-O3', '-std=c++17']
    nvcc_flags = ['-O3', '-Xcompiler', '-O3', '-DNDEBUG', '-dc']

    include_dirs = ['csrc/']
    sources = list(glob.glob("csrc/*.cu"))

    extra_compile_args = {
        'cxx': cxx_flags,
        'nvcc': nvcc_flags,
        'nvcc_dlink': ['-dlink', '-lcudadevrt'],
    }

    # Find CUDA path for the stub libraries
    cuda_home = os.environ.get('CUDA_HOME', '/usr/local/cuda')
    if not os.path.exists(cuda_home):
        cuda_home = '/usr/local/cuda-13.0'
    library_dirs = [os.path.join(cuda_home, 'targets/sbsa-linux/lib/stubs')]

    os.environ['TORCH_CUDA_ARCH_LIST'] = os.getenv('TORCH_CUDA_ARCH_LIST', '8.0;9.0')

    print('Build summary:')
    print(f' > Compilation flags: {extra_compile_args}')
    print(f' > Arch list: {os.environ["TORCH_CUDA_ARCH_LIST"]}')
    print(f' > Library dirs: {library_dirs}')
    print()

    setuptools.setup(
        name='gb200_moe_sol',
        version='0.1.0',
        packages=setuptools.find_packages(include=['gb200_moe_sol']),
        ext_modules=[
            CUDAExtension(
                name='gb200_moe_sol_cpp',
                include_dirs=include_dirs,
                sources=sources,
                library_dirs=library_dirs,
                extra_compile_args=extra_compile_args,
                extra_link_args=['-lcudadevrt', '-lcuda', '-lnvidia-ml'],
            )
        ],
        cmdclass={'build_ext': BuildExtension}
    )
