# CTrex

CTrex is a reconstruction framework for dynamic micro-CT scans.
In its core, src/ctrex gives a structure for static CT simulation and reconstruction.
Subprojects focus on specific dynamic features of the CT sample:
  * src/ctracks: See Tracks using CT: small tracer particles that indicate the fluid flow velocity
  * src/dyrect: Dynamic Reconstruction of Events in micro-CT.
  * ... to be extended
These subprojects should not depend on each other's lower level code.
In this way, the subprojects can develop or remain hidden while another becomes public within CTrex.
Only in scripts, you will see combinations of different subprojects, to avoid circular imports.
Think of reconstructing particles in combination with pore filling events.

![structure.png](docs/images/structure.png)

# Usage

After installation (see below), create a python script in the folder scripts/ and run it.
The most convenient way is to copy an existing file that does what you need to do and adjust where necessary.
CTrex is built as modular as possible for academic purposes, so everything can be tweaked.
As a result, the scripts can combine submodules in every possible way.
To simplify the scripts, it is strongly advised to define common templates in each subproject.
This is evident when scripts have a lot of repeated code compared to other scripts.

In general, the goal is to create a representation of the (dynamic) sample for a given set of CT projections.
In iterative reconstruction, this is done by initializing the representing parameters (e.g. attenuation coefficients),
and optimizing them so a forward CT simulation resembles the given projections as closely as possible.
CTrex uses (custom) differentiable PyTorch modules, which streamlines the updates of those parameters massively.
For a loss L(output = projection(input); measured), each operator computes the gradients of the input
to backpropagate the gradients of the output. This tells us, if we want to minimize this loss
(= update L with a decreasing step = negative gradient), how much we should update the input. 

# CT principles

Here you see a typical CT setup:
![CT setup.png](docs/images/ct_setup.png)

# Installation

There is a basic installation for CTrex (using the CPU) and a cuda-enabled installation procedure (using the GPU).
To ensure that the dependencies for this project are not altered by other projects, set up a virtual environment.
In command line, starting from the project directory, activate the virtual environment before installing CTrex
    * > .\\.venv\\Scripts\\activate

### Basic installation
With the basic installation, ray tracing is not possible with the custom CUDA kernels.
In that case, calculating the ray integrals is done via pytorch samplers.
Particle tracking on difference projections is possible using CPU operators.
    * > pip install -e .[cpu]


### Install CUDA for raytracing


* CUDA driver install: choose some new studio version (stabler than game ready)
* Check https://en.wikipedia.org/wiki/CUDA to see which CUDA version fits the Compute Capability of your Nvidia GPU

&#x09;https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_network

* Visual studio install: https://visualstudio.microsoft.com/ and install, select "Desktop development with C++" for the MSVC build tools
* Not sure if necessary, but add this to environment variables path: C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.50.35717\bin\Hostx64\x64
* CUDA toolkit: Do not choose the most recent version of CUDA. To know which ones are supported (e.g. 12.8), check on https://download.pytorch.org/whl/torch/

&#x09;and ctrl+F "+cu12" where cu12 denotes the CUDA 12 binding.

* CUDA 13 does not support older GPUs than compute capability 7.5, check https://en.wikipedia.org/wiki/CUDA

* Install python packages
  * > pip install -e .
  * > pip install -r requirements.txt
  * cupy: (.venv) > python -m pip install cupy-CUDA12x (optionally, try cupy-CUDA12x\[ctk] to avoid full-blown CUDA toolkit installation)
  * Torch: check install matrix https://pytorch.org/get-started/locally/
  * Torch: (.venv) > python -m pip install torch==2.7.1+cu128  --no-cache --index-url https://download.pytorch.org/whl/cu128
  * Newer versions of torch may not support lower compute capabilities
  * 

