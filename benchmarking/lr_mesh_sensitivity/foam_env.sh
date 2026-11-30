# Source OpenFOAM v2512 for the LR mesh sensitivity scripts.
set +u
. /usr/lib/openfoam/openfoam2512/etc/bashrc
# Stop hwloc (via Open MPI) loading the AMD OpenCL/ROCm runtime into every
# rank under WSL: it spawns 2 busy-spinning threads per rank.
export HWLOC_COMPONENTS=-opencl,-gl,-rsmi,-levelzero,-cuda,-nvml
