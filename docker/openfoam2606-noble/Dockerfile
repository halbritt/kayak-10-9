# The OpenFOAM environment of the Ubuntu 24.04 hosts that built the paired-CFD references:
# openfoam2606 2606.0~rc2-1 from the opencfd apt repository and Ubuntu's Open MPI 4.1.6.
# Its interFoam must have the sha256 recorded as solver_identity in the reference's meta.json;
# README.md beside this file says how the tool runs OpenFOAM in it and how that was checked.
FROM ubuntu:24.04
ARG OPENFOAM_VERSION=2606.0~rc2-1
ARG OPENMPI_VERSION=4.1.6-7ubuntu2
# The C library (libc, libm) and libudev the solver loads, at the reference hosts' versions.
ARG GLIBC_VERSION=2.39-0ubuntu8.12
ARG LIBUDEV_VERSION=255.4-1ubuntu8.19
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY openfoam.sources /etc/apt/sources.list.d/openfoam.sources
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      openfoam2606=${OPENFOAM_VERSION} openfoam2606-common=${OPENFOAM_VERSION} \
      libc6=${GLIBC_VERSION} libc-bin=${GLIBC_VERSION} libudev1=${LIBUDEV_VERSION} \
      openmpi-bin=${OPENMPI_VERSION} openmpi-common=${OPENMPI_VERSION} libopenmpi3t64=${OPENMPI_VERSION} \
 && apt-mark hold libc6 libc-bin libudev1 openfoam2606 openfoam2606-common openmpi-bin openmpi-common libopenmpi3t64 \
 && rm -rf /var/lib/apt/lists/*
