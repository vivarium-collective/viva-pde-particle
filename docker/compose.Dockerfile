# Container image for running viva-pde-particle documents on compose-api (SLURM + Apptainer).
#
# compose-api's job runs:  singularity run --compat <image> run /experiment/<id>.omex -o /experiment/output -n <t>
# so the entrypoint is viva_pde_particle.compose_runner (see that module): it runs a process-bigraph document with this
# workspace's core and writes results_*.pber like pbest does.
#
# Contents: the pixi `compose` environment, which is `default` without the vivarium-workbench dashboard (exactly as
# locked: --frozen, since the `dev` env's path deps are not in the build context; conda-forge dolfinx, netgen, ... +
# the pypi deps), the patched
# Smoldyn (OPTION_VCELL) built from external/Smoldyn, and this package. linux/amd64 only (the cluster's architecture
# and pixi.lock's linux platform).
#
#   docker build -f docker/compose.Dockerfile --build-arg REVISION="$(git rev-parse HEAD)" -t viva-pde-particle-compose .
#   docker run --rm viva-pde-particle-compose smoke
ARG PIXI_VERSION=0.68.1

FROM ghcr.io/prefix-dev/pixi:${PIXI_VERSION}-bookworm AS build
# binutils: CMake looks for `ar` on the system (the conda compilers do not put a plain `ar` on PATH)
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates binutils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
# shell-hook --no-install: pixi.lock has PyPI's smoldyn 2.76 (viva-smoldyn depends on smoldyn), whose only extension is
# for CPython 3.10. build-smoldyn replaces it with the virtualcell fork's build from external/Smoldyn, and a shell-hook
# that installs would put PyPI's back (pixi syncs this environment, which has an editable path dependency, in full).
RUN pixi install --frozen -e compose \
    && pixi run --frozen -e compose build-smoldyn \
    && pixi shell-hook --frozen --no-install -e compose > /app/docker/shell-hook.sh \
    && rm -rf build ~/.cache/rattler ~/.cache/pip

FROM debian:bookworm-slim AS runtime
ARG REVISION=unknown
# compose-api and vivarium-workbench trust an image found by its sha-<commit> tag only when this label, inside the
# image's digest, is that commit.
LABEL org.opencontainers.image.revision="${REVISION}"
COPY --from=build /app /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
ENTRYPOINT ["/bin/bash", "/app/docker/compose-entrypoint.sh"]
CMD ["--help"]
