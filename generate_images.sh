#!/bin/bash

# Generates Docker and Singularity container definition files for facet.
#
# The script uses the neurodocker Python package to write container definitions
# that include the OS and all dependencies. Generating the definition files needs
# no Docker daemon; building images from them does.
# It generates a base image without detector tooling and a full image with all
# detectors, and optionally smaller detector-specific images (openface2,
# openface3, pyafar, pyfeat).

# Exit at the first failing command.
set -e

# Detector-specific image variants.
DETECTORS=(openface2 openface3 pyafar pyfeat)

# The "base" variant carries every dependency of facet but installs no detector
# tooling: no OpenFace 2 binary, no openface-test, no PyAFAR wheel, and no
# pre-downloaded py-feat weights; users supply those. It is the only variant
# whose contents are all redistributable. The detector variants bundle
# third-party tools whose licenses forbid redistribution.
BASE_VARIANT=base

# The neurodocker executable from the installed Python package.
# NEURODOCKER=/path/to/neurodocker overrides it.
NEURODOCKER_BIN="${NEURODOCKER:-neurodocker}"

# The pinned uv release installed in every image.
UV_TARBALL="https://github.com/astral-sh/uv/releases/download/0.10.9/uv-x86_64-unknown-linux-gnu.tar.gz"

# Exits with installation instructions when neurodocker is not on PATH.
require_neurodocker() {
  if ! command -v "$NEURODOCKER_BIN" >/dev/null 2>&1; then
    echo "Error: '$NEURODOCKER_BIN' was not found on PATH." >&2
    echo "" >&2
    echo "Install it with:  uv pip install -e \".[containers]\"" >&2
    echo "Or point this script at an existing binary:  NEURODOCKER=/path/to/neurodocker $0 ..." >&2
    exit 1
  fi
}

# generate_container names the CUDA base image with its registry
# (docker.io/...), a form podman, docker and apptainer all resolve.

# Container engine that builds images from the generated Dockerfiles: podman
# when it is on PATH, docker otherwise. Podman is daemonless and runs rootless;
# it needs neither a root daemon nor membership of the docker group.
# CONTAINER_ENGINE=docker overrides the choice.
if [[ -n "${CONTAINER_ENGINE:-}" ]]; then
  :
elif command -v podman >/dev/null 2>&1; then
  CONTAINER_ENGINE=podman
else
  CONTAINER_ENGINE=docker
fi

# CPU set passed to the build engine, e.g. BUILD_CPUSET=0-31.
# The OpenFace build runs "make -j$(nproc)"; inside the container nproc honors
# CPU affinity, so constraining the cpuset also constrains make's parallelism.
# Without a cpuset, nproc reports every host core.
BUILD_CPUSET="${BUILD_CPUSET:-}"

# Registry coordinates for the optional push step.
REGISTRY="${REGISTRY:-ghcr.io}"
REGISTRY_OWNER="${REGISTRY_OWNER:-}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

# Exits when the chosen build engine is not on PATH.
require_engine() {
  if ! command -v "$CONTAINER_ENGINE" >/dev/null 2>&1; then
    echo "Error: container engine '$CONTAINER_ENGINE' was not found on PATH." >&2
    echo "Install podman, or set CONTAINER_ENGINE to an available engine." >&2
    exit 1
  fi
}

# Exits when a push is requested without a registry namespace.
require_registry_owner() {
  if [[ -z "$REGISTRY_OWNER" ]]; then
    echo "Error: REGISTRY_OWNER is not set, so the push destination is unknown." >&2
    echo "" >&2
    echo "Example:  REGISTRY_OWNER=vccn-lab IMAGE_TAG=0.1.0 $0 docker local push" >&2
    echo "Log in first:  $CONTAINER_ENGINE login $REGISTRY" >&2
    exit 1
  fi
}

# Warns when Apptainer is set to place multi-GB intermediates on the root
# filesystem.
warn_apptainer_tmpdir() {
  if [[ -z "${APPTAINER_TMPDIR:-}" || -z "${APPTAINER_CACHEDIR:-}" ]]; then
    echo "  APPTAINER_TMPDIR / APPTAINER_CACHEDIR are unset, so Apptainer will use"
    echo "  /tmp and \$HOME. Large images can exhaust the root filesystem."
    echo "  Point them at local scratch, e.g.:"
    echo "    export APPTAINER_TMPDIR=/path/to/local/scratch/apptainer-tmp"
    echo "    export APPTAINER_CACHEDIR=/path/to/local/scratch/apptainer-cache"
    echo ""
  fi
}

# Writes one container definition to stdout. Builds the neurodocker argument
# array for the requested format and variant, then runs neurodocker with it.
#
# Usage: generate_container <format> [detector]
#   format:   "docker" or "singularity"
#   detector: "all" (default, full image), "base", "openface2", "openface3", "pyafar" or "pyfeat"
#
# Layer order, from least to most often changed:
#   1. Base image + system packages + C++ builds + build-tool cleanup (single layer)
#   2. uv installer
#   3. pyproject.toml + venv + dependency install (changes when deps change)
#   4. Detector-specific packages: OpenFace 3, PyAFAR, py-feat + models + cache cleanup
#   5. COPY source + editable re-install (changes on every code edit)
#
# Image size reductions:
#   - APT install, dlib/OpenFace build, and build-tool removal in ONE layer
#   - pip/uv caches cleaned after every install step
#   - OpenFace source/git artifacts stripped after compilation
#   - Detector-specific images skip unneeded C++ builds, models, and Python packages
generate_container() {
  local format="$1"
  local detector="${2:-all}"

  local args=(
    generate "$format"
    --base-image docker.io/nvidia/cuda:12.4.1-runtime-ubuntu22.04
    --pkg-manager apt
    --env DEBIAN_FRONTEND=noninteractive
    --env TZ=UTC
  )

  # Apptainer runs %post without errexit; without this line a failing step is
  # skipped and the build succeeds. A %post is one continuous shell, and this
  # line governs every step after it. Under Docker a non-zero RUN fails the
  # build on its own.
  args+=(--run 'set -e')

  # Apptainer runs %post without the %environment variables, and tzdata's
  # configuration prompts for a time zone unless DEBIAN_FRONTEND is
  # noninteractive. This line exports both for every step after it.
  args+=(--run 'export DEBIAN_FRONTEND=noninteractive TZ=UTC')

  # --- System packages + C++ builds (OpenFace 2) or the base system packages ---
  # OpenFace builds from its OpenFace_2.2.0 release tag, the version of the
  # publication's analyses.
  if [[ "$detector" == "all" || "$detector" == "openface2" ]]; then
    args+=(--run 'apt-get update -qq && \
                   apt-get install -y -q --no-install-recommends \
                     git curl wget tar bzip2 sudo \
                     build-essential gcc g++ cmake pkg-config \
                     libjpeg-dev libtiff5-dev libpng-dev \
                     libavcodec-dev libavformat-dev libswscale-dev libv4l-dev \
                     liblapacke-dev libopenblas-dev libgtk2.0-dev \
                     libboost-all-dev libtbb-dev \
                     libopencv-dev \
                     libgl1-mesa-glx libglib2.0-0 && \
                   mkdir -p /opt/build && cd /opt/build && \
                     wget -q http://dlib.net/files/dlib-19.24.tar.bz2 && \
                     tar xf dlib-19.24.tar.bz2 && \
                     cd dlib-19.24 && mkdir build && cd build && \
                     cmake -D CMAKE_BUILD_TYPE=RELEASE .. && \
                     cmake --build . --config Release && \
                     make install && ldconfig && \
                     rm -rf /opt/build && \
                   cd /opt && \
                     git clone --depth 1 --branch OpenFace_2.2.0 https://github.com/TadasBaltrusaitis/OpenFace.git && \
                     cd OpenFace && bash download_models.sh && \
                     mkdir -p build && cd build && \
                     cmake -D CMAKE_BUILD_TYPE=RELEASE .. && \
                     make -j$(nproc) && \
                     rm -rf /opt/OpenFace/.git /opt/OpenFace/lib/local \
                            /opt/OpenFace/exe /opt/OpenFace/matlab_version \
                            /opt/OpenFace/img /opt/OpenFace/samples && \
                   apt-get remove --purge -y \
                     build-essential gcc g++ cmake pkg-config && \
                   rm -rf /var/lib/apt/lists/*')
  else
    args+=(--run 'apt-get update -qq && \
                   apt-get install -y -q --no-install-recommends \
                     git curl wget tar bzip2 sudo \
                     libgl1-mesa-glx libglib2.0-0 && \
                   rm -rf /var/lib/apt/lists/*')
  fi

  # --- uv installer (always) ---
  args+=(--run "curl -fsSL $UV_TARBALL | tar -xz -C /usr/local/bin --strip-components=1 uv-x86_64-unknown-linux-gnu/uv uv-x86_64-unknown-linux-gnu/uvx && chmod a+rx /usr/local/bin/uv /usr/local/bin/uvx")

  # --- OpenFace 2 environment variables ---
  if [[ "$detector" == "all" || "$detector" == "openface2" ]]; then
    args+=(--env OPENFACE_DIR=/opt/OpenFace)
    args+=(--env 'PATH=/opt/OpenFace/build/bin:$PATH')
  fi

  # --- Python venv setup (always) ---
  args+=(--copy pyproject.toml /home/facet/facet_source/pyproject.toml)
  # The uv sync --locked below reads uv.lock, which this copy supplies. A
  # Dockerfile interleaves COPY and RUN, and the full source copy further down
  # comes after the sync.
  args+=(--copy uv.lock /home/facet/facet_source/uv.lock)
  args+=(--run 'mkdir -p /home/facet/facet_source/facet && touch /home/facet/facet_source/facet/__init__.py')
  args+=(--run 'cd /home/facet/facet_source && UV_PYTHON_INSTALL_DIR=/opt/uv-python uv venv --python 3.11 /opt/venv && UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_INSTALL_DIR=/opt/uv-python uv sync --locked --no-cache --extra dev --extra gpu --extra notebook && rm -rf /root/.cache/uv /root/.cache/pip')
  args+=(--env VIRTUAL_ENV=/opt/venv)
  args+=(--env 'PATH=/opt/venv/bin:$PATH')

  # --- OpenFace 3 (openface-test Python package + model download) ---
  if [[ "$detector" == "all" || "$detector" == "openface3" ]]; then
    # 'openface download' writes to --output, which defaults to ./weights in
    # the current directory. The current directory differs between the
    # Dockerfile and the definition. --output /weights puts the weights where
    # OpenFace3Detector looks; the three files checked are the ones its
    # initialize method loads.
    args+=(--run 'uv pip install --python /opt/venv/bin/python openface-test && /opt/venv/bin/openface download --output /weights && test -f /weights/Alignment_RetinaFace.pth && test -f /weights/Landmark_98.pkl && test -f /weights/MTL_backbone.pth && rm -rf /root/.cache/uv /root/.cache/pip')
    args+=(--run 'cd /weights && for f in *.pkl *.pth; do if [ -L "$f" ]; then cp -L "$f" "$f.tmp" && mv "$f.tmp" "$f"; fi; done && chmod a+r /weights/*')
  fi

  # --- PyAFAR (TensorFlow + MediaPipe + PyAFAR wheel + model download) ---
  #
  # dlib publishes no wheel on PyPI; pip builds it from source with a C/C++
  # toolchain. This RUN installs and purges the toolchain, and no layer keeps
  # it. The openface2/all APT layer purges its own copy before this step, and
  # the pyafar image installs no other copy.
  if [[ "$detector" == "all" || "$detector" == "pyafar" ]]; then
    args+=(--run 'apt-get update -qq && \
                   apt-get install -y -q --no-install-recommends \
                     build-essential gcc g++ cmake pkg-config && \
                   uv pip install --python /opt/venv/bin/python --no-deps https://github.com/AffectAnalysisGroup/PyAFAR/releases/download/v4.0.0/PyAFAR_GPU-4.0-py3-none-any.whl && \
                   uv pip install --python /opt/venv/bin/python "tensorflow[and-cuda]==2.19.1" "mediapipe==0.10.21" "scipy==1.11.4" scikit-image lightgbm FreeSimpleGUI dlib && \
                   rm -rf /opt/venv/lib/python3.11/site-packages/PyAFAR_GUI/models && \
                   /opt/venv/bin/download_models && \
                   test -d /opt/venv/lib/python3.11/site-packages/PyAFAR_GUI/models/adult && \
                   test -f /opt/venv/lib/python3.11/site-packages/PyAFAR_GUI/models/facenet_keras.h5 && \
                   apt-get remove --purge -y \
                     build-essential gcc g++ cmake pkg-config && \
                   rm -rf /var/lib/apt/lists/* /root/.cache/uv /root/.cache/pip')
    args+=(--run 'sed -i "s/load_model(model_path)/load_model(model_path, compile=False)/g" /opt/venv/lib/python3.11/site-packages/PyAFAR_GUI/adult_afar.py')
    args+=(--run 'find /opt/venv/lib/python3.11/site-packages/nvidia -name "lib" -type d > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig')
  fi

  # --- py-feat model pre-download + test directory cleanup ---
  # py-feat 0.6.0 writes its weights into feat/resources inside the venv, and
  # torchvision writes the ResNet-18 backbone of img2pose under TORCH_HOME. The
  # step sets TORCH_HOME to the directory the image's environment names, where
  # the read-only image holds the backbone at run time. The download runs as a
  # separate step, and a failure aborts the build.
  if [[ "$detector" == "all" || "$detector" == "pyfeat" ]]; then
    args+=(--run 'TORCH_HOME=/home/facet/.cache/torch /opt/venv/bin/python -c "from feat import Detector; Detector()"')
  fi
  # -prune stops find from descending into a directory it deletes.
  args+=(--run 'find /opt/venv/lib/python3.11/site-packages -type d \( -name tests -o -name test \) -not -path "*/tensorflow/*" -prune -exec rm -rf {} +')

  # --- Source copy + editable re-install (always) ---
  # Copies only the files the build consumes. Apptainer ignores .dockerignore
  # and follows symlinks; a "--copy ." would pull in examples/containers and
  # the images it links to. setuptools reads README.md for `readme` and
  # LICENSE for `license-files`, the editable install needs the package, and
  # facet-install-detector.sh is installed from the copied tree.
  args+=(--copy README.md /home/facet/facet_source/README.md)
  args+=(--copy LICENSE /home/facet/facet_source/LICENSE)
  args+=(--copy facet /home/facet/facet_source/facet)
  args+=(--copy containers/facet-install-detector.sh \
         /home/facet/facet_source/containers/facet-install-detector.sh)
  # --inexact keeps packages the lock does not name. The detector steps above
  # install openface-test and the PyAFAR stack with uv pip; a plain sync here
  # would remove them and leave the variant unable to import its own detector.
  args+=(--run 'cd /home/facet/facet_source && UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_INSTALL_DIR=/opt/uv-python uv sync --locked --inexact --no-cache --extra dev --extra gpu --extra notebook && rm -rf /root/.cache/uv /root/.cache/pip')

  # --- cuDNN for TensorFlow: torch pins ==9.1.0.70, TF 2.19 needs ==9.3.0.75 ---
  # Runs after the editable re-install, whose locked sync restores 9.1.
  #
  # The condition matches the PyAFAR install above: every variant carrying
  # TensorFlow needs cuDNN 9.3. With cuDNN 9.1, TensorFlow fails on a GPU with
  # "DNN library initialization failed"; CPU runs load no cuDNN and pass.
  if [[ "$detector" == "all" || "$detector" == "pyafar" ]]; then
    args+=(--run 'uv pip install --python /opt/venv/bin/python --no-deps "nvidia-cudnn-cu12==9.3.0.75" && ldconfig && rm -rf /root/.cache/uv')
  fi

  # --- Finalization (always) ---
  args+=(--run "echo 'source /opt/venv/bin/activate' >> /neurodocker/startup.sh")
  # Docker and Podman run the image's facet user or a --user uid without a
  # writable home, so Matplotlib's configuration goes to /tmp inside the
  # container. Apptainer binds the host's /tmp and the caller's home, and
  # Matplotlib writes to ~/.config/matplotlib there.
  if [[ "$format" == "docker" ]]; then
    args+=(--env IS_DOCKER=1)
    args+=(--env MPLCONFIGDIR=/tmp/matplotlib)
  else
    args+=(--env IS_SINGULARITY=1)
  fi
  args+=(--env NVIDIA_VISIBLE_DEVICES=all)
  args+=(--env NVIDIA_DRIVER_CAPABILITIES=compute,utility)
  args+=(--env TORCH_HOME=/home/facet/.cache/torch)
  args+=(--run 'echo "source /opt/venv/bin/activate" >> /home/facet/.bashrc')
  args+=(--run 'mkdir -p /home/facet/.jupyter && echo c.NotebookApp.ip = \"0.0.0.0\" > /home/facet/.jupyter/jupyter_notebook_config.py')
  args+=(--run 'test "$(getent passwd facet)" || useradd --no-user-group --create-home --shell /bin/bash facet')
  args+=(--run 'printf "#!/bin/bash\nsource /opt/venv/bin/activate\nexec facet \"\$@\"\n" > /usr/local/bin/facet-entrypoint.sh && chmod +x /usr/local/bin/facet-entrypoint.sh')
  args+=(--run 'install -m 0755 /home/facet/facet_source/containers/facet-install-detector.sh /usr/local/bin/facet-install-detector')
  args+=(--run 'chown -R facet /home/facet && chmod -R a+rX /opt/venv /opt/uv-python')
  args+=(--user facet)
  args+=(--run "/opt/venv/bin/python -m ipykernel install --user --name facet --display-name 'facet'")
  args+=(--workdir '/home/facet/facet_source')

  "$NEURODOCKER_BIN" "${args[@]}"
}

# Format-specific entry points to the shared generation function
generate_docker() { generate_container docker "$1"; }
generate_singularity() { generate_container singularity "$1"; }

# Directory where all generated container definition files and built SIF images are stored.
CONTAINERS_DIR="containers"

# Output paths and image tags for a variant.
# Usage: dockerfile_for <detector>   -> "containers/Dockerfile" or "containers/Dockerfile.openface2"
#        singularityfile_for <detector> -> "containers/Singularity.def" or "containers/Singularity.openface2.def"
#        docker_tag_for <detector>    -> "facet:local" or "facet-openface2:local"
#        sif_file_for <detector>      -> "containers/facet.sif" or "containers/facet-openface2.sif"
dockerfile_for() {
    if [[ "$1" == "all" ]]; then echo "$CONTAINERS_DIR/Dockerfile"; else echo "$CONTAINERS_DIR/Dockerfile.$1"; fi
}
singularityfile_for() {
    if [[ "$1" == "all" ]]; then echo "$CONTAINERS_DIR/Singularity.def"; else echo "$CONTAINERS_DIR/Singularity.$1.def"; fi
}
docker_tag_for() {
    if [[ "$1" == "all" ]]; then echo "facet:local"; else echo "facet-$1:local"; fi
}
sif_file_for() {
    if [[ "$1" == "all" ]]; then echo "$CONTAINERS_DIR/facet.sif"; else echo "$CONTAINERS_DIR/facet-$1.sif"; fi
}

# Builds an OCI image from a generated Dockerfile.
# Usage: build_docker [detector]
build_docker() {
    local detector="${1:-all}"
    local dockerfile tag
    dockerfile="$(dockerfile_for "$detector")"
    tag="$(docker_tag_for "$detector")"

    echo "  → Building OCI image '$tag' from '$dockerfile' using $CONTAINER_ENGINE..."
    echo "    The build downloads the base image and installs all dependencies; the full image takes about 25-40 min."

    local build_args=(build -t "$tag" -f "$dockerfile")
    if [[ -n "$BUILD_CPUSET" ]]; then
      build_args+=(--cpuset-cpus "$BUILD_CPUSET")
      echo "    Restricting the build to CPUs $BUILD_CPUSET"
    fi
    "$CONTAINER_ENGINE" "${build_args[@]}" .

    echo "  → Image build completed"
    echo "    Run it with: $CONTAINER_ENGINE run --rm $tag --help"
}

# Builds a SIF image from a generated Singularity definition file.
# Usage: build_singularity [detector]
build_singularity() {
    local detector="${1:-all}"
    local deffile siffile
    deffile="$(singularityfile_for "$detector")"
    siffile="$(sif_file_for "$detector")"

    warn_apptainer_tmpdir
    echo "  → Building Singularity image '$siffile' from '$deffile'..."
    echo "    The full image takes about 25-40 min. The build uses --fakeroot, which"
    echo "    needs a subuid range for the account."

    singularity build --fakeroot "$siffile" "$deffile"

    echo "  → Singularity image build completed"
    echo "    Run it with: singularity run $siffile"
}

# Remote image reference for a variant
# Usage: remote_ref_for <detector>  -> "ghcr.io/owner/facet:tag" or
#                                      "ghcr.io/owner/facet:tag-openface2"
remote_ref_for() {
    if [[ "$1" == "$BASE_VARIANT" ]]; then
        echo "$REGISTRY/$REGISTRY_OWNER/facet:$IMAGE_TAG"
    else
        echo "$REGISTRY/$REGISTRY_OWNER/facet:$IMAGE_TAG-$1"
    fi
}

# Refuses to push a variant that bundles non-redistributable tools; only "base"
# is clear, and PUSH_ENCUMBERED=1 overrides the refusal.
# OpenFace 2.x (Carnegie Mellon) and PyAFAR carry licenses that permit only
# noncommercial internal research and forbid distribution. OpenFace 3.0 carries
# the same terms. The PyPI package openface-test ships no license metadata of
# its own, and the upstream Carnegie Mellon agreement governs it. py-feat's code
# is MIT, but its downloaded weights carry their providers' terms; img2pose is
# under CC BY-NC 4.0.
assert_pushable() {
    local variant="$1"
    if [[ "$variant" == "$BASE_VARIANT" ]]; then
        return 0
    fi
    if [[ "${PUSH_ENCUMBERED:-0}" == "1" ]]; then
        echo "  !! PUSH_ENCUMBERED=1: pushing '$variant', which bundles third-party" >&2
        echo "     tools whose licenses forbid redistribution. Setting it asserts" >&2
        echo "     permission to distribute them." >&2
        return 0
    fi
    echo "Error: refusing to push variant '$variant'." >&2
    echo "" >&2
    echo "It bundles detector tooling that may not be redistributed:" >&2
    echo "  openface2  OpenFace 2.x - noncommercial internal research only, no distribution" >&2
    echo "  pyafar     PyAFAR       - noncommercial internal research only, no distribution" >&2
    echo "  openface3  OpenFace 3.0 - noncommercial research only; the PyPI package" >&2
    echo "             openface-test ships no license metadata of its own" >&2
    echo "  pyfeat     py-feat code is MIT, but its downloaded weights are not" >&2
    echo "  all        contains all of the above" >&2
    echo "" >&2
    echo "Push '$BASE_VARIANT' for distribution; users add detectors from their own installations." >&2
    echo "Set PUSH_ENCUMBERED=1 only with written permission to redistribute." >&2
    exit 1
}

# Push a built OCI image to the registry. Podman pushes the local tag to a
# destination given as a second argument; Docker push takes one reference, so
# the image is first tagged with the remote reference.
# Usage: push_docker <detector>
push_docker() {
    local detector="$1"
    local tag remote
    assert_pushable "$detector"
    tag="$(docker_tag_for "$detector")"
    remote="$(remote_ref_for "$detector")"

    echo "  → Pushing '$tag' to '$remote' using $CONTAINER_ENGINE..."
    if [[ "$CONTAINER_ENGINE" == "docker" ]]; then
        docker tag "$tag" "$remote" && docker push "$remote"
    else
        "$CONTAINER_ENGINE" push "$tag" "docker://$remote"
    fi
    echo "  → Push completed: $remote"
    echo "    Pull it with: docker pull $remote"
}

# Push a built SIF image to the registry as an OCI artifact
# Usage: push_singularity <detector>
#
# ORAS stores the SIF as an OCI artifact, which is retrieved with
# 'apptainer pull oras://...'.
push_singularity() {
    local detector="$1"
    local siffile remote
    assert_pushable "$detector"
    siffile="$(sif_file_for "$detector")"
    remote="$(remote_ref_for "$detector")"

    echo "  → Pushing '$siffile' to 'oras://$remote-sif'..."
    apptainer push "$siffile" "oras://$remote-sif"
    echo "  → Push completed: oras://$remote-sif"
    echo "    Pull it with: apptainer pull oras://$remote-sif"
}

# Print the usage instructions
show_usage() {
    echo "Usage: $0 [docker|singularity|both] [detector-images] [local] [push]"
    echo ""
    echo "DESCRIPTION:"
    echo "  Generates container definition files for facet with neurodocker and, optionally,"
    echo "  builds and pushes the images. Each image holds a uv-managed Python environment,"
    echo "  a Jupyter kernel and all project dependencies."
    echo ""
    echo "ARGUMENTS:"
    echo "  docker            Generate Dockerfile only"
    echo "  singularity       Generate Singularity definition file only"
    echo "  both              Generate both Docker and Singularity files (default if no args)"
    echo "  detector-images   Also generate detector-specific definition files (openface2, openface3, pyafar, pyfeat)"
    echo "  local             Also build the image(s) locally after generating definition files"
    echo "  push              Also push the built image(s) to a registry (requires 'local')"
    echo ""
    echo "EXAMPLES:"
    echo "  $0                              # Generate both full definition files, don't build images"
    echo "  $0 docker                       # Generate full Dockerfile only, don't build"
    echo "  $0 docker detector-images       # Generate full, base and 4 detector-specific Dockerfiles"
    echo "  $0 both detector-images         # Generate full + detector-specific for both formats"
    echo "  $0 both detector-images local   # Generate all files and build all images"
    echo "  $0 docker local                 # Generate full Dockerfile and build Docker image"
    echo "  $0 singularity local            # Generate Singularity.def and build Singularity image"
    echo ""
    echo "  REGISTRY_OWNER=vccn-lab IMAGE_TAG=0.1.0 \\"
    echo "    $0 docker detector-images local push   # Build and push every OCI variant"
    echo ""
    echo "DETECTOR-SPECIFIC IMAGES:"
    echo "  'detector-images' adds smaller variants, each holding the third-party dependencies"
    echo "  of a single detector. Every variant installs the full facet package, so all analysis"
    echo "  code is present in each image; only the detectors differ:"
    echo ""
    echo "  openface2  - OpenFace 2.x C++ binary + dlib (no TensorFlow, no OpenFace 3)"
    echo "  openface3  - OpenFace 3.0 Python package + models (no C++ build, no TensorFlow)"
    echo "  pyafar     - PyAFAR 4.0 + TensorFlow + MediaPipe (no C++ build, no OpenFace 3)"
    echo "  pyfeat     - py-feat with pre-downloaded models (no C++ build, no TF, no OpenFace 3)"
    echo ""
    echo "ANALYSIS SUPPORT PER VARIANT:"
    echo "  AU detection, temporal dynamics and cross-detector metrics run in every variant,"
    echo "  for the detector(s) that variant contains."
    echo ""
    echo "  Landmark displacement analysis additionally needs 3D landmarks and 6-DoF pose,"
    echo "  which only OpenFace 2.x produces. It therefore runs in the 'all' and 'openface2'"
    echo "  images only; the openface3, pyafar and pyfeat images cannot generate the"
    echo "  desc-landmarks3d and desc-pose6dof derivatives it reads."
    echo ""
    echo "REQUIREMENTS:"
    echo "  - neurodocker Python package (install with: uv pip install -e \".[containers]\")"
    echo "  - Generating definition files needs no container engine"
    echo "  - Building OCI images needs podman (daemonless, rootless) or docker"
    echo "  - Building SIF images needs apptainer/singularity"
    echo ""
    echo "BUILD ENGINE:"
    echo "  Podman is used when available. It is daemonless and runs rootless; it"
    echo "  needs neither a root daemon nor membership of the docker group."
    echo "  Override with CONTAINER_ENGINE=docker."
    echo ""
    echo "  Rootless podman should use the 'overlay' storage driver. Check with:"
    echo "    podman info --format '{{.Store.GraphDriverName}}'"
    echo "  If it reports 'vfs', every layer is copied in full, which for these"
    echo "  images can consume many times the final size. 'podman system reset'"
    echo "  re-initializes the driver."
    echo ""
    echo "BUILD PARALLELISM:"
    echo "  BUILD_CPUSET    restrict the build to these CPUs, e.g. 0-31."
    echo "                  The OpenFace compile uses make -j\$(nproc), which"
    echo "                  honors CPU affinity, so this caps its parallelism."
    echo "                  Unset, the build uses every host core."
    echo ""
    echo "PUSHING:"
    echo "  REGISTRY        registry host (default: ghcr.io)"
    echo "  REGISTRY_OWNER  namespace/user (required for push)"
    echo "  IMAGE_TAG       image tag (default: latest)"
    echo ""
    echo "  OCI images are pushed with the build engine and are 'docker pull'-able."
    echo "  SIF images are pushed via ORAS with a '-sif' suffix; they are OCI"
    echo "  artifacts, retrieved with 'apptainer pull oras://...'."
    echo ""
    echo "OUTPUT FILES:"
    echo "  Full and base images (always generated):"
    echo "    - Dockerfile / Singularity.def"
    echo "    - Dockerfile.base / Singularity.base.def"
    echo "  Detector-specific images (with 'detector-images' argument):"
    echo "    - Dockerfile.openface2 / Singularity.openface2.def"
    echo "    - Dockerfile.openface3 / Singularity.openface3.def"
    echo "    - Dockerfile.pyafar    / Singularity.pyafar.def"
    echo "    - Dockerfile.pyfeat    / Singularity.pyfeat.def"
    echo ""
    echo "INCLUDED THIRD-PARTY TOOLS (full image):"
    echo "  - OpenFace 2.x: Facial action unit detection and landmark tracking (C++ binary)"
    echo "  - OpenFace 3.0: Multitask deep learning AU detector (openface-test Python package)"
    echo "  - PyAFAR 4.0: Python-based Automated Facial Action Recognition (TensorFlow/Keras)"
    echo "  - dlib 19.24: Machine learning library for face detection"
    echo "  - FFmpeg, OpenCV dependencies: Video and image processing"
    echo "  - OpenBLAS, LAPACKE: Optimized numerical computing"
    echo ""
    echo "NOTES:"
    echo "  - Both container formats carry identical environments and functionality"
    echo "  - Building the full image takes about 25-40 min; images take 15-40 GB of disk"
    echo "  - Detector-specific images are smaller and faster to build"
    echo "  - Singularity builds use --fakeroot; real root is needed only where no"
    echo "    subuid range is configured, and should be avoided on a shared machine"
    echo "  - OpenFace 2.x binaries are in /opt/OpenFace/build/bin/"
    echo "  - OpenFace 3.0 is the 'openface-test' Python package with pre-downloaded weights"
    echo "  - See docs/source/containers.rst for image contents and for how to"
    echo "    supply detector installations to the base image"
}

echo "=== facet Container Generation Script ==="
echo ""

# Control flags; the command-line arguments below set them.
GENERATE_DOCKER=false
GENERATE_SINGULARITY=false
GENERATE_DETECTOR_IMAGES=false
BUILD_LOCAL=false
PUSH_IMAGES=false

echo "Parsing command line arguments..."

# Without arguments, generate the Docker and the Singularity definition files.
if [ $# -eq 0 ]; then
    echo "  → No arguments given; generating the Docker and Singularity definition files"
    GENERATE_DOCKER=true
    GENERATE_SINGULARITY=true
fi

# Parse the command-line arguments.
for arg in "$@"; do
    echo "  → Processing argument: $arg"
    case $arg in
        docker)
            echo "    ✓ Will generate Dockerfile"
            GENERATE_DOCKER=true
            ;;
        singularity)
            echo "    ✓ Will generate Singularity definition file"
            GENERATE_SINGULARITY=true
            ;;
        both)
            echo "    ✓ Will generate both Docker and Singularity definition files"
            GENERATE_DOCKER=true
            GENERATE_SINGULARITY=true
            ;;
        detector-images)
            echo "    ✓ Will also generate detector-specific images (${DETECTORS[*]})"
            GENERATE_DETECTOR_IMAGES=true
            ;;
        local)
            echo "    ✓ Will build container images locally after generation"
            BUILD_LOCAL=true
            ;;
        push)
            echo "    ✓ Will push built images to the registry"
            PUSH_IMAGES=true
            ;;
        help|--help|-h)
            echo "    → Displaying help information"
            echo ""
            show_usage
            exit 0
            ;;
        *)
            echo "    ✗ Error: Unknown argument '$arg'"
            echo ""
            echo "Valid arguments are: docker, singularity, both, detector-images, local, push, help"
            echo ""
            show_usage
            exit 1
            ;;
    esac
done

echo ""
echo "Configuration summary:"
echo "  - Generate Dockerfile: $GENERATE_DOCKER"
echo "  - Generate Singularity.def: $GENERATE_SINGULARITY"
echo "  - Generate detector-specific images: $GENERATE_DETECTOR_IMAGES"
echo "  - Build images locally: $BUILD_LOCAL"
echo "  - Push images to registry: $PUSH_IMAGES"
echo "  - Build engine: $CONTAINER_ENGINE"
echo ""

# Validation: ensure at least one generation option is selected
if [ "$GENERATE_DOCKER" = false ] && [ "$GENERATE_SINGULARITY" = false ]; then
    echo "Error: No generation options selected. At least one of 'docker' or 'singularity' must be specified."
    echo ""
    show_usage
    exit 1
fi

# Validation: a push needs a local build.
if [ "$PUSH_IMAGES" = true ] && [ "$BUILD_LOCAL" = false ]; then
    echo "Error: 'push' requires 'local', since only locally built images can be pushed."
    echo ""
    show_usage
    exit 1
fi

if [ "$BUILD_LOCAL" = true ] && [ "$GENERATE_DOCKER" = true ]; then
    require_engine
fi

if [ "$PUSH_IMAGES" = true ]; then
    require_registry_owner
fi

# Variants to generate. "base", the redistributable image, is always included.
# "all" and the per-detector variants bundle third-party detector tooling and
# are generated for local use.
VARIANTS=("$BASE_VARIANT" all)
if [ "$GENERATE_DETECTOR_IMAGES" = true ]; then
    VARIANTS+=("${DETECTORS[@]}")
fi

echo "=== GENERATION PHASE ==="
echo ""

require_neurodocker
echo "Using neurodocker: $("$NEURODOCKER_BIN" --version)"
echo ""

mkdir -p "$CONTAINERS_DIR"

# Generate container definition files for each variant
STEP=0

if [ "$GENERATE_DOCKER" = true ]; then
    for variant in "${VARIANTS[@]}"; do
        STEP=$((STEP + 1))
        local_dockerfile="$(dockerfile_for "$variant")"

        if [[ "$variant" == "$BASE_VARIANT" ]]; then
            echo "Step $STEP: Generating base Dockerfile (no detector tooling)..."
        elif [[ "$variant" == "all" ]]; then
            echo "Step $STEP: Generating full Dockerfile..."
        else
            echo "Step $STEP: Generating detector-specific Dockerfile for '$variant'..."
        fi

        generate_docker "$variant" > "$local_dockerfile"
        echo 'ENTRYPOINT ["/usr/local/bin/facet-entrypoint.sh"]' >> "$local_dockerfile"

        echo "✓ $local_dockerfile generated successfully"
        echo "  File size: $(wc -c < "$local_dockerfile") bytes, $(wc -l < "$local_dockerfile") lines"
        echo ""
    done
fi

if [ "$GENERATE_SINGULARITY" = true ]; then
    for variant in "${VARIANTS[@]}"; do
        STEP=$((STEP + 1))
        local_deffile="$(singularityfile_for "$variant")"

        if [[ "$variant" == "$BASE_VARIANT" ]]; then
            echo "Step $STEP: Generating base Singularity definition (no detector tooling)..."
        elif [[ "$variant" == "all" ]]; then
            echo "Step $STEP: Generating full Singularity definition file..."
        else
            echo "Step $STEP: Generating detector-specific Singularity definition for '$variant'..."
        fi

        generate_singularity "$variant" > "$local_deffile"
        printf '\n%%runscript\nexec /usr/local/bin/facet-entrypoint.sh "$@"\n' >> "$local_deffile"

        echo "✓ $local_deffile generated successfully"
        echo "  File size: $(wc -c < "$local_deffile") bytes, $(wc -l < "$local_deffile") lines"
        echo ""
    done
fi

# Build container images locally if requested
if [ "$BUILD_LOCAL" = true ]; then
    echo "=== BUILD PHASE ==="
    echo ""
    echo "Building container images locally..."
    echo "Warning: the full image takes about 25-40 minutes, and images take 15-40 GB of disk"
    echo ""

    if [ "$GENERATE_DOCKER" = true ]; then
        for variant in "${VARIANTS[@]}"; do
            STEP=$((STEP + 1))
            local_tag="$(docker_tag_for "$variant")"
            echo "Step $STEP: Building Docker image '$local_tag'..."
            build_docker "$variant"
            echo ""
            echo "Image information:"
            "$CONTAINER_ENGINE" images "$local_tag" --format "  Size: {{.Size}}, Created: {{.CreatedSince}}"
            echo ""
        done
    fi

    if [ "$GENERATE_SINGULARITY" = true ]; then
        for variant in "${VARIANTS[@]}"; do
            STEP=$((STEP + 1))
            local_siffile="$(sif_file_for "$variant")"
            echo "Step $STEP: Building Singularity image '$local_siffile'..."
            build_singularity "$variant"
            echo ""
            if [ -f "$local_siffile" ]; then
                echo "Singularity image information:"
                echo "  Size: $(du -h "$local_siffile" | cut -f1)"
                echo "  Location: $(pwd)/$local_siffile"
            fi
            echo ""
        done
    fi
    if [ "$PUSH_IMAGES" = true ]; then
        echo "=== PUSH PHASE ==="
        echo ""
        echo "Pushing to $REGISTRY/$REGISTRY_OWNER (tag: $IMAGE_TAG)"
        echo "If authentication fails, log in first:"
        echo "  $CONTAINER_ENGINE login $REGISTRY"
        echo "  apptainer registry login oras://$REGISTRY"
        echo ""

        if [ "$GENERATE_DOCKER" = true ]; then
            for variant in "${VARIANTS[@]}"; do
                STEP=$((STEP + 1))
                echo "Step $STEP: Pushing OCI image for '$variant'..."
                push_docker "$variant"
                echo ""
            done
        fi

        if [ "$GENERATE_SINGULARITY" = true ]; then
            for variant in "${VARIANTS[@]}"; do
                STEP=$((STEP + 1))
                echo "Step $STEP: Pushing SIF image for '$variant'..."
                push_singularity "$variant"
                echo ""
            done
        fi
    fi
else
    echo "=== GENERATION COMPLETE ==="
    echo ""
    echo "✓ Container definition files have been generated successfully"
    echo "  No images were built ('local' was not given)"
    echo ""
    echo "Build commands for the generated files:"
    if [ "$GENERATE_DOCKER" = true ]; then
        for variant in "${VARIANTS[@]}"; do
            local_dockerfile="$(dockerfile_for "$variant")"
            local_tag="$(docker_tag_for "$variant")"
            echo "  - docker build -t $local_tag -f $local_dockerfile ."
        done
    fi
    if [ "$GENERATE_SINGULARITY" = true ]; then
        for variant in "${VARIANTS[@]}"; do
            local_deffile="$(singularityfile_for "$variant")"
            local_siffile="$(sif_file_for "$variant")"
            echo "  - singularity build --fakeroot $local_siffile $local_deffile"
        done
    fi
    echo "  - or rerun this script with the 'local' argument"
    echo ""
fi

echo "=== SUMMARY ==="
echo ""
echo "✓ All requested tasks completed"
echo ""

echo "Generated files:"
if [ "$GENERATE_DOCKER" = true ]; then
    for variant in "${VARIANTS[@]}"; do
        local_dockerfile="$(dockerfile_for "$variant")"
        echo "  ✓ $local_dockerfile ($(wc -l < "$local_dockerfile") lines)"
    done
fi
if [ "$GENERATE_SINGULARITY" = true ]; then
    for variant in "${VARIANTS[@]}"; do
        local_deffile="$(singularityfile_for "$variant")"
        echo "  ✓ $local_deffile ($(wc -l < "$local_deffile") lines)"
    done
fi

if [ "$BUILD_LOCAL" = true ]; then
    echo ""
    echo "Built images:"
    if [ "$GENERATE_DOCKER" = true ]; then
        for variant in "${VARIANTS[@]}"; do
            echo "  ✓ Docker image: $(docker_tag_for "$variant")"
        done
    fi
    if [ "$GENERATE_SINGULARITY" = true ]; then
        for variant in "${VARIANTS[@]}"; do
            local_siffile="$(sif_file_for "$variant")"
            if [ -f "$local_siffile" ]; then
                echo "  ✓ Singularity image: $local_siffile"
            fi
        done
    fi
fi

echo ""
echo "Next steps:"
echo "  - Review the generated definition files before building or using them"
echo "  - Test each built container before use"
echo "  - Share the definition files to reproduce the environments elsewhere"
echo ""
echo "Completed at $(date)"
echo ""
