#!/bin/bash
#
# facet-install-detector: install one AU detector into a running facet
# container after displaying its license terms and recording the acceptance.
#
# The facet base image carries no detector tooling. The script fetches one
# detector from its provider into the container's environment. Committing the
# container afterwards keeps the result (see --help).

set -euo pipefail

VENV=/opt/venv
VENV_PYTHON="$VENV/bin/python"
SITE_PACKAGES="$VENV/lib/python3.11/site-packages"
OPENFACE_PREFIX=/opt/OpenFace
TOOLCHAIN=(build-essential gcc g++ cmake pkg-config)
PYAFAR_WHEEL_URL=https://github.com/AffectAnalysisGroup/PyAFAR/releases/download/v4.0.0/PyAFAR_GPU-4.0-py3-none-any.whl
ACCEPTANCE_LOG=/opt/facet-detector-licenses.txt
FACET_SOURCE=/home/facet/facet_source

DETECTOR=""
ACCEPT_LICENSE=0
SHOW_LICENSE_ONLY=0
LOCAL_WHEEL=""

usage() {
    cat <<'USAGE'
Usage: facet-install-detector <detector> [options]

Detectors:
  openface2   OpenFace 2.x C++ toolkit, compiled from source (~25-40 min).
              The only detector that produces 3D landmarks and 6-DoF pose;
              landmark displacement analysis requires it.
  openface3   OpenFace 3.0 (the openface-test Python package) plus its weights.
  pyafar      PyAFAR 4.0 wheel plus TensorFlow, MediaPipe and dlib.
  pyfeat      Model weights for py-feat; the base image holds the package.

Options:
  --accept-license   Accept the displayed license without an interactive
                     prompt. Required when stdin is not a terminal.
  --show-license     Print the license summary for <detector> and exit without
                     installing anything.
  --wheel PATH       Install PyAFAR from a local wheel; without it the
                     published release is downloaded.
  -h, --help         Show this message.

Every detector writes into /opt/venv or /opt, so the container must run as
root:

  podman run -it --name facet-detectors --user root \
    --entrypoint /bin/bash facet-base:local

facet-base:local is the tag generate_images.sh gives a local build; substitute
the tag of the image in use.

Inside the container:

  facet-install-detector openface3

Then, back on the host, save the result as a new image:

  podman commit --change USER=facet \
    --change 'ENTRYPOINT ["/usr/local/bin/facet-entrypoint.sh"]' \
    facet-detectors localhost/facet:openface3
  podman rm facet-detectors

--change USER=facet restores the image's unprivileged user; without it the
committed image records the --user root override. The ENTRYPOINT change
restores facet as the entrypoint that --entrypoint /bin/bash overrode.
USAGE
}

die() {
    echo "Error: $*" >&2
    exit 1
}

parse_args() {
    [[ $# -gt 0 ]] || { usage; exit 1; }
    while [[ $# -gt 0 ]]; do
        case "$1" in
            openface2|openface3|pyafar|pyfeat)
                [[ -z "$DETECTOR" ]] || die "more than one detector given: $DETECTOR and $1"
                DETECTOR="$1"
                ;;
            --accept-license) ACCEPT_LICENSE=1 ;;
            --show-license) SHOW_LICENSE_ONLY=1 ;;
            --wheel)
                shift
                [[ $# -gt 0 ]] || die "--wheel needs a path"
                LOCAL_WHEEL="$1"
                ;;
            -h|--help) usage; exit 0 ;;
            *) die "unrecognized argument '$1'; run --help for usage" ;;
        esac
        shift
    done
    [[ -n "$DETECTOR" ]] || die "no detector given; run --help for the list"
}

# --- license summaries -------------------------------------------------------
#
# Each block summarizes the terms and links the full text, which governs.

license_openface2() {
    cat <<'TERMS'
OpenFace 2.x — Carnegie Mellon University
  "ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY"

  Licensee must be an academic institution, a non-profit organization, or an
  individual acting as such. The license covers your own noncommercial internal
  research only. It grants no right to distribute, copy, sell, rent, lease,
  sublicense or provide third parties access to the software.

  Derivatives and modifications you create become owned by the Licensor and
  must be sent to the author by email within thirty days of the publication
  date of any related publication.

  Commercial use requires a separate license from Carnegie Mellon University.

  Full text:
    https://github.com/TadasBaltrusaitis/OpenFace/blob/master/OpenFace-license.txt
TERMS
}

license_openface3() {
    cat <<'TERMS'
OpenFace 3.0 — Carnegie Mellon University
  "ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY"

  Terms parallel to OpenFace 2.x: noncommercial research use by an academic or
  non-profit Licensee, with no right to distribute or sublicense.

  The software also relies on third-party materials under their own terms,
  including RetinaFace (MIT) and the training datasets listed in Table 1 of the
  OpenFace 3.0 paper. Those terms apply in addition to this license.

  The PyPI package installed here, openface-test, carries no license metadata
  of its own; the upstream project license governs it.

  Full text:
    https://github.com/CMU-MultiComp-Lab/OpenFace-3.0/blob/main/LICENSE
TERMS
}

license_pyafar() {
    cat <<'TERMS'
PyAFAR — University of Pittsburgh, Utrecht University, University of Miami
  "ACADEMIC OR NON-PROFIT ORGANIZATION NONCOMMERCIAL RESEARCH USE ONLY"

  Licensee must be an academic institution, a non-profit organization, or an
  individual acting as such. The license covers your own noncommercial internal
  research only, with no right to distribute, copy or sublicense.

  Derivatives and modifications you create become owned by the Licensor and may
  be used only for your own noncommercial internal research.

  Full text:
    https://github.com/AffectAnalysisGroup/PyAFAR/blob/main/LICENSE
TERMS
}

license_pyfeat() {
    cat <<'TERMS'
py-feat — MIT License (code)
  Copyright (c) 2022 Jin Hyun Cheong, Tiankang Xie, Sophie Byrne, Eshin Jolly,
  Luke Chang. The package itself permits commercial use.

  The model weights this step downloads come from separate projects under their
  own licenses, which are not all MIT. img2pose, used for face detection and
  pose, is under Creative Commons Attribution-NonCommercial 4.0; its weights
  may not be used commercially.

  Weight licenses:
    RetinaFace   https://github.com/biubug6/Pytorch_Retinaface/blob/master/LICENSE.MIT
    FaceBoxes    https://github.com/cleardusk/3DDFA_V2/blob/master/LICENSE
    MTCNN        https://github.com/ipazc/mtcnn/blob/master/LICENSE
    img2pose     https://github.com/vitoralbiero/img2pose/blob/main/license.md
    Landmarks    https://github.com/cunjian/pytorch_face_landmark
    Emotion      https://github.com/phamquiluan/ResidualMaskingNetwork

  The detector models py-feat selects determine which weights are fetched.
  Review the licenses of the configured models.

  Full text:
    https://github.com/cosanlab/py-feat/blob/main/LICENSE
TERMS
}

print_license() {
    echo "-------------------------------------------------------------------"
    "license_$DETECTOR"
    echo "-------------------------------------------------------------------"
}

confirm_license() {
    print_license
    echo
    if [[ "$ACCEPT_LICENSE" == "1" ]]; then
        echo "License accepted via --accept-license."
    elif [[ -t 0 ]]; then
        local reply
        read -r -p "Type 'accept' to agree to these terms and continue: " reply
        [[ "$reply" == "accept" ]] || die "license not accepted; nothing was installed"
    else
        die "stdin is not a terminal; re-run with --accept-license to agree to these terms"
    fi
    record_acceptance
}

# Appends the acceptance to a log in /opt, which a committed image carries.
record_acceptance() {
    local stamp
    stamp="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '%s  %s  accepted by uid %s\n' "$stamp" "$DETECTOR" "$EUID" >> "$ACCEPTANCE_LOG"
    chmod a+r "$ACCEPTANCE_LOG"
}

# --- preconditions -----------------------------------------------------------

require_root() {
    [[ "$EUID" -eq 0 ]] || die "installing $DETECTOR writes to $VENV and /opt, which need root.
Start the container with --user root, for example:
  podman run -it --name facet-detectors --user root --entrypoint /bin/bash <image>"
}

require_network() {
    local probe="${1:-https://pypi.org/simple/}"
    curl -sfI --max-time 20 "$probe" >/dev/null 2>&1 && return 0
    [[ "$DETECTOR" != "pyfeat" ]] || die "no network access from this container; $probe is unreachable.
py-feat downloads its model weights into its package directory, which a host
mount cannot supply. Use the pyfeat image, which carries the weights."
    die "no network access from this container; $probe is unreachable.
Rootless podman needs slirp4netns or pasta for container networking. Without
either, install the detector on the host and mount it into the container, as the
'Host detector installations' section of the facet documentation describes."
}

toolchain_install() {
    echo "==> Installing the C/C++ toolchain"
    apt-get update -qq
    apt-get install -y -q --no-install-recommends "${TOOLCHAIN[@]}"
}

toolchain_remove() {
    echo "==> Removing the C/C++ toolchain"
    apt-get remove --purge -y "${TOOLCHAIN[@]}"
    rm -rf /var/lib/apt/lists/*
}

# --- installers --------------------------------------------------------------

install_openface2() {
    require_network https://github.com/
    [[ ! -x "$OPENFACE_PREFIX/build/bin/FeatureExtraction" ]] ||
        die "OpenFace 2.x is already installed at $OPENFACE_PREFIX"
    echo "==> Installing OpenFace 2.x build dependencies"
    apt-get update -qq
    apt-get install -y -q --no-install-recommends \
        "${TOOLCHAIN[@]}" git wget tar bzip2 \
        libjpeg-dev libtiff5-dev libpng-dev \
        libavcodec-dev libavformat-dev libswscale-dev libv4l-dev \
        liblapacke-dev libopenblas-dev libgtk2.0-dev \
        libboost-all-dev libtbb-dev libopencv-dev
    build_dlib
    build_openface2
    link_openface2_binaries
    toolchain_remove
    export_openface2_env
}

# Sets OPENFACE_DIR in the facet user's .bashrc, which interactive shells read.
# Non-interactive runs of a committed image need
# "podman commit --change ENV OPENFACE_DIR=...". The wrappers on PATH locate the
# binaries in both cases.
export_openface2_env() {
    local bashrc=/home/facet/.bashrc
    grep -q 'OPENFACE_DIR' "$bashrc" 2>/dev/null && return 0
    echo "export OPENFACE_DIR=$OPENFACE_PREFIX" >> "$bashrc"
    chown facet "$bashrc"
}

build_dlib() {
    echo "==> Building dlib 19.24"
    mkdir -p /opt/build
    wget -q -O /opt/build/dlib.tar.bz2 http://dlib.net/files/dlib-19.24.tar.bz2
    tar xf /opt/build/dlib.tar.bz2 -C /opt/build
    mkdir -p /opt/build/dlib-19.24/build
    cd /opt/build/dlib-19.24/build
    cmake -D CMAKE_BUILD_TYPE=RELEASE ..
    cmake --build . --config Release
    make install
    ldconfig
    rm -rf /opt/build
}

build_openface2() {
    echo "==> Building OpenFace 2.x (this takes a while)"
    git clone --depth 1 https://github.com/TadasBaltrusaitis/OpenFace.git "$OPENFACE_PREFIX"
    cd "$OPENFACE_PREFIX"
    bash download_models.sh
    mkdir -p build
    cd build
    cmake -D CMAKE_BUILD_TYPE=RELEASE ..
    make -j"$(nproc)"
    rm -rf "$OPENFACE_PREFIX/.git"
}

# Writes one wrapper per executable into $VENV/bin, where facet's shutil.which
# lookup finds it. Each wrapper execs the built executable, and model lookup
# stays relative to the build directory.
link_openface2_binaries() {
    echo "==> Exposing the OpenFace 2.x executables on PATH"
    local name
    for name in FeatureExtraction FaceLandmarkImg FaceLandmarkVidMulti; do
        [[ -x "$OPENFACE_PREFIX/build/bin/$name" ]] || die "expected build output $name is missing"
        printf '#!/bin/bash\nexec %s/build/bin/%s "$@"\n' "$OPENFACE_PREFIX" "$name" \
            > "$VENV/bin/$name"
        chmod a+rx "$VENV/bin/$name"
    done
}

install_openface3() {
    require_network
    echo "==> Installing openface-test"
    uv pip install --python "$VENV_PYTHON" openface-test
    echo "==> Downloading OpenFace 3.0 weights"
    "$VENV/bin/openface" download --output /weights
    require_openface3_weights
    dereference_weights
    resync_locked_environment
    clear_caches
}

# OpenFace3Detector loads these three files from /weights.
require_openface3_weights() {
    local f
    for f in Alignment_RetinaFace.pth Landmark_98.pkl MTL_backbone.pth; do
        [[ -e "/weights/$f" ]] || die "openface download wrote no /weights/$f"
    done
}

# Replaces each downloaded weight symlink with a copy of its target. The
# symlinks point into a cache that podman commit does not capture.
dereference_weights() {
    cd /weights
    local f
    for f in *.pkl *.pth; do
        [[ -L "$f" ]] || continue
        cp -L "$f" "$f.tmp"
        mv "$f.tmp" "$f"
    done
    find /weights -maxdepth 1 -type f -exec chmod a+r {} +
}

install_pyafar() {
    local wheel="$PYAFAR_WHEEL_URL"
    # TensorFlow, MediaPipe and dlib come from PyPI whichever wheel is used.
    require_network
    if [[ -n "$LOCAL_WHEEL" ]]; then
        [[ -f "$LOCAL_WHEEL" ]] || die "wheel not found: $LOCAL_WHEEL"
        wheel="$LOCAL_WHEEL"
    else
        require_network https://github.com/
    fi
    # dlib publishes no wheel on PyPI, so pip compiles it and needs a toolchain.
    toolchain_install
    echo "==> Installing PyAFAR and its dependencies"
    uv pip install --python "$VENV_PYTHON" --no-deps "$wheel"
    uv pip install --python "$VENV_PYTHON" \
        "tensorflow[and-cuda]==2.19.1" "mediapipe==0.10.21" "scipy==1.11.4" \
        scikit-image lightgbm FreeSimpleGUI dlib
    echo "==> Downloading PyAFAR models"
    "$VENV/bin/download_models"
    toolchain_remove
    patch_pyafar_model_loading
    resync_locked_environment
    pin_tensorflow_cudnn
    register_nvidia_libraries
    clear_caches
}

# torch pins cuDNN 9.1, which TensorFlow 2.19.1 rejects on a GPU. The function
# runs after the locked re-sync, which restores 9.1.
pin_tensorflow_cudnn() {
    echo "==> Installing the cuDNN release TensorFlow needs"
    uv pip install --python "$VENV_PYTHON" --no-deps "nvidia-cudnn-cu12==9.3.0.75"
}

# Patches PyAFAR to load its models with compile=False. The saved models carry
# no compiled training configuration, and loading them with compile=True fails.
patch_pyafar_model_loading() {
    local target="$SITE_PACKAGES/PyAFAR_GUI/adult_afar.py"
    [[ -f "$target" ]] || die "expected PyAFAR file not found: $target"
    sed -i 's/load_model(model_path)/load_model(model_path, compile=False)/g' "$target"
}

register_nvidia_libraries() {
    find "$SITE_PACKAGES/nvidia" -name lib -type d > /etc/ld.so.conf.d/nvidia-pip.conf
    ldconfig
}

# py-feat writes its weights into its own package directory inside $VENV.
install_pyfeat() {
    require_network
    "$VENV_PYTHON" -c "import feat" ||
        die "the py-feat package is missing from $VENV; this image is not a facet image"
    echo "==> Downloading py-feat model weights"
    "$VENV_PYTHON" -c "from feat import Detector; Detector()"
}

# A detector's uv pip install changes the versions of packages the lock pins:
# openface-test pins tqdm, TensorFlow pins the CUDA libraries. The sync returns
# them to the locked versions, as the image build does. --inexact keeps the
# detector's own packages.
resync_locked_environment() {
    echo "==> Restoring facet's locked environment"
    [[ -f "$FACET_SOURCE/uv.lock" ]] || die "the lock file $FACET_SOURCE/uv.lock is missing"
    (cd "$FACET_SOURCE" &&
        UV_PROJECT_ENVIRONMENT="$VENV" UV_PYTHON_INSTALL_DIR=/opt/uv-python \
            uv sync --locked --inexact --no-cache --extra dev --extra gpu --extra notebook)
}

clear_caches() {
    # Removes root's uv and pip caches and leaves /tmp untouched; under
    # Apptainer, /tmp is the host's directory.
    rm -rf /root/.cache/uv /root/.cache/pip
}

# Packages installed by root must stay readable for the image's facet user.
finalize_permissions() {
    echo "==> Restoring read permissions for the facet user"
    chmod -R a+rX "$VENV"
    [[ ! -d "$OPENFACE_PREFIX" ]] || chmod -R a+rX "$OPENFACE_PREFIX"
}

print_save_instructions() {
    local commit_cmd="podman commit --change 'ENTRYPOINT [\"/usr/local/bin/facet-entrypoint.sh\"]' --change USER=facet"
    if [[ "$DETECTOR" == "openface2" ]]; then
        commit_cmd="$commit_cmd --change 'ENV OPENFACE_DIR=$OPENFACE_PREFIX'"
    fi
    commit_cmd="$commit_cmd CONTAINER localhost/facet:$DETECTOR"
    cat <<EOF

$DETECTOR is installed in this container.

Committing the container writes the install into an image. On the host, run
the following, with CONTAINER replaced by the name given to podman run --name:

  $commit_cmd
  podman rm CONTAINER

--change USER=facet restores the unprivileged user that --user root overrode
for the install; without it the committed image runs as root.

The saved image runs like the base image:

  podman run --rm -it localhost/facet:$DETECTOR \\
    detect video clip.avi --detector $DETECTOR

The accepted license is recorded in $ACCEPTANCE_LOG.
EOF
}

main() {
    parse_args "$@"
    if [[ "$SHOW_LICENSE_ONLY" == "1" ]]; then
        print_license
        exit 0
    fi
    require_root
    confirm_license
    "install_$DETECTOR"
    finalize_permissions
    print_save_instructions
}

main "$@"
