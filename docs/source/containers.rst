.. _containers:

================
Container images
================

This page shows you how to build and run facet in a container image with
Podman, Docker or Apptainer, and how to add a detector to an image. You build
the images from the recipes in ``containers/``: Dockerfiles for Podman and
Docker, and definition files for Apptainer and Singularity. Every image
contains facet and the environment ``uv.lock`` records. The variants differ in
the detectors they include.

Use whichever engine your machine provides. Many HPC clusters offer
`Apptainer <https://apptainer.org/>`_, formerly Singularity, and no Docker.
Apptainer builds a SIF image, a single read-only file. Each workflow below
gives the commands for the three engines in tabs, and the Apptainer commands
expect the SIF in your current directory. If your system ships
``singularity``, use it as the command name wherever this page runs
``apptainer``.

.. _image_variants:

Image variants
==============

Pick the variant with the detectors you plan to run. The table lists each
variant with the tag a local Podman or Docker build gives it, the SIF file
``generate_images.sh`` builds into ``containers/``, and its contents:

.. list-table::
   :header-rows: 1
   :widths: 12 20 20 48

   * - Variant
     - Local tag
     - SIF file
     - Contents
   * - ``base``
     - ``facet-base:local``
     - ``facet-base.sif``
     - facet, its Python dependencies, torch with the CUDA 12 runtime, and
       ``facet-install-detector``. No detectors and no model weights.
   * - ``all``
     - ``facet:local``
     - ``facet.sif``
     - The base contents and all four detectors: the OpenFace 2.x build,
       OpenFace 3.0 with its weights, PyAFAR with TensorFlow and its models,
       and py-feat's model weights.
   * - ``openface2``
     - ``facet-openface2:local``
     - ``facet-openface2.sif``
     - The base contents, OpenFace 2.x compiled from source, and dlib.
   * - ``openface3``
     - ``facet-openface3:local``
     - ``facet-openface3.sif``
     - The base contents and OpenFace 3.0 (``openface-test``) with its
       weights in ``/weights``.
   * - ``pyafar``
     - ``facet-pyafar:local``
     - ``facet-pyafar.sif``
     - The base contents, PyAFAR 4.0, TensorFlow, MediaPipe and the PyAFAR
       models.
   * - ``pyfeat``
     - ``facet-pyfeat:local``
     - ``facet-pyfeat.sif``
     - The base contents and py-feat's model weights.

Every variant runs AU detection, temporal analysis and the metrics for its own
detectors. Landmark displacement analysis works from the 3D landmarks and head
pose, which only OpenFace 2.x outputs. If you need it, use the ``all`` or
``openface2`` image.

No prebuilt image is published. You build each image yourself from a checkout
of the repository.

.. important::

   The detector images contain software under its providers' terms, which
   :ref:`detector_licenses` summarizes. Check those terms before you pass an
   image on to others.

``generate_images.sh`` pushes only the ``base`` variant to a registry. To push
any other variant, you set ``PUSH_ENCUMBERED=1``. With it, you assert that you
have permission to redistribute the detectors in that variant. The script
pushes an OCI image with its build engine, and a SIF as an ORAS artifact that
``apptainer pull`` retrieves.

.. _building-locally:

Image builds
============

``generate_images.sh`` generates the container definitions with neurodocker,
which the ``containers`` extra installs. With the ``local`` argument, the
script also builds the images. Install the extra, then generate the
definitions or build the images:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          uv pip install -e ".[containers]"

          # Generate the base and all definitions
          ./generate_images.sh docker

          # Generate and build facet-base:local and facet:local
          ./generate_images.sh docker local

          # Also generate the four single-detector definitions
          ./generate_images.sh docker detector-images

          # Generate and build all six images
          ./generate_images.sh docker detector-images local

   .. tab-item:: Docker

      .. code-block:: bash

          uv pip install -e ".[containers]"

          # Generate the base and all definitions
          ./generate_images.sh docker

          # Generate and build facet-base:local and facet:local
          CONTAINER_ENGINE=docker ./generate_images.sh docker local

          # Also generate the four single-detector definitions
          ./generate_images.sh docker detector-images

          # Generate and build all six images
          CONTAINER_ENGINE=docker ./generate_images.sh docker detector-images local

   .. tab-item:: Apptainer

      .. code-block:: bash

          uv pip install -e ".[containers]"

          # Generate the base and all definitions
          ./generate_images.sh singularity

          # Generate and build containers/facet-base.sif and containers/facet.sif
          ./generate_images.sh singularity local

          # Also generate the four single-detector definitions
          ./generate_images.sh singularity detector-images

          # Generate and build all six images
          ./generate_images.sh singularity detector-images local

With ``docker`` as the first argument, the script produces
``containers/Dockerfile.base`` and ``containers/Dockerfile``, the definition
with all four detectors. Adding ``detector-images`` produces
``containers/Dockerfile.openface2``, ``containers/Dockerfile.openface3``,
``containers/Dockerfile.pyafar`` and ``containers/Dockerfile.pyfeat`` as well.
``singularity`` produces the matching ``.def`` files, and ``both`` produces the
two sets. To see every argument, run ``./generate_images.sh help``.

The script builds a Dockerfile with Podman when Podman is installed, and with
Docker otherwise. If you have both and want Docker, set
``CONTAINER_ENGINE=docker``. Definition files are built with
``singularity build --fakeroot``, and the SIF ends up in ``containers/``.
Before an Apptainer build, see :ref:`singularity`.

Plan for time and disk before you build. The full image needs about 25 to 40
minutes to build, and the images need 15 to 40 GB of disk. With the
``overlay`` storage driver, rootless Podman stores each layer once. The
``vfs`` driver copies every layer in full. To see which driver you have, run
``podman info --format '{{.Store.GraphDriverName}}'``.

Single-image builds
-------------------

``local`` builds every definition the script generated. When you need one
image, run the engine on its definition yourself, from the repository root,
with the tag or file name the script uses:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          ./generate_images.sh docker detector-images
          podman build -t facet-pyfeat:local -f containers/Dockerfile.pyfeat .

   .. tab-item:: Docker

      .. code-block:: bash

          ./generate_images.sh docker detector-images
          docker build -t facet-pyfeat:local -f containers/Dockerfile.pyfeat .

   .. tab-item:: Apptainer

      .. code-block:: bash

          ./generate_images.sh singularity detector-images
          apptainer build --fakeroot facet-pyfeat.sif \
              containers/Singularity.pyfeat.def

For another detector image, replace ``pyfeat`` with ``openface2``,
``openface3`` or ``pyafar`` in both the tag and the file name. To build the
image of a release, check out its tag first.

On a shared machine, keep a Podman or Docker build to a set of CPUs with
``BUILD_CPUSET``, for example ``BUILD_CPUSET=0-31``. The script passes the
value to the engine as ``--cpuset-cpus``. ``BUILD_CPUSET`` has no effect on an
Apptainer build. Run that build inside a job allocation, which limits the CPUs
it sees.

.. _singularity:

SIF image builds
----------------

The repository ships the generated definitions:
``containers/Singularity.base.def``,
``containers/Singularity.def`` (all four detectors),
``containers/Singularity.openface2.def``, ``Singularity.openface3.def``,
``Singularity.pyafar.def`` and ``Singularity.pyfeat.def``. To regenerate them,
run ``./generate_images.sh singularity detector-images``. The Apptainer tabs
above build a SIF from each.

``--fakeroot`` runs the build as root inside a user namespace, while you stay
your own unprivileged user outside it. It needs a subordinate uid and gid range
for your user in ``/etc/subuid`` and ``/etc/subgid``. If your machine has no
range configured for you, build the image on a machine where you have root and
copy it across:

.. code-block:: bash

    scp /my_images/facet-openface2.sif <user>@<hpcserver.edu>:/my_images

Where ``<user>`` is your account on the cluster and ``<hpcserver.edu>`` is the
cluster's address.

.. warning::

   Apptainer bind-mounts the host's ``/tmp`` and ``/var/tmp`` into the build.
   A ``%post`` step run as real root acts on every user's files there. On a
   shared machine, build with ``--fakeroot`` and never with ``sudo``.

Apptainer keeps the build's temporary files in ``APPTAINER_TMPDIR`` and its
cache in ``APPTAINER_CACHEDIR``. If the two variables are unset, Apptainer
stores its files in ``/tmp`` and ``$HOME``, and ``generate_images.sh`` warns
you.
Point both at a local disk you own. On a network filesystem such as NFS,
``dpkg`` cannot set ownership. The build then fails part way through. Set the
variables before the build:

.. code-block:: bash

    export APPTAINER_TMPDIR=/path/to/local/scratch/apptainer-tmp
    export APPTAINER_CACHEDIR=/path/to/local/scratch/apptainer-cache

If you have already built an image with Podman, you can convert it to a SIF
without root and without recompiling OpenFace 2.x:

.. code-block:: bash

    podman save -o ~/facet-openface2.tar localhost/facet-openface2:local
    apptainer build facet-openface2.sif docker-archive://$HOME/facet-openface2.tar

The image's ``ENTRYPOINT`` becomes the SIF's runscript. The converted image
accepts the same arguments as one built from a definition.

.. _running_images:

Container runs
==============

Every image starts ``facet`` when it runs. Whatever you put after the image
name goes to facet as a subcommand and its options. To run another program
under Podman or Docker, pass ``--entrypoint``, as in
``--entrypoint /bin/bash``. In a SIF, the runscript starts ``facet``, and
``apptainer run`` hands it the arguments after the image. To get past the
runscript, use ``apptainer exec``, which runs any program in the image, or
``apptainer shell``, which opens a shell in it.

Under Podman and Docker, the image runs as its unprivileged ``facet`` user.
Whether that user can write into a mounted directory depends on the engine.
When a run produces output, pick the user option for yours:

* Rootless Podman maps the container's ``facet`` user to a subordinate uid
  that cannot write to your directories. With ``--user root``, the container
  maps to your own user and creates files you own.
* Docker creates files with the uid of the image's ``facet`` user. With
  ``--user "$(id -u):$(id -g)"``, the files belong to you.
* Apptainer runs the container as you, the calling user, and you pass no
  ``--user``. Files created in a bound directory belong to you.

Under Apptainer, you mount a host directory with ``-B`` or ``--bind``, in the
same ``<host_folder>:<container_folder>`` form as ``-v``. Which host
directories show up inside the container without a bind depends on the
cluster's configuration. Bind every directory a run uses for input or output.

.. note::

   Apptainer passes the host's environment variables into the container,
   where a host ``numpy`` or ``torch`` on ``PYTHONPATH`` shadows the image's.
   We recommend ``--cleanenv``, which keeps the host environment out. Pass
   each variable a run needs with ``--env``, the Apptainer form of ``-e``.

Here you run the ``pyfeat`` image on the publication stimuli, which you
download with ``facet dataset download --output ./data/ds-facet``. Each tab
prints the help, runs detection, runs detection on a GPU, and opens a shell:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm facet-pyfeat:local --help

          # A detection run writing derivatives into the mounted dataset
          podman run --rm --user root \
              -v "$PWD/data":/data facet-pyfeat:local \
              detect bids --bids-dir /data/ds-facet --detector pyfeat

          # With GPU access through a CDI device name
          podman run --rm --user root --device nvidia.com/gpu=all \
              -v "$PWD/data":/data facet-pyfeat:local \
              detect bids --bids-dir /data/ds-facet --detector pyfeat

          # An interactive shell
          podman run -ti --rm --entrypoint /bin/bash facet-pyfeat:local

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm facet-pyfeat:local --help

          # A detection run writing derivatives into the mounted dataset
          docker run --rm --user "$(id -u):$(id -g)" \
              -v "$PWD/data":/data facet-pyfeat:local \
              detect bids --bids-dir /data/ds-facet --detector pyfeat

          # With GPU access through the NVIDIA Container Toolkit
          docker run --rm --user "$(id -u):$(id -g)" --gpus all \
              -v "$PWD/data":/data facet-pyfeat:local \
              detect bids --bids-dir /data/ds-facet --detector pyfeat

          # An interactive shell
          docker run -ti --rm --entrypoint /bin/bash facet-pyfeat:local

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer run --cleanenv facet-pyfeat.sif --help

          # A detection run writing derivatives into the bound dataset
          apptainer run --cleanenv \
              -B "$PWD/data":/data facet-pyfeat.sif \
              detect bids --bids-dir /data/ds-facet --detector pyfeat

          # With GPU access through the host's NVIDIA driver
          apptainer run --nv --cleanenv \
              -B "$PWD/data":/data facet-pyfeat.sif \
              detect bids --bids-dir /data/ds-facet --detector pyfeat

          # An interactive shell
          apptainer shell --cleanenv facet-pyfeat.sif

Here's what's in these calls:

* ``--user`` sets the container's user, as described above. Apptainer runs
  without it.
* ``-v`` and ``-B`` mount ``./data`` at ``/data``, where facet finds the
  dataset and stores the derivatives.
* ``--device nvidia.com/gpu=all``, ``--gpus all`` and ``--nv`` give the
  container a GPU under Podman, Docker and Apptainer. The paragraphs below
  cover what each one needs.
* ``--detector pyfeat`` picks the detector. ``--detector`` defaults to
  ``openface2``. On any image other than ``openface2``, name the detector.

For GPU access under Podman, the CDI device name ``nvidia.com/gpu=all`` needs
Podman 4.1 or later and a CDI specification from the NVIDIA Container
Toolkit. You generate the specification with
``nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`` and list the names it
defines with ``nvidia-ctk cdi list``.

Under Apptainer, ``--nv`` binds the host's NVIDIA driver into the container
and needs no device specification or container toolkit. On a machine without a
GPU, the detector runs on the CPU after ``--nv`` warns you. Under a scheduler,
``--nv`` passes through the GPUs the job's allocation grants. Before a long
GPU run, check that torch in the image can reach CUDA:

.. code-block:: bash

    apptainer exec --nv --cleanenv facet-openface3.sif \
        /opt/venv/bin/python -c "import torch; print(torch.cuda.is_available())"

Before your first run with an image, make sure it works. Print facet's version
and import the detection API:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm facet-base:local --version
          podman run --rm --entrypoint python facet-base:local -c \
              "import facet.au_detection.api; print('facet ready')"

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm facet-base:local --version
          docker run --rm --entrypoint python facet-base:local -c \
              "import facet.au_detection.api; print('facet ready')"

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer run --cleanenv facet-base.sif --version
          apptainer exec --cleanenv facet-base.sif python -c \
              "import facet.au_detection.api; print('facet ready')"

.. _detector_install_in_container:

Detector installation in a container
====================================

Every image ships ``facet-install-detector``, which installs one detector from
its provider into the container's environment. Use it when you start from the
base image and want a detector without building a detector image. Call it with
the detector name and any of these options:

.. code-block:: text

    facet-install-detector <openface2|openface3|pyafar|pyfeat> [options]

    --accept-license   Accept the displayed license without the interactive
                       prompt. Required when stdin is not a terminal.
    --show-license     Print the license for a detector and exit, installing
                       nothing.
    --wheel PATH       Install PyAFAR from a local wheel; without it the
                       published release is downloaded.

Before it installs anything, the script prints the detector's license and
waits for your explicit acceptance. It appends each acceptance to
``/opt/facet-detector-licenses.txt``, a file that a committed image keeps.

The script needs root for every detector, because each one installs into
``/opt/venv`` or ``/opt``. Run as any other user, it stops before the license
prompt and records nothing. Under Apptainer, the script runs as you and stops
there as well.

To look at a license before you decide, run ``--show-license``. It works as
any user and installs nothing:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --entrypoint facet-install-detector \
              facet-base:local pyafar --show-license

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --entrypoint facet-install-detector \
              facet-base:local pyafar --show-license

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer exec --cleanenv facet-base.sif \
              facet-install-detector pyafar --show-license

After an ``openface3`` or ``pyafar`` install, the script runs
``uv sync --locked --inexact``. This returns every package ``uv.lock`` names to
its locked version and keeps the detector's own packages. For ``pyafar``, the
script then installs cuDNN 9.3, which TensorFlow needs on a GPU. For
``pyfeat``, it downloads py-feat's model weights, which the base image lacks.

Installation and commit
-----------------------

To install a detector and commit the result, you need a writable container,
which Podman and Docker provide. If you work under Apptainer,
:ref:`apptainer_detectors` lists the routes open to you. Start the container
as root, give it a name to commit it by later, and leave out ``--rm``:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run -it --name facet-detectors --user root \
              --entrypoint /bin/bash facet-base:local

   .. tab-item:: Docker

      .. code-block:: bash

          docker run -it --name facet-detectors --user root \
              --entrypoint /bin/bash facet-base:local

Inside the container, run the script with the detector you want:

.. code-block:: bash

    facet-install-detector openface3

The installation lasts as long as the container. To keep it, commit the
container from the host as an image:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman commit --change USER=facet \
              --change 'ENTRYPOINT ["/usr/local/bin/facet-entrypoint.sh"]' \
              facet-detectors localhost/facet:openface3
          podman rm facet-detectors

   .. tab-item:: Docker

      .. code-block:: bash

          docker commit --change USER=facet \
              --change 'ENTRYPOINT ["/usr/local/bin/facet-entrypoint.sh"]' \
              facet-detectors localhost/facet:openface3
          docker rm facet-detectors

Here's what the two ``--change`` options do:

* ``--change USER=facet`` restores the unprivileged user that ``--user root``
  replaced. Without it, the committed image runs as root.
* The ``ENTRYPOINT`` change restores ``facet`` as the entrypoint that
  ``--entrypoint /bin/bash`` replaced. Without it, the committed image starts
  a shell, and a SIF converted from it gets a shell as its runscript.

If you installed ``openface2``, also set ``OPENFACE_DIR`` in the commit, as the
``openface2`` image does: ``--change 'ENV OPENFACE_DIR=/opt/OpenFace'``.

Run the committed image the same way as the base image. To use it under
Apptainer, save it to an archive, convert the archive to a SIF, and run the
SIF:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --user root -v "$PWD":/work -w /work \
              localhost/facet:openface3 \
              detect video clip.avi --detector openface3

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/work -w /work \
              localhost/facet:openface3 \
              detect video clip.avi --detector openface3

   .. tab-item:: Apptainer

      .. code-block:: bash

          # From Podman; with Docker, run docker save with the same arguments
          podman save -o ~/facet-openface3.tar localhost/facet:openface3
          apptainer build facet-openface3.sif \
              docker-archive://$HOME/facet-openface3.tar

          apptainer run --cleanenv -B "$PWD":/work --pwd /work \
              facet-openface3.sif \
              detect video clip.avi --detector openface3

You can install several detectors into one container before you commit it.
Each one shows its own license prompt. ``openface2`` compiles dlib and
OpenFace 2.x and needs about 25 to 40 minutes. The others finish in a few
minutes.

The script downloads from PyPI, GitHub and the providers' model hosts. For
that, the container needs network access, which rootless Podman provides
through ``slirp4netns`` or ``pasta``. Without either, the script stops with a
message that names the missing network access. If your container has no
network, :ref:`host_detector_mount` describes a route that needs none inside
it.

A committed image is larger than one built with ``generate_images.sh``: about
6 GB more for ``pyafar``, which adds TensorFlow and the CUDA libraries. When
disk space is short, build the detector image from its definition.

.. _apptainer_detectors:

Detectors under Apptainer
-------------------------

A SIF image is read-only and has no commit. ``facet-install-detector`` cannot
install into it. Under Apptainer, you get a detector through one of these
routes:

* A detector image built from its definition, such as
  ``facet-openface3.sif``. :ref:`singularity` shows the build.
* A host installation bound into the base image, as in
  :ref:`host_detector_mount`.
* A Podman or Docker image with an installed detector, committed and
  converted to a SIF as shown above.

.. _host_detector_mount:

Host detector installations
===========================

facet looks for each detector at run time. A container can use a detector
installed on the host while the image stays as it is. Use a host installation
for a shared image or one you cannot write to, such as a SIF, or for a
container without network access. The detector's license applies to a host
installation in the same way. :ref:`detector_licenses` summarizes the terms.

OpenFace 2.x
------------

facet looks for ``/opt/OpenFace/build/bin/FeatureExtraction``. If you have an
OpenFace 2.x build on the host, mount it at ``/opt/OpenFace``:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --user root \
              -v /path/to/OpenFace:/opt/OpenFace:ro \
              -v "$PWD":/work -w /work \
              facet-base:local \
              detect bids --bids-dir /work/ds-facet --detector openface2

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --user "$(id -u):$(id -g)" \
              -v /path/to/OpenFace:/opt/OpenFace:ro \
              -v "$PWD":/work -w /work \
              facet-base:local \
              detect bids --bids-dir /work/ds-facet --detector openface2

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer run --cleanenv \
              -B /path/to/OpenFace:/opt/OpenFace:ro \
              -B "$PWD":/work --pwd /work \
              facet-base.sif \
              detect bids --bids-dir /work/ds-facet --detector openface2

The base image has none of the shared libraries an OpenFace 2.x build links
against, among them OpenCV, Boost and OpenBLAS. A mounted build runs only if it
links them statically or if you mount them along with it. To list what your
build needs, run ``ldd /path/to/OpenFace/build/bin/FeatureExtraction``. The
``openface2`` image comes with the build and its libraries.

py-feat weights
---------------

py-feat downloads its weights into its own package directory,
``/opt/venv/lib/python3.11/site-packages/feat/resources``, and ignores
``TORCH_HOME``. A host directory mounted over ``feat/resources`` hides the
files py-feat ships there, ``model_list.json`` among them, and cannot supply
the weights. To run py-feat, use the ``pyfeat`` or ``all`` image, which come
with the weights, or add them to a committed image with
``facet-install-detector pyfeat``. Under Apptainer, use the ``pyfeat`` or
``all`` SIF, or a SIF converted from a committed image.

OpenFace 3.0 and PyAFAR
-----------------------

Both are Python packages. To use them from the host, you build a virtual
environment on the host with the image's Python version, 3.11, and mount it
into the container. Create the environment and install the detectors:

.. code-block:: bash

    uv venv --python 3.11 ~/facet-detectors

    # OpenFace 3.0 and its weights
    uv pip install --python ~/facet-detectors/bin/python openface-test
    ~/facet-detectors/bin/openface download --output ~/facet-detectors/weights

    # PyAFAR, from the published wheel or a local copy of it
    uv pip install --python ~/facet-detectors/bin/python --no-deps \
        https://github.com/AffectAnalysisGroup/PyAFAR/releases/download/v4.0.0/PyAFAR_GPU-4.0-py3-none-any.whl
    uv pip install --python ~/facet-detectors/bin/python \
        "tensorflow[and-cuda]==2.19.1" "mediapipe==0.10.21" "scipy==1.11.4" \
        scikit-image lightgbm FreeSimpleGUI dlib
    ~/facet-detectors/bin/download_models
    uv pip install --python ~/facet-detectors/bin/python --no-deps \
        "nvidia-cudnn-cu12==9.3.0.75"

``dlib`` publishes no wheel on PyPI. Building it needs a C/C++ toolchain on
the host: ``build-essential``, ``cmake`` and ``pkg-config`` on Debian or
Ubuntu. The images load PyAFAR's models with ``compile=False``. Make the same
edit in the host copy:

.. code-block:: bash

    sed -i 's/load_model(model_path)/load_model(model_path, compile=False)/g' \
        ~/facet-detectors/lib/python3.11/site-packages/PyAFAR_GUI/adult_afar.py

The host environment also contains its own torch, scipy, pandas, OpenCV and
other packages the image ships, in the versions resolved on the host. On
``PYTHONPATH``, those take precedence over the image's. To keep the image's
versions, remove them from the host environment. First, save the image's
package list to ``image-packages.txt``:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --entrypoint uv facet-base:local \
              pip freeze --python /opt/venv/bin/python \
              | awk -F'[=@ ]' '$1 != "-e" {print $1}' > image-packages.txt

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --entrypoint uv facet-base:local \
              pip freeze --python /opt/venv/bin/python \
              | awk -F'[=@ ]' '$1 != "-e" {print $1}' > image-packages.txt

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer exec --cleanenv facet-base.sif \
              uv pip freeze --python /opt/venv/bin/python \
              | awk -F'[=@ ]' '$1 != "-e" {print $1}' > image-packages.txt

Then uninstall the listed packages from the host environment, with a command
that keeps cuDNN 9.3 for PyAFAR:

.. code-block:: bash

    grep -vx nvidia-cudnn-cu12 image-packages.txt \
        | xargs uv pip uninstall --python ~/facet-detectors/bin/python

Packages the host environment does not contain are skipped. Repeat the pruning
whenever you install anything else into ``~/facet-detectors``. To run a
detector from the environment, mount the environment into the base image:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --user root \
              -v ~/facet-detectors:/opt/detectors:ro \
              -v ~/facet-detectors/weights:/weights:ro \
              -e PYTHONPATH=/opt/detectors/lib/python3.11/site-packages \
              -v "$PWD":/work -w /work \
              facet-base:local \
              detect video clip.avi --detector openface3

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --user "$(id -u):$(id -g)" \
              -v ~/facet-detectors:/opt/detectors:ro \
              -v ~/facet-detectors/weights:/weights:ro \
              -e PYTHONPATH=/opt/detectors/lib/python3.11/site-packages \
              -v "$PWD":/work -w /work \
              facet-base:local \
              detect video clip.avi --detector openface3

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer run --cleanenv \
              -B ~/facet-detectors:/opt/detectors:ro \
              -B ~/facet-detectors/weights:/weights:ro \
              --env PYTHONPATH=/opt/detectors/lib/python3.11/site-packages \
              -B "$PWD":/work --pwd /work \
              facet-base.sif \
              detect video clip.avi --detector openface3

Here's what's in this call:

* ``~/facet-detectors`` is mounted at ``/opt/detectors``.
* Its weights are mounted at ``/weights``, where facet looks for OpenFace
  3.0's weights.
* ``PYTHONPATH`` puts the environment's ``site-packages`` first.

In this setup, every package the image ships comes from the image. The mounted
environment adds the detector packages and cuDNN 9.3. To run PyAFAR or
OpenFace 3.0 on the GPU under Apptainer, add ``--nv``, as in
:ref:`running_images`.

.. _container_environment:

Container environment
=====================

When you mount files into an image or debug a run, this table shows you where
things are. It lists the paths and variables set inside the images:

.. list-table:: Paths and variables inside the images
   :header-rows: 1
   :widths: 38 62

   * - Path or variable
     - Description
   * - ``/opt/venv/``
     - The Python 3.11 virtual environment, on ``PATH`` and activated by the
       entrypoint and by the SIF's runscript.
   * - ``/home/facet/facet_source/``
     - The working directory under Podman and Docker, with
       ``pyproject.toml`` and ``uv.lock``. Apptainer starts in your current
       directory when it binds it.
   * - ``/opt/OpenFace/build/bin/``
     - The OpenFace 2.x executables in the ``openface2`` and ``all`` images.
       The other images do not have this directory.
   * - ``/weights/``
     - OpenFace 3.0's weights in the ``openface3`` and ``all`` images.
   * - ``/opt/venv/lib/python3.11/site-packages/feat/resources/``
     - py-feat's model weights in the ``pyfeat`` and ``all`` images.
   * - ``/opt/facet-detector-licenses.txt``
     - The license acceptances ``facet-install-detector`` records.
   * - ``TORCH_HOME=/home/facet/.cache/torch``
     - The PyTorch hub cache.
   * - ``OPENFACE_DIR=/opt/OpenFace``
     - The OpenFace 2.x root, set in the ``openface2`` and ``all`` images.
   * - ``MPLCONFIGDIR=/tmp/matplotlib``
     - A writable Matplotlib configuration directory for any ``--user``, in
       the Docker and Podman images. The SIF images leave it unset, and
       Matplotlib uses ``~/.config/matplotlib`` in your home directory.

.. _container_troubleshooting:

Troubleshooting
===============

**Permission denied writing to a mounted directory**

The container's user cannot write to the directory. With rootless Podman, add
``--user root``. With Docker, add ``--user "$(id -u):$(id -g)"``.
:ref:`running_images` explains both. Under Podman, ``--userns=keep-id`` also
maps your user, but on some container storage locations it fails with
``make ... merged private: Permission denied``. Apptainer runs the container
as you, without ``--user``, and creates files you own in any directory you can
write to.

**facet rejects the subcommand facet**

The arguments after the image name repeat ``facet``. The image starts
``facet`` itself. Put the subcommand directly after the image name:
``facet-pyfeat:local detect bids ...``. The SIF's runscript starts ``facet``
in the same way: ``apptainer run facet-pyfeat.sif detect bids ...``.

**OpenFace binary not found, or a detector package missing**

The image does not contain the detector, as with any detector on the base
image. You can get it from a detector image, an install inside the container
or a host installation. :ref:`image_variants`,
:ref:`detector_install_in_container` and :ref:`host_detector_mount` describe
the three, and under Apptainer, :ref:`apptainer_detectors` lists the routes.
Also check the detector name: ``--detector`` defaults to ``openface2``. If you
meant another detector, name it.

**A host package shadows the image's under Apptainer**

Apptainer passes the host's environment into the container. A ``numpy`` or
``torch`` on your ``PYTHONPATH`` then takes precedence over the image's. Add
``--cleanenv``, and pass each variable the container needs with ``--env``.

**--nv warns about missing NVIDIA libraries**

The machine, or the job's allocation, has no GPU. The detector then runs on
the CPU. To use a GPU, run in an allocation that grants one. ``--nv`` has no
effect on OpenFace 2.x, which runs on the CPU.

**apptainer: command not found**

Your system ships Singularity. Use ``singularity`` as the command name in each
``apptainer`` command.

**The network namespace is not configured**

Rootless Podman has neither ``slirp4netns`` nor ``pasta``. Without network
access, ``facet-install-detector`` stops. Use a host installation, which needs
no network inside the container. :ref:`host_detector_mount` shows how.

**The image build fails while compiling**

The ``openface2`` and ``all`` builds compile dlib and OpenFace 2.x with
``make -j$(nproc)``. Many parallel jobs can exhaust memory. ``make`` follows
the build's CPU affinity. To limit it to four jobs, set ``BUILD_CPUSET=0-3``.
For an Apptainer build, request four CPUs in the job allocation the build runs
in.

**The Apptainer build fails without a subordinate uid range**

``--fakeroot`` needs a range for your user in ``/etc/subuid`` and
``/etc/subgid``. Build the image on a machine where you have root and copy it
across, as :ref:`singularity` shows. On a shared machine, do not build with
``sudo``. Apptainer binds the host's ``/tmp`` and ``/var/tmp`` into the build.
A ``%post`` step run as real root acts on every user's files there.

**The Apptainer build fails part way through, or fills the root filesystem**

Either ``APPTAINER_TMPDIR`` is on a network filesystem, where ``dpkg`` cannot
set ownership, or ``APPTAINER_TMPDIR`` and ``APPTAINER_CACHEDIR`` are unset
and Apptainer stores its files in ``/tmp`` and ``$HOME``. Set the two
variables to paths on a local disk you own, as :ref:`singularity` describes.

**OpenFace 2.x models are missing inside the image**

A download failed during the build and left the patch expert models out of
the image. ``download_models.sh`` exits successfully even when its downloads
fail. The models belong in ``/opt/OpenFace/build/bin/model/patch_experts``.
To check whether they are there, list them:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --entrypoint /bin/bash facet-openface2:local \
              -c 'ls /opt/OpenFace/build/bin/model/patch_experts/cen_patches_*.dat'

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --entrypoint /bin/bash facet-openface2:local \
              -c 'ls /opt/OpenFace/build/bin/model/patch_experts/cen_patches_*.dat'

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer exec --cleanenv facet-openface2.sif /bin/bash \
              -c 'ls /opt/OpenFace/build/bin/model/patch_experts/cen_patches_*.dat'

The image keeps ``download_models.sh`` and drops the source tree the script
downloads into. If the models are missing, run the downloader as root in a
container of the image, copy the models into the build, and commit the result:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run -it --name facet-openface2-models --user root \
              --entrypoint /bin/bash facet-openface2:local

          # inside the container
          cd /opt/OpenFace
          mkdir -p lib/local/LandmarkDetector/model/patch_experts
          bash download_models.sh
          cp lib/local/LandmarkDetector/model/patch_experts/cen_patches_*.dat \
              build/bin/model/patch_experts/
          rm -rf lib
          exit

          # on the host
          podman commit --change USER=facet \
              --change 'ENV OPENFACE_DIR=/opt/OpenFace' \
              --change 'ENTRYPOINT ["/usr/local/bin/facet-entrypoint.sh"]' \
              facet-openface2-models facet-openface2:local
          podman rm facet-openface2-models

   .. tab-item:: Docker

      .. code-block:: bash

          docker run -it --name facet-openface2-models --user root \
              --entrypoint /bin/bash facet-openface2:local

          # inside the container
          cd /opt/OpenFace
          mkdir -p lib/local/LandmarkDetector/model/patch_experts
          bash download_models.sh
          cp lib/local/LandmarkDetector/model/patch_experts/cen_patches_*.dat \
              build/bin/model/patch_experts/
          rm -rf lib
          exit

          # on the host
          docker commit --change USER=facet \
              --change 'ENV OPENFACE_DIR=/opt/OpenFace' \
              --change 'ENTRYPOINT ["/usr/local/bin/facet-entrypoint.sh"]' \
              facet-openface2-models facet-openface2:local
          docker rm facet-openface2-models

A SIF has no commit. To repair one, build it again from its definition, or
repair the Podman or Docker image and convert it as :ref:`singularity` shows.

**The build fills the disk**

Rootless Podman is using the ``vfs`` storage driver, which copies every layer
in full. ``podman info --format '{{.Store.GraphDriverName}}'`` names the
driver, and ``podman system reset`` re-initializes it. The reset removes every
local image and container. Save what you need before you reset.
