.. _examples_index:

Examples gallery
================

This gallery shows you how to run each part of facet on the publication
stimuli and what each part produces. It covers twelve topics twice, once
through the Python API and once through the ``facet`` command line. The two
examples of a topic use the same data and draw the same first figure.

.. note::

   Before you run the gallery, download the publication stimuli as
   :ref:`examples_data` describes, and build the detector images as
   :ref:`examples_images` describes.

.. _examples_data:

Data
----

Every example works from the publication stimuli in
``examples/data/ds-facet``. Fetch them from Zenodo before you run one:

.. code-block:: bash

    facet dataset download --output examples/data/ds-facet

The directory is outside version control. If you already have a copy of the
dataset, a symlink to it works as well.

The analysis examples use the derivatives under
``examples/data/ds-facet/derivatives/``, which the detector examples generate.
The gallery runs the detector examples first. To run an analysis example on
its own, generate the OpenFace 2.x derivatives first with the detector image of
your container engine:

.. tab-set::

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer run --nv --cleanenv --bind "$PWD/examples/data":/data \
              examples/containers/facet-openface2.sif \
              detect bids --bids-dir /data/ds-facet --detector openface2

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm --user root \
              -v "$PWD/examples/data":/data localhost/facet-openface2:local \
              detect bids --bids-dir /data/ds-facet --detector openface2

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm --user "$(id -u):$(id -g)" \
              -v "$PWD/examples/data":/data facet-openface2:local \
              detect bids --bids-dir /data/ds-facet --detector openface2

py-feat needs no image. Generate its derivatives with:

.. code-block:: bash

    facet detect bids --bids-dir examples/data/ds-facet --detector pyfeat

.. _examples_images:

Detector images
---------------

py-feat installs with facet. OpenFace 2.x, OpenFace 3.0 and PyAFAR run from
detector images that you build locally from the recipes in this repository.
See :ref:`detector_licenses` for a summary of their license terms.

The container examples run Apptainer and look for SIF images in
``examples/containers/``. Build the images there before you run the
examples. For the OpenFace 2.x image, run:

.. code-block:: bash

    ./generate_images.sh singularity detector-images
    apptainer build examples/containers/facet-openface2.sif \
        containers/Singularity.openface2.def

If you built the OCI image with Podman or Docker, convert it to a SIF.
Converting needs no recompilation of OpenFace 2.x:

.. code-block:: bash

    podman save -o "$HOME/facet-openface2.tar" localhost/facet-openface2:local
    apptainer build examples/containers/facet-openface2.sif \
        "docker-archive://$HOME/facet-openface2.tar"

With Docker, run ``docker save`` with the same arguments. For the other two
images, run the same commands with ``openface3`` and ``pyafar``.
``examples/containers/`` is outside version control. If your images sit in
another directory, a symlink to it works as well.

Podman and Docker run the OCI images that the ``containers/Dockerfile.*``
recipes build, as :ref:`containers` describes. To pass a GPU in, add
``--device nvidia.com/gpu=all`` under Podman, ``--gpus all`` under Docker or
``--nv`` under Apptainer.
