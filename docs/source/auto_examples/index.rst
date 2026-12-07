:orphan:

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


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>


Python examples
---------------

These examples run facet from its Python API: the detectors, the analyses
that work from their derivatives, and the plotting functions. Where a
``facet`` command does the same, each example names it.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example shows you the three ways facet gives you a dataset: download the publication stimuli from Zenodo, create an empty BIDS project, or convert a directory of videos into a dataset. Start here, because every other example needs a dataset.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_download_and_convert_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_download_and_convert`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Data: publication stimuli and BIDS datasets</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs py-feat over one clip, a frame range of it and three still frames, and keeps the results in memory. If you are new to facet, start here.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_basic_au_detection_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_basic_au_detection`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Detection: single video and images</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs a detector over many videos at once, through the directory route, the BIDS route and a loop over the single-video API. Use it when you have a folder of clips or a whole dataset to process.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_batch_processing_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_batch_processing`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Detection: batch processing and performance</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs OpenFace 2.x over a BIDS dataset and loads its derivatives. Use it when you need 3D landmarks and 6-DoF head pose. Displacement analysis starts from these, and only OpenFace 2.x provides them.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_openface2_au_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_openface2_au_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">OpenFace 2.x: AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs OpenFace 3.0 over a BIDS dataset and loads its derivatives. Use it when you want action units, emotion and head pose from one deep-learning model.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_openface3_au_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_openface3_au_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">OpenFace 3.0: AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example shows you how to run py-feat over a BIDS dataset and load its derivatives. Use it when you want a detector that needs no container.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_pyfeat_au_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_pyfeat_au_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">py-feat: AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs PyAFAR over a BIDS dataset and loads its derivatives. Use it when you need occurrence probabilities, or AU24, the lip pressor, which no other detector here reports.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_pyafar_au_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_pyafar_au_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">PyAFAR: AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example analyzes an AU timeseries: when the action unit starts and stops, where it peaks, how fast it moves and what shape the activation has. It also relates two action units across time lags.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_temporal_dynamics_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_temporal_dynamics`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Analysis: temporal dynamics</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example measures how much each landmark of the publication stimuli moves once the motion of the head is taken out, and checks whether that motion agrees across avatars and lands where each action unit should move the face.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_displacement_analysis_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_displacement_analysis`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Analysis: landmark displacement</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example measures how closely OpenFace 2.x and py-feat agree on the same clips, action unit by action unit, without a ground truth.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_cross_detector_comparison_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_cross_detector_comparison`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Analysis: cross-detector comparison</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example scores OpenFace 2.x against a known ground truth, per action unit and over all action units at once, and measures how closely it agrees with py-feat.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_au_metrics_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_au_metrics`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Analysis: ground-truth scoring</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example draws each AU figure facet makes, for Ada&#x27;s AU12 clip of the publication stimuli and for the whole dataset.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_visualization_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_visualization`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Visualization: AU figures</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example reproduces the analyses, statistics and figures of Nizamoğlu, Herholz and Dobs (2026) with facet functions, and compares each result with the results of the study&#x27;s own analysis code.">

.. only:: html

  .. image:: /auto_examples/python/images/thumb/sphx_glr_plot_reproduce_nizamoglu2026_thumb.png
    :alt:

  :doc:`/auto_examples/python/plot_reproduce_nizamoglu2026`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Reproducing the publication</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


Command-line examples
---------------------

These examples cover the same twelve topics through the ``facet`` console
script and show you the output of each command. The OpenFace 2.x, OpenFace
3.0 and PyAFAR examples run the detector inside its image under Apptainer.
The same commands run under Podman or Docker, as :ref:`examples_data` shows.
The detection examples cover one of the four subjects, and the Python
examples cover all four.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example shows you the three subcommands of facet dataset:">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_dataset_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_dataset`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: publication stimuli and BIDS datasets</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs facet detect video and facet detect images with py-feat over one clip, a frame range of it and three still frames. If you work from the command line and are new to facet, start here.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_basic_detection_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_basic_detection`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: single video and images</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs a detector over many videos with one command, through facet detect directory and facet detect bids. Use it when you have a folder of clips or a whole dataset to process.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_batch_processing_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_batch_processing`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: batch processing and performance</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs OpenFace 2.x over a BIDS dataset from the command line. Use it when you need 3D landmarks and 6-DoF head pose, the inputs of displacement analysis that only OpenFace 2.x provides.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_openface2_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_openface2_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: OpenFace 2.x AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs OpenFace 3.0 over a BIDS dataset from the command line. Use it when you want action units, emotion and head pose from one deep-learning model.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_openface3_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_openface3_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: OpenFace 3.0 AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example shows you how to run py-feat over a BIDS dataset from the command line. Use it when you want a detector that needs no container.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_pyfeat_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_pyfeat_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: py-feat AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs PyAFAR over a BIDS dataset from the command line. Use it when you need occurrence probabilities, or AU24, the Lip Pressor, which no other detector here reports.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_pyafar_extraction_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_pyafar_extraction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: PyAFAR AU detection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs facet analyze temporal on the publication stimuli for AU6 and AU12. You find out when each action unit starts and stops, where it peaks and what shape the activation has, for Ada&#x27;s AU12 clip and for the whole dataset.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_temporal_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_temporal`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: temporal dynamics</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs facet analyze displacement on the publication stimuli and looks at the tables, heatmaps and group summary it creates.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_displacement_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_displacement`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: landmark displacement</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example measures how closely OpenFace 2.x and py-feat agree, action unit by action unit, over every clip both processed, with facet analyze compare.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_compare_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_compare`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: cross-detector comparison</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example scores the OpenFace 2.x derivatives against a known ground truth with facet analyze metrics and draws the per-AU scores it computes.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_metrics_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_metrics`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: ground-truth scoring</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example runs the three analyses that create figures from the command line and displays one figure of each, for Ada&#x27;s AU12 clip where a figure belongs to a clip.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_visualization_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_visualization`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: AU figures</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This example reproduces the analyses, statistics and figures of Nizamoğlu, Herholz and Dobs (2026) from the videos on: it downloads the publication stimuli, runs the detectors, fetches the rig ground truth, and sets each result next to the paper&#x27;s.">

.. only:: html

  .. image:: /auto_examples/cli/images/thumb/sphx_glr_plot_cli_reproduce_nizamoglu2026_thumb.png
    :alt:

  :doc:`/auto_examples/cli/plot_cli_reproduce_nizamoglu2026`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Command line: reproducing the publication</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /auto_examples/python/index.rst
   /auto_examples/cli/index.rst


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: auto_examples_python.zip </auto_examples/auto_examples_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: auto_examples_jupyter.zip </auto_examples/auto_examples_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
