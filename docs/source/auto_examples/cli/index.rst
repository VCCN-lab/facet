

.. _sphx_glr_auto_examples_cli:

.. _examples_cli:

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

   /auto_examples/cli/plot_cli_dataset
   /auto_examples/cli/plot_cli_basic_detection
   /auto_examples/cli/plot_cli_batch_processing
   /auto_examples/cli/plot_cli_openface2_extraction
   /auto_examples/cli/plot_cli_openface3_extraction
   /auto_examples/cli/plot_cli_pyfeat_extraction
   /auto_examples/cli/plot_cli_pyafar_extraction
   /auto_examples/cli/plot_cli_temporal
   /auto_examples/cli/plot_cli_displacement
   /auto_examples/cli/plot_cli_compare
   /auto_examples/cli/plot_cli_metrics
   /auto_examples/cli/plot_cli_visualization
   /auto_examples/cli/plot_cli_reproduce_nizamoglu2026

