

.. _sphx_glr_auto_examples_python:

.. _examples_python:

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


.. toctree::
   :hidden:

   /auto_examples/python/plot_download_and_convert
   /auto_examples/python/plot_basic_au_detection
   /auto_examples/python/plot_batch_processing
   /auto_examples/python/plot_openface2_au_extraction
   /auto_examples/python/plot_openface3_au_extraction
   /auto_examples/python/plot_pyfeat_au_extraction
   /auto_examples/python/plot_pyafar_au_extraction
   /auto_examples/python/plot_temporal_dynamics
   /auto_examples/python/plot_displacement_analysis
   /auto_examples/python/plot_cross_detector_comparison
   /auto_examples/python/plot_au_metrics
   /auto_examples/python/plot_visualization
   /auto_examples/python/plot_reproduce_nizamoglu2026

