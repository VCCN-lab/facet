.. _afar_matlab:

AFAR (MATLAB)
=============

AFAR (Automated Facial Affect Recognition) from Carnegie Mellon University is
a MATLAB toolbox. It tracks the face with Z-Face, extracts features with FETA,
and detects 12 AUs with deep-learning models. facet runs it through the MATLAB
Engine API for Python. AFAR v1.0.0 is the main detector of Nizamoğlu, Herholz
and Dobs (2026), next to OpenFace 2.x. This page shows you how to install it,
which files it creates, how to configure it and how to cite it.

:Type: MATLAB toolbox run through the MATLAB Engine API for Python, one pass
   per video
:AUs: 12: 1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24
:Intensity scale: AU probability, 0-1
:Presence: 0/1, probability above the threshold
:Landmarks: none
:Head pose: none
:Emotion: none
:Status: experimental
:License: Carnegie Mellon University, academic or non-profit noncommercial
   research use only (see `Citation and license`_)
:Image: none; MATLAB runs on your host

Installation
------------

You need three parts on the machine that runs detection:

- **MATLAB**, with a license of your own. The paper ran MATLAB R2020a.
- **The AFAR toolbox.** Clone `AFARtoolbox
  <https://github.com/AffectAnalysisGroup/AFARtoolbox>`_ and follow its README
  to fetch the models. facet checks that the directory holds ``zface``,
  ``FETA`` and ``AU_detector``.
- **The MATLAB Engine API for Python**, installed into facet's environment
  from your MATLAB installation. Its version must match your MATLAB release.

.. code-block:: bash

   git clone https://github.com/AffectAnalysisGroup/AFARtoolbox.git
   cd <matlabroot>/extern/engines/python && uv pip install .

.. warning::

   The toolbox's license forbids redistribution. facet's images do not
   contain AFAR or MATLAB, and you install both on your host. Your use is
   subject to the license `Citation and license`_ summarizes.

Usage
-----

Name the detector ``afar_matlab`` and pass the toolbox directory:

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from facet.au_detection.api import detect_aus_from_video

         results = detect_aus_from_video(
             "clip.mp4",
             detector="afar_matlab",
             extra_params_overrides={"toolbox_path": "/path/to/AFARtoolbox"},
         )

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         facet detect video clip.mp4 --detector afar_matlab \
             --afar-toolbox /path/to/AFARtoolbox --output aus.csv

         facet detect bids --bids-dir ./data/ds-facet --detector afar_matlab \
             --afar-toolbox /path/to/AFARtoolbox

``--afar-toolbox`` works with all four ``facet detect`` commands, and with
``afar_matlab`` alone. For each video, facet starts a MATLAB session, runs the
toolbox on a temporary directory that holds only a link to the video, and
reads the toolbox's ``<stem>_au_out.mat``. For a single image, facet writes a
one-frame video and warns that the toolbox processes videos.

Outputs
-------

The toolbox reports AUs alone. For each video, ``facet detect bids`` writes
three tables under ``derivatives/facet-afar_matlab/``:

- ``desc-intensity``: the AU probability of each frame, 0-1;
- ``desc-intensityRescaled``: the same values, since the scale already ends
  at 1;
- ``desc-presence``: 1 where the probability is above the intensity
  threshold, 0 elsewhere.

No landmark, head-pose or emotion table is written.

Configuration
-------------

``AFAR_MATLAB_CONFIG`` sets ``intensity_threshold`` to 0.5. A threshold of 1.0
or above raises ``ValueError``. Its ``extra_params`` hold:

- ``toolbox_path``: the AFAR toolbox directory, which ``--afar-toolbox`` sets;
- ``output_dir``: where the toolbox writes its MAT files, a temporary
  directory by default;
- ``run_zface``, ``run_feta``, ``run_au``, ``zface_parallel``,
  ``feta_parallel``, ``save_zface_video``, ``de_identify`` and ``verbose``:
  switches facet passes to the toolbox's ``runPipeline``.

To reproduce the paper's classification from AFAR's output, see
:ref:`reproducing_publication`.

Citation and license
--------------------

The toolbox is licensed by Carnegie Mellon University for noncommercial
research use by academic and non-profit organizations. You may not
distribute it, and derivatives you create belong to the licensor. The
`full text <https://github.com/AffectAnalysisGroup/AFARtoolbox/blob/master/LICENSE>`__
asks you to cite three works when you publish results:

- Onal Ertugrul, I., Cohn, J. F., Jeni, L. A., Zhang, Z., Yin, L., & Ji, Q.
  (2019). Cross-domain AU detection: Domains, learning approaches, and
  measures. *14th IEEE International Conference on Automatic Face and
  Gesture Recognition*.
- Onal Ertugrul, I., Jeni, L. A., Ding, W., & Cohn, J. F. (2019). AFAR: A
  deep learning based tool for automated facial affect recognition. *14th
  IEEE International Conference on Automatic Face and Gesture Recognition*.
- Jeni, L. A., Cohn, J. F., & Kanade, T. (2017). Dense 3D face alignment from
  2D videos for real-time use. *Image and Vision Computing, 58*, 13-24.
  https://doi.org/10.1016/j.imavis.2016.05.009
