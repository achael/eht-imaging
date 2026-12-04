.. ehtim documentation master file, created by
   sphinx-quickstart on Tue May 16 13:37:05 2017.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

ehtim (eht-imaging)
===================

|pypi| |license| |docs| |doi|

|ci| |codecov| |ruff|

.. |pypi| image:: https://img.shields.io/pypi/v/ehtim.svg
   :target: https://pypi.org/project/ehtim/
   :alt: PyPI version

.. |license| image:: https://img.shields.io/github/license/achael/eht-imaging.svg
   :target: https://github.com/achael/eht-imaging/blob/main/LICENSE.txt
   :alt: License: GPLv3

.. |docs| image:: https://img.shields.io/badge/docs-stable-blue.svg
   :target: https://achael.github.io/eht-imaging/
   :alt: Documentation

.. |doi| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.2614008.svg
   :target: https://doi.org/10.5281/zenodo.2614008
   :alt: DOI

.. |ci| image:: https://github.com/achael/eht-imaging/actions/workflows/ci.yml/badge.svg?branch=dev-backend
   :target: https://github.com/achael/eht-imaging/actions/workflows/ci.yml
   :alt: CI

.. |codecov| image:: https://img.shields.io/codecov/c/github/achael/eht-imaging/dev
   :target: https://codecov.io/gh/achael/eht-imaging/branch/dev
   :alt: codecov

.. |ruff| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
   :target: https://github.com/astral-sh/ruff
   :alt: Code style: Ruff


Python modules for simulating and manipulating VLBI data and producing images with regularized maximum likelihood methods. This version is an early release so please raise an issue, submit a pull request, or email achael@princeton.edu if you have trouble or need help for your application.

The package contains several primary classes for loading, simulating, and manipulating VLBI data. The main classes are the :class:`Image`, :class:`Array`, and :class:`Obsdata`, which provide tools for manipulating images, simulating interferometric data from images, and plotting and analyzing these data. :class:`Movie` and :class:`Vex` provide tools for producing time-variable simulated data and observing with real VLBI tracks from .vex files. :class:`imager` is a generic imager class that can produce images from data sets in various polarizations using various data terms and regularizers.  

.. note::

    This is a pre-release of ehtim. If you have a problem please submit a pull request on the git repository and/or email achael@outlook.com


Installation
------------

The latest release (|stable_release|) requires Python 3.11 or newer. Simply install pip and run

.. code-block:: bash

    pip install ehtim

Incremental updates are developed on the `dev branch <https://github.com/achael/eht-imaging/tree/dev>`_. To use the very latest (unstable) code, checkout the dev branch, change to the main eht-imaging directory, and run:

.. code-block:: bash

    pip install .

Installing with pip will install the required libraries automatically (`numpy <http://www.numpy.org/>`_, `scipy <http://www.scipy.org/>`_, `matplotlib <http://www.matplotlib.org/>`_, `astropy <http://www.astropy.org/>`_, `finufft <https://github.com/flatironinstitute/finufft>`_, `skyfield <https://rhodesmill.org/skyfield/>`_, `h5py <http://www.h5py.org/>`_, `networkx <https://networkx.github.io/>`_, `requests <http://docs.python-requests.org/en/master/>`_, and `packaging <https://packaging.pypa.io/>`_).


Optional Dependencies
---------------------
Certain functions require packages not in the default install:

- `pandas <https://pandas.pydata.org/>`_ for the legacy ``ehtim.statistics.dataframes`` utilities and the flag-file CSV reader / scan-id binning helpers in ``Obsdata``
- `paramsurvey <https://github.com/wumpus/paramsurvey>`_ for the parameter-survey utilities in ``ehtim.survey``
- `plotly <https://plotly.com/python/>`_ for the interactive plotting module ``ehtim.plotting.interactive``

Install individually as needed:

.. code-block:: bash

    pip install pandas paramsurvey plotly

JAX and GPU imaging
-------------------
The imager can also use JAX, on the CPU or on NVIDIA GPUs. Call ``eh.set_backend('jax')`` first, which
turns on the 64-bit floats the imager needs, then pass ``use_jax=True``, or an optax optimizer such as
``optimizer='optax-lbfgs'``, to ``make_image``. The GPU pays off for large data sets; for a single
EHT-sized image the default CPU path is faster. For many images at once, such as a parameter survey,
see ``ehtim.imaging.survey_gpu.run_survey_gpu`` on the GPU, or ``ehtim.survey.run_survey``, which can
run the images in parallel on CPU cores (set ``nproc`` in ``create_params_fixed``; it needs paramsurvey).

.. code-block:: bash

    pip install "ehtim[jax]"   # JAX on CPU
    pip install "ehtim[gpu]"   # JAX with CUDA 12

Use Python 3.12 or newer for JAX if you can: the newest jax and jax-finufft no longer support Python
3.11, which stays on jax 0.10 and jax-finufft 1.3.

To use ``ttype='nfft'`` on the GPU, you also need to install jax-finufft with CUDA support by hand,
since the jax-finufft on PyPI runs only on the CPU. ``tutorials/ehtim_tutorial_jax.ipynb`` describes how.

Documentation and Tutorials
---------------------------
Documentation is  `here <https://achael.github.io/eht-imaging>`_.

Tutorial notebooks are in the `tutorials <https://github.com/achael/eht-imaging/tree/main/tutorials>`__ folder; start with ``ehtim_tutorial1.ipynb``. We'd love contributed tutorials, and requests for new ones: open an issue or a pull request.

`Slides <https://docs.google.com/presentation/d/1A0y9omYI2ueSUa6_t5reylBhw6eiLwjqDzw-HUOk8Ac/edit?usp=sharing>`__ for the included tutorial walk through the basic steps of reconstructing EHT images with the code. The slides are old, so some details may be out of date.

Scripts in the examples directory contain several older simple example workflows but have not been recently validated.  


Citation
--------------------------------
If you use ehtim in your publication, please cite `Chael+ 2018 <http://adsabs.harvard.edu/abs/2018ApJ...857...23C>`_.

The latest version is also available as a static doi on `Zenodo <https://doi.org/10.5281/zenodo.2614008>`_.


Documentation
-------------
.. toctree::
   :maxdepth: 2
   :caption: Contents:

   image
   array
   obsdata
   movie
   model
   imager
   calibration
   plotting
   scattering
   statistics
   survey
   vex



License
-------
ehtim is licensed under GPLv3. See LICENSE.txt for more details.

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
