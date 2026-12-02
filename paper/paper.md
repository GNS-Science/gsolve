---
title: 'gSolve - a python package for processing gravity data from terrestrial relative gravity meters'
tags:
  - Python
  - gravity
  - geophysics
  
authors:
  - name: Adrian Benson
    orcid: 0000-0003-1428-3016
    affiliation: 1
  - name: Craig Miller
    orcid: 0000-0001-8499-0352
    affiliation: 1 
  - name: Alison Kirkby
    orcid: 0000-0003-1361-440X
    affiliation: 1
  - name: Aleksandr Spesivtsev
    orcid:
    affiliation: 1
  - name: Vaughan Stagpoole
    orcid: 0000-0002-2878-1238
    affiliation: 1

affiliations:
 - name: Earth Sciences New Zealand
   index: 1
date: 3 November 2026
bibliography: paper.bib
---

# Summary
`gSolve` is an open-source software written in Python 3. The purpose of `gSolve` is to process raw data collected using terrestrial relative or absolute gravity meters for mapping and time-varying applications, through to products that are useful for geophysical interpretation such as complete Bouguer anomaly.  This software is a complete rewrite of a previous Python 2 GUI-based version [@MCCUBBINE2018a] which itself was a rewrite of Fortran code originally called DSolve [@WOODWARD1984].

# Statement of Need
Gravity data collected using relative or absolute terrestrial gravity meters provides valuable information on the density structure of the subsurface and are useful for many Earth science applications including mineral and geothermal exploration, volcanology, engineering geology, hydrogeology and geological mapping.  Measurements of gravity change over time are useful for geothermal, oil and gas, hydrology and volcanology applications.  Processing data from terrestrial relative gravity meters such as Scintrex CG series instruments or LaCoste and Romberg G and D meters requires several steps to convert the relative gravity measurements to "reduced" data that can be analysed for its geoscientific purpose.  `gSolve` provides a modular system to undertake network adjustments and apply corrections including Earth tide, ocean tide loading and terrain correction to calculate free-air, simple and complete Bouguer anomalies.  A point of difference from other tools, including the earlier GUI-based versions of `gSolve` is that they lack the flexibility in handling non-standard data.  `gSolve` is designed as a modular application toolkit for users to construct simple and repeatable gravity processing workflows for their data. This approach allows a simple workflow to comprise only a few lines of code, while providing the flexibilty to create customised flows and further integrate them with other tools such as Python-based geophysical modelling codes, allowing a complete Python-based workflow from raw data to final model.
 
# State of the field
Several tools exist for processing raw relative terrestrial gravity data through to a network adjusted solution.  Fewer tools process the data through to complete Bouguer anomalies, including terrain corrections.  Prior to beginning the rewrite we undertook an extensive comparison study of available tools [@KIRKBY2023], summarised here.  

`Gtools` [@BATTAGLIA2022] is an open-source Matlab package from the USGS designed for time-varying measurements that computes the drift-corrected network adjustment and includes ocean tide loading.  `GSAdjust` [@KENNEDY2020a] is a Python tool, also from USGS, with a graphical user interface which computes the drift-corrected network adjustment.  `CG6TOOL` [@CG6TOOL]  is developed by the International Gravimetric Bureau and is the latest version of a series of software applications that supports Scintrex gravimeter data, beginning with CG3TOOL. It is written in Java and runs on both Linux and Windows platforms.  `CG6TOOL` [@CG6TOOL] carries out daily corrections including earth tides, drift by least-squares adjustment of repeated sites, station height adjustment using a free air gradient, and network adjustment.

Terrain correction computations (required for complete Bouguer anomaly) are typically only found in commercial software (e.g. Oasis Montaj or Intrepid), or are stand alone programmes in other free software, for example `TOPOSk` [@ZAHOREC2017a], requiring manual integration with other software to produce the final anomalies.

# Software design
`gSolve`'s design philosophy is based on the following core principles: (1) A modern object oriented, user-friendly API, that (2) meets open source standards for documentation and testing.  We deliberately moved to an object-oriented API from the previous GUI version and rewrote all functions.

An important design decision is that where solutions to components of `gSolve` already exist, we chose to utilize them rather than rewrite our own.  For example, to implement the ETERNA tidal model we utilized `pygtide`[@pygtide], whilst for providing ocean tide loading values we incorporated `pyhardisp`[@pyhardisp].  Normal gravity is calculated using `Boule` [@Boule] with a choice of ellipsoids available.  Likewise for terrain corrections we use the underlying functionality of `Harmonica` [@Harmonica] which efficiently computes the gravity response of a prism.

The software is built around a series of classes illustrated in \autoref{fig:diagram}.  A base class `GSolveParameters` stores parameters related to the `GSolveTable` derived classes. The `GravityObservations` class handles raw data loading and applying calibration, tide and ocean loading corrections.  The `GravitySites` class stores gravity location meta data while the `ReferenceGravity` class handles data from absolute gravity reference stations.  The `GravitySurvey` class combines observation and site information and performs least squares adjustments using the algorithm of Reilly [@REILLY1970] with the choice of three solving methods.  The `TerrainCorrectionParameters` class stores parameters for computing terrain corrections for a single correction zone, while the `TerrainCorrectionData` class stores terrain correction outputs and parameters. `GravityCorrectionParameters` stores parameters for normal gravity and anomaly calculations.  The `GSolveReport` class is for summarizing and reporting results of gSolve network adjustment, correction and anomaly calculations.  All outputs can be saved as Excel workbooks with extensive meta data on the processing parameters used.

Future work will streamline data entry classes to be similar to the Scintrex class, making data loading more modular.

![Diagram illustrating `gSolve` class architecture and processing flow. \label{fig:diagram}](gsolve_architecture.png)

Full `gSolve` documentation is available [here](https://gns-science.github.io/gsolve/).

# Research impact statement
From its original release in 1984 `gSolve` has been used in numerous scientific papers as well as many unpublished or commercial reports. The most recent prior version of `gSolve` [@MCCUBBINE2018a] was widely used in the literature. The current version replaces [@MCCUBBINE2018a] and is used in current and future scientific research. Recently the new API version of gSolve has been used in papers by [@MILLER2022], [@LUTHFIAN2023], [@MILLER2025a], and was used to compute terrain correction values for the New Zealand national gravity database consisting of 48000 records.  `gSolve` continues to be used in confidential commercial reports by geothermal and resource exploration companies.

# Benchmarks and validation
`gSolve` is tested against many other open source and proprietary tools.  A full comparison of gSolve and other tools is available from [@KIRKBY2023].  Comparison of terrain corrections between gSolve, TOPOSk and Oasis Montaj show agreement at sub mGal level with differences attributed to different methods between codes.  Comparison of network adjustment against tools that use least squares adjustment, e.g. GSAdjust, Gtools shows agreement within a few 10s of $\mu$Gal with differences attributed to handling of drift and repeat measurements.  A comprehensive test suite included in the package includes benchmark results to ensure code changes reproduce the expected values.

# Features
`gSolve` is written in Python 3 and provides API based functionality.  Pandas data frames are utilised for input/output, storage and data manipulation, meaning that additional calculations not provided by gSolve (such as the differencing of time varying surveys) are easily possible.  

  * **Data import**: `gSolve` can read instrument files from Scintrex CG6 meters as well as from manually read or "Nomad" files from La Coste and Romberg G or D meters.  Non-standard files with appropriately labelled columns can be imported using read functions.  For manually read LaCoste and Romberg meters a meter calibration file is required to convert unitless dial measurements to gravity in mGal.

  * **Network adjustment**: `gSolve` uses the algorithm of [@REILLY1970] for network adjustment with options for unconstrained, decoupled, or constrained least squares solutions using either a loop-based or "all-data" approach.  Reference or absolute gravity values used in the network adjustment are provided separately to the measured relative gravity measurements.

  * **Earth tide and ocean tide loading**: Earth tide corrections are applied using either Longman or ETERNA tide correction models [@pygtide].  Ocean tide loading corrections can be computed using the `pyhardisp` functions or read from pre-computed results from other software e.g. Quick Tide Pro.

  * **Gravity corrections and anomalies**: `gSolve` calculates free-air, simple Bouguer and complete Bouguer anomalies. Free air, atmospheric, Bouguer slab, and spherical Bouguer slab corrections are computed using formula from [@HINZE2005].  Terrain corrections leverage Harmonica [@Harmonica] for rapid calculation of the topographic or bathymetric effect using a prism based approach.

  * **Data export**: Results tables for observations, sites, corrections and anomalies can be written to a multi-sheet excel spreadsheet where all meta-data for each processing step is included.  Output solutions include the adjusted gravity value with its standard deviation, standard error and variance, along with the drift rate.

  * **Visualisation**: Plots of network adjustment residuals as time-series or cumulative density functions are provided, along with drift curve plots.  A network map visualising loops can be made.

# Acknowledgements
`gSolve` development was supported by the New Zealand Ministry of Business, Innovation and Employment (MBIE) through the Strategic Realignment and Retraining programme (Strategic Science Investment Fund, contract C05X1702)

# AI usage disclosure.
Generative AI was used to write some unit tests and facilitate debugging and all output has been manually verified.  All original code was written manually.

# References

