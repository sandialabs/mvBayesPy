[![Build](https://github.com/sandialabs/mvBayesPy/actions/workflows/python-package.yml/badge.svg)](https://github.com/sandialabs/mvBayesPy/actions/workflows/python-package.yml)
[![PyPI version](https://badge.fury.io/py/mvBayes/.svg)](https://badge.fury.io/py/mvBayes/)

# mvBayes

![](https://raw.githubusercontent.com/sandialabs/mvBayesPy/main/logo.png)

A Python implementation of the multivariate Bayesian regression (mvBayes) framework. Decomposes a multivariate/functional response using a user-specified orthogonal basis decomposition, and then models each basis component independently using an arbitrary user-specified (univariate) Bayesian regression model. Includes prediction and plotting methods.

## Installation
------------------------------------------------------------------------------
To install off PyPi

> `pip install mvBayes`

To install the most up to date version on github
> `pip install -e .`

please see [requirements](https://github.com/sandialabs/mvBayesPy/blob/main/requirements.txt) for a list of packages `mvBayes`
depends on

------------------------------------------------------------------------------


## Examples
* [Friedman Example](https://github.com/sandialabs/mvBayesPy/blob/main/examples/friedman_demo.py) - An extension of the "Friedman function" to functional response. The Bayesian regression model here is BASS (Bayesian Adaptive Smoothing Splines, see https://github.com/lanl/pyBASS)


## References


************

Author: Gavin Q. Collins and J. Derek Tucker
Sandia National Laboratories

