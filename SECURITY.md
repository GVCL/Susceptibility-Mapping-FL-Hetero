# Security Policy

## Supported Versions

This is a research codebase without formal version releases; security fixes
are applied to the `main` branch only.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, unsafe deserialization,
path traversal, or arbitrary code execution triggered by processing untrusted
input data), please **do not** open a public issue. Instead:

1. Open a [private security advisory](../../security/advisories/new) on GitHub, or
2. Contact the maintainers directly with a description of the issue, steps to
   reproduce, and its potential impact.

We aim to acknowledge reports within a few business days and will work with
you to understand and address the issue before any public disclosure.

## Scope Notes

This pipeline reads geospatial files (shapefiles, rasters) and loads
pickled/joblib model artifacts. As with any code that deserializes files,
only run it against data and model files from sources you trust.
