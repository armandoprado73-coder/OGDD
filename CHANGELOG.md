# Changelog

All notable changes to this project will be documented in this file.

The format is based on:

https://keepachangelog.com/

This project follows Semantic Versioning.

---

# [0.1.0a3] - 2026-12-08

## Changed

- Present one MCD transverse Y result as magnitude and patient-side direction
  in the diagnosis panel, result tree, PDF and CSV. Average the signed
  transverse components of both condyles before taking the magnitude.
- Keep sagittal X and vertical Z per condyle. CSV replaces right_y/left_y
  with transverse_y_magnitude and transverse_y_direction and records the
  bilateral aggregation method in its metadata.

## Verified

- Preserve stored anatomical vectors, rigid RC–MIC transforms, 3D distances
  and registration errors.
- Check the Balkwill–Bonwill plane angle and mesh/condyle distances during
  hinge opening at multiple configured angles.
- Retain two-page visual PDF reports and installer lifecycle checks.

---

# [0.1.0a2] - 2026-11-26

## Changed

- RC–MIC clinical results now use the AD2 MCD convention: X sagittal
  (+anterior), Y transverse (+patient right), Z vertical (+inferior).
- The diagnosis panel, result-tree tooltips, PDF and CSV use the same
  conversion. CSV exports identify their convention as AD2_MCD.
- Existing studies retain their anatomical geometry and stored vectors;
  displacement magnitudes and registration results are unchanged.

## Fixed

- Preserve the PDF pagination correction for consistent two-page visual
  reports on Windows and Linux.

---

# [0.1.0-alpha] - 2026-07-18

## Added

### Project Foundation

- Initial creation of OGDD (Open Geometry for Digital Dentistry).
- Established open-source project structure.
- Added MIT License.
- Added initial project documentation.

### Architecture

- Defined OGDD as an independent computational geometry SDK.
- Established separation between:
  - OGDD Core
  - Blender Integration
  - Future visualization environments.

### Development Environment

- Added modern Python packaging using `pyproject.toml`.
- Defined Python >= 3.11 requirement.
- Added NumPy as the first numerical dependency.

### Design Decisions

- Adopted Blender 4.5 LTS as the initial visualization platform.
- Decided that Blender will not be a dependency of the computational core.
- Established NumPy-based vectorized geometry representation.
- Chosen MIT License for maximum openness and collaboration.

---

# [Unreleased]

## Planned

### Core Geometry

- Mesh data structure.
- Vertex and face representation.
- Bounding box calculations.
- Basic geometric transformations.

### Input / Output

- STL reader.
- STL writer.

### Testing

- Initial unit testing framework.
- Basic geometry validation tests.

---

# Versioning Strategy

OGDD follows semantic versioning:

