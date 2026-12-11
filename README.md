# Psych Cross-Domain Discovery 
Psychological Cross-Domain Discovery

## Overview

Psychological Cross-Domain Discovery is a computational research framework that employs natural language processing (NLP) and statistical modeling to investigate similarities, associations, and potential connections between research domains using scientific literature. It is designed to accommodate additional machine learning and graph-based approaches, as well as the analysis of assessment instruments.

Initially developed to investigate solitude and gerotranscendence, the framework can be extended to other psychological constructs and research domains.

## Objectives

- Identify shared concepts across research domains.
- Discover latent topics and shared conceptual structures.
- Investigate domain-specific characteristics and statistical associations.
- Explore semantic and conceptual overlap.
- Investigate contextual relationships and potential cross-domain connections.
- Support reproducible computational cross-domain research.

## Methodology

### PDF Extraction and Preprocessing

- Scientific literature is processed to extract textual content and associated document metadata for subsequent computational analysis.
- Preprocessing includes PDF extraction, text normalization, header and footer filtering, reference section filtering, and text segmentation, depending on the analytical method.

### Cross-Domain Analysis

Cross-domain analysis incorporates complementary computational methods to investigate similarities, differences, and relationships between research domains.

The current implementation includes:

- Shared vocabulary extraction.
- Frequency and article coverage analysis.
- TF-IDF feature representation.
- Bridge-penalized logistic regression.
- Domain-associated feature identification.
- Article-level cross-validation.

Additional analytical methods are being developed and will be incorporated as independent, extensible modules.

## Installation

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Extract text from PDFs:

```bash
python preprocessing/pdf_extractor.py
```

Launch the application:

```bash
streamlit run app.py
```

The Streamlit interface is designed to support research domain selection, document uploads, analytical method selection, and result exploration.

## Development Status

The framework is under active development. Computational methods are being progressively implemented, evaluated, and integrated into a unified cross-domain discovery environment.

## License

See the LICENSE file for licensing information.