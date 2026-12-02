# Disclaimer

This software is provided for research and educational purposes only. The [LICENSE](LICENSE) is the
authoritative statement of the usage terms; this page explains them in plain language and adds important
domain-specific warnings.

## 1. Research Software, No Warranty

This pipeline is academic research software provided "as is", without warranty of any kind, express or
implied. While the phases are written to be robust and the results are validated where feasible, correctness
of every output on every dataset, hardware, and library combination is not guaranteed. You are solely
responsible for verifying any result before relying on it, and for the conclusions you draw from it.

## 2. Not a Medical Device

Parts of this pipeline are designed for and tested on histopathology and biomedical image datasets. It is a
research tool only. It is **not** a medical device, is not certified or approved by any regulatory body (for
example, the FDA or the EMA), and must **not** be used for clinical diagnosis, treatment planning, patient
care, or any other medical decision-making. Any medical use requires the applicable regulatory approval and
clinical validation.

## 3. Statistical Results Are Estimates

The pipeline reports metrics, confidence intervals, bootstrap tests, significance assessments, and
uncertainty decompositions. These are statistical estimates conditioned on the dataset, the seeds, and the
configuration used; a statistically significant or well-calibrated-looking result is not a proof of
scientific validity. Do not treat any reported number as a definitive benchmark without independent
verification.

## 4. Data Privacy

The pipeline processes only the local datasets you configure in `config.pytorch.yaml`; no data leaves your
machine. If your datasets contain human, medical, or otherwise sensitive data, you are responsible for the
lawful basis of processing, de-identification, and compliance with applicable privacy regulations (for
example, HIPAA or GDPR), including any obligations tied to your institutional review board or data use
agreements.

## 5. AI-Generated Code and Assistance

Parts of this codebase, its documentation, and its analyses may have been drafted or refined with the
assistance of AI tools. Such assistance is reviewed by the author, but automated tooling can introduce
subtle errors that survive review. Treat the code with the same professional skepticism you would apply to
any other research code, and validate it independently before use in publications or production.

## 6. Third-Party Components and Pretrained Weights

The pipeline depends on third-party libraries and optionally downloads pretrained model weights, each
governed by its own upstream license and terms (see [ATTRIBUTION.md](ATTRIBUTION.md)). The author is not
affiliated with, endorsed by, or responsible for those components. You are responsible for complying with
their licenses and for verifying that the pretrained weights and the datasets you use permit your intended
application.

## 7. External Links

The README and other documents link to external resources (videos, articles, datasets, and package
repositories) for educational convenience. The author does not control those resources and is not
responsible for their content, availability, or their own terms of use.

## 8. Limitation of Liability

To the maximum extent permitted by applicable law, the author shall not be liable for any claim or damages
arising from the use, misuse, inability to use, or consequences of using this software, including any
direct, indirect, incidental, or consequential damages. See the [LICENSE](LICENSE) for the full limitation
of liability.

## 9. Contact

Questions, corrections, and permission inquiries: **h3ossam@gmail.com** or the contact information
published at [https://hossambalaha.github.io/](https://hossambalaha.github.io/).
