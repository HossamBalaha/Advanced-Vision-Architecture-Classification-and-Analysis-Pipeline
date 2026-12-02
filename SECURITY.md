# Security Policy

## Supported Versions

This repository is a research pipeline released under a date-based release convention (see
[CHANGELOG.md](CHANGELOG.md)). Only the latest release receives fixes.

| Version                                       | Supported |
|-----------------------------------------------|-----------|
| Latest release (newest entry in CHANGELOG.md) | Yes       |
| Older releases                                | No        |

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly:

1. Email **h3ossam@gmail.com** (or use the contact information published at
   [https://hossambalaha.github.io/](https://hossambalaha.github.io/)).
2. Do not open a public GitHub Issue for the vulnerability. Give the maintainer time to address it before any
   public disclosure.
3. Include a description of the issue, the affected file or phase script, reproduction steps where possible,
   and your assessment of the impact.

You can expect an acknowledgment of the report. Fixes are released through the normal release process and are
recorded in [CHANGELOG.md](CHANGELOG.md).

## Scope

This project is a research codebase: a set of standalone Python phase scripts that run locally on a machine
the user controls. It is not a deployed web service, does not expose any network interface, and does not
collect, transmit, or store user data remotely. Security considerations are therefore focused on the local
execution environment.

## Security Notes for Users

- **Datasets stay local.** All data (including sensitive or medical images) is read from local directories
  configured in `config.pytorch.yaml`. Nothing is uploaded anywhere by the pipeline. If you process
  sensitive data, you remain responsible for the applicable privacy regulations (for example, HIPAA or GDPR)
  and for de-identifying your data.
- **No secrets are required.** The pipeline requires no API keys, tokens, or passwords. If a fork or a future
  change introduces credentials, keep them in a `.gitignore`d file or an environment variable, never in the
  committed configuration.
- **Checkpoints are data.** Model files (`*.pth`, `*.pt`) can be crafted maliciously like any binary file.
  Load checkpoints only from your own runs or from sources you trust, and treat checkpoint files received
  from third parties with the same caution as any downloaded executable.
- **Pretrained weights and dependencies.** The pipeline downloads public pretrained weights and installs
  third-party libraries. Use official sources (PyPI, GitHub, and `timm`'s published checkpoints), and keep
  your environment updated so known CVEs in dependencies are patched.
- **Untrusted configuration.** Do not run the pipeline with a `config.pytorch.yaml` from an untrusted source
  without reviewing it first: it controls local paths, dataset handling, and the models that run on your
  machine.
