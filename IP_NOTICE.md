# Intellectual Property & Ideas Protection Notice

**Project:** Advanced Vision Architecture Classification and Analysis Pipeline — the
PyTorch research pipeline for image classification and analysis **Author & rights holder:** Hossam Magdy Balaha
(h3ossam@gmail.com)
**Effective:** 2026 (applies to every release, tag and distribution from the first commit
forward)

---

## 1. Plain-language summary

The pipeline is **open for research, not open invention**.

The **source code** is published for academic, scientific, research, educational, and
other non-commercial use under the [LICENSE](./LICENSE) — you may read it, run it, learn
from it, fork it privately, and share proper attribution.

The **ideas** behind it — the concepts, the phase-based architecture, the evaluation
methodology, the workflows, naming and design language summarized in §4 — are **not**
licensed. They remain the exclusive intellectual property of the author. Openness of
the implementation is a donation of *access*, not a donation of *authorship*, and it is
never a waiver of the authorship itself.

Stated plainly, because it is the most misunderstood point about this repository: **the
pipeline is open for research; the ideas are not open merchandise.** Reading this code
grants understanding, not a license to re-express the same inventions in another
codebase, another product, or another paper. Creativity is investment — the author
invested years of design decisions into these ideas, and this notice reserves that
investment the same way a closed codebase would, while still letting everyone study,
teach with, and build on top of the open implementation *for non-commercial purposes*.

If you want to use any of this commercially — in a product, a service, a paper's claimed
contribution, or a derivative work — you need separate written permission first (§8).

---

## 2. The two layers, precisely

| Layer                                    | What it is                                                                                  | Status                                                                         |
|------------------------------------------|---------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| **The implementation**                   | Source code, configuration templates, documentation as shipped in this repository           | Open for academic and non-commercial use, with attribution                     |
| **The ideas & expression of authorship** | The concepts, architectures, evaluation methodology, workflows and trade dress listed in §4 | **All rights reserved.** Not licensed by the code license, and deliberately so |

A code license answers one question only: *what may you do with the bytes?* It does not —
and cannot — transfer the inventive substance those bytes embody. This notice states that
boundary explicitly so no reader can mistake the first layer for the second.

---

## 3. No patent license — express reservation

Nothing in this repository, its documentation, its README, its comments, its commit
history, or any communication around it shall be construed as a license, assignment,
covenant, or implied waiver of any **patent, utility model, or design right** owned,
controlled, or licensable by the author.

**All such rights are expressly reserved.** If you implement, or are thinking of
implementing, any of the mechanisms described in this repository inside another product,
and you have not obtained a separate written license or a signed NDA before your
disclosure, you are doing so without the author's permission — regardless of what the
code license says about the code.

The author is under no obligation to file, publish, list, or enumerate any patent
application in order for this reservation to be meaningful and enforceable to the
fullest extent the applicable law allows.

---

## 4. What is reserved (the protected ideas, non-exhaustive)

The list below is **illustrative, not exhaustive** — it is included so the scope of the
reservation is legible, not so it can be lawyered around. Reserved **ideas and design
decisions** include, among others (and the list is **not limited to** these):

1. **The phase-based evaluation architecture** — the numbered, self-contained
   phase-script design (one phase, one script, no shared package), the artifact-chaining
   model in which every later phase resolves its inputs from `RawResults.csv` and the
   experiment artifacts, and the single-configuration-source contract (`config.pytorch.yaml` through the one optional
   `--config` flag).
2. **The multi-phase analysis methodology** — the specific combination, arrangement, and
   sequencing of the evaluation suite: the training grid, integrated XAI, calibration
   analysis, robustness perturbation sampling, representation analysis, cross-experiment
   statistics, threshold optimization, misclassification stability, ablation
   decomposition, uncertainty decomposition, dataset cartography, selective prediction,
   ordinal agreement, and the accuracy-efficiency Pareto analysis, as conceived, named,
   and arranged here.
3. **The alternative studies** — the model-zoo individual-experiment study and the
   top-K fusion study with its six probability-level fusion mechanisms (soft/hard voting,
   geometric mean, rank-Borda, stacking, and SE-attention gating), as designed here.
4. **Trade dress & identity** — the pipeline's name, the phase naming convention, the
   documentation voice, the project site's look-and-feel, and the overall presentation
   of the analysis suite.
5. **The written record** — this documentation, the README, the guides, the CHANGELOG
   narrative, and the figures, as authored works.

Reproducing, imitating, or re-deriving any of the above into a competing or commercial
product — even with the code rewritten — is outside the license. Clean-room
re-implementation does **not** launder the idea: the reservation follows the concept,
not the bytes.

---

## 5. Trademark & branding

The pipeline's name, the phase naming scheme, the project site design, and the release
identity are marks of the author. You may reference them for identification, review,
teaching and citation. You may **not**:

- use them in a product, service, domain, package name, store listing, or repository
  name of your own;
- distribute modified builds under the same name or marks;
- imply endorsement, partnership, or certification by the author.

Forks that remain genuinely private, educational and non-commercial may keep the
attribution; anything that ships to others must be renamed and must state prominently
that it is an unofficial derivative.

---

## 6. What you *may* do (good faith, no permission needed)

- **Read, run, and learn** — study the architecture, run the phases on your own datasets
  and coursework.
- **Teach with it** — use it in lectures, tutorials and papers as the subject, with
  citation and a link.
- **Report and fix** — file issues and submit patches under
  [CONTRIBUTING.md](./CONTRIBUTING.md) (see §7 for the IP terms of contributions).
- **Quote it** — reproduce limited excerpts in reviews, academic works and technical
  writing, with attribution.
- **Cite it** — use the machine-readable [CITATION.cff](./CITATION.cff) entry in your
  publications that build on the pipeline's methods.

## 7. What you may *not* do without written permission

- **Commercial use** of the pipeline, its code, or any reserved idea — including paid
  hosting, paid courses built on it, bundled distribution, or use inside a commercial
  product or service.
- **Building a competing product** — including services or "inspired-by" offerings
  whose value derives from the reserved ideas in §4, whether hand-written or
  code-generated.
- **Training commercial models on this repository** — the repository may be read by
  humans for learning; it may not be used as corpus, distillation source, or evaluation
  asset to train, tune, or benchmark a product (or a model behind a product) that
  competes with, or replicates the ideas of, this pipeline. Research benchmarking of *this project itself*, with
  citation, is fine.
- **Removing or obscuring** this notice, the LICENSE terms, or the attribution
  requirements when redistributing anything derived from the repository.

## 8. Contributions

Pull requests are welcome. By submitting one you grant the author a perpetual, worldwide,
non-exclusive, royalty-free right to use, modify, and redistribute your contribution **as
part of the pipeline under its license terms** — but you **retain** your own copyright in
it, and you assert it is yours to give. The author's reserved rights (§3–§5) are **not**
transferred, diluted, or waived by accepting contributions, and the merged work as a
whole remains under this notice.

## 9. Enforcement, fairness, and prior art

- This notice asserts what IP law actually gives: **copyright, trade secrets, and
  trademark/trade dress** — and it *reserves* patent rights rather than grants them. It
  is a boundary, not a weapon.
- The author respects genuine independent invention and established prior art: if you
  built the same idea independently and can show it, say so and we will talk.
- Mistakes get a conversation first (h3ossam@gmail.com); deliberate commercial
  strip-mining gets the full weight of the above.

## 10. Licensing & contact

For commercial licenses, partnerships, permissions, NDAs, or anything the LICENSE and
this notice do not clearly answer:

**Hossam Magdy Balaha — h3ossam@gmail.com**

---

*This notice is part of the project's legal documentation and travels with every copy of
the repository. Where this notice and the LICENSE appear to conflict, the reading is: the
license governs the code; this notice governs everything the license was never meant to
give away.*
