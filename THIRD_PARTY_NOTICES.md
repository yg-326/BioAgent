`know_how_loader.py` is adapted from `biomni/know_how/loader.py` in the user's
BIOMNI reference archive, project https://github.com/snap-stanford/biomni.
The commercial-use marker rules in `bioagent1.py` are reused from BIOMNI A1.
The common instructions and feedback text in `prompts.py` are preserved from
`biomni/agent/a1.py`; resource and context sections are adapted for task-scoped use.
The original Apache-2.0 license is retained in `LICENSE.biomni`.
The three-memory decomposition, trace extraction requirements, lifecycle states,
and importance scoring in `memory*.py` are adapted from the user's modified
BIOMNI memory reference. SQL persistence, Qdrant indexing, BGE adapters,
tenant boundaries, evidence links and asynchronous interfaces are rewritten.
The loader changes include explicit UTF-8 file encoding and consistent stripped
content fields for custom documents. The two reference Markdown documents
`single_cell_annotation.md` and `sgRNA_design_guide.md` are retained unchanged in
`bioagent_knowledge/know_how/`, including their authors, citations and commercial-use
metadata. The API imports these tiny bundled documents when no operator Know-how
directory is provided. The original reference files were not modified.

`bioagent_knowledge/offline_tools.py` contains small, modified adaptations of
`biomni/tool/molecular_biology.py::find_sequence_mutations`,
`biomni/tool/molecular_biology.py::get_oligo_annealing_protocol`, and
`biomni/tool/biochemistry.py::analyze_rna_secondary_structure_features` from that
archive. The aligned comparison now validates lengths, bounds and coordinate
origin; the RNA tool returns descriptive statistics, corrects hairpin counting,
and omits the illustrative energy model. The oligo protocol quantities and
temperature steps are retained; its downstream ligation note now explicitly
asks the user to check phosphorylation requirements.
The new `aligned_sequence_comparison.md` and `rna_structure_features.md` are
BioAgent usage guides derived from those functions and their tool descriptions,
not additional original BIOMNI Know-how documents. They document the adaptations
and limits. These adaptations retain the original Apache-2.0 license in
`LICENSE.biomni`. No original BIOMNI files were changed.
# Bash AST parsing dependency

Earlier Bash admission used bashlex 0.18, distributed under GPL-3.0-or-later.
The current runtime/v3 admission module does not import bashlex. Final image
inventories must still check whether an inherited scientific environment includes
it, and retain the corresponding license and distribution obligations if shipped.
Source: https://github.com/idank/bashlex

# Complete-source distribution

BioAgent project source, including frontend, Agent, execution/security and tests,
uses Apache-2.0 (LICENSE and NOTICE). There are no privately licensed core modules.
Third-party attribution and independent licenses remain in effect.

The two original Know-how documents identify CC BY 4.0 in their own Metadata;
retain those authors, citations and license labels. The 82 collected protocol
texts under bioagent_knowledge/protocols are not redistributed in this repository;
their titles and original SOURCE URLs are recorded in
bioagent_knowledge/protocol_citations.json. Permission to redistribute those
webpage contents is not established solely by BIOMNI's code license, so their
full texts are excluded from source and the Docker build context until their
rights are cleared. No claim of relicensing them to Apache-2.0 is made.

See docs/product/licenses.md for primary-source links and the remaining actual
image/model inventory review, including Redis 7.4, BGE-M3, the Reranker, MySQL,
R, Squid, and Python/Node/scientific dependencies. Weights and historical data
are not bundled in the source snapshot.

