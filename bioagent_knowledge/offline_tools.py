"""Small offline adaptations of BIOMNI tools (Apache-2.0; see LICENSE.biomni).

Sources: biomni/tool/molecular_biology.py and biochemistry.py in the supplied
archive. Changes: typed/bounded inputs, aligned-length checks, correct hairpin
counting, structured RNA statistics, and removal of illustrative energy estimates.
Each function is self-contained so its persisted source works in another worker.
Importing this file starts no service and requires only the standard library.
"""

from __future__ import annotations


def find_sequence_mutations(
    query_sequence: str, reference_sequence: str, query_start: int = 1,
) -> dict:
    """Compare two already-aligned DNA/RNA/protein strings (at most 10000 columns).

    Report substitutions as reference-symbol / 1-based alignment-column / query-symbol.
    Whitespace and case are normalized. Gapped columns are counted and skipped;
    this is not an aligner, variant caller, genomic coordinate mapper or indel caller.
    query_start is the 1-based label of the first alignment column.
    """
    if max(len(query_sequence), len(reference_sequence)) > 20000:
        raise ValueError("Raw sequences exceed the local input limit")
    query = "".join(query_sequence.split()).upper()
    reference = "".join(reference_sequence.split()).upper()
    if not query or len(query) != len(reference) or len(query) > 10000:
        raise ValueError("Provide equal-length, nonempty aligned sequences of at most 10000 columns")
    if any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ-*" for char in query + reference):
        raise ValueError("Sequences may contain ASCII letters, alignment gaps (-), and protein stops (*)")
    if isinstance(query_start, bool) or not isinstance(query_start, int) or query_start < 1:
        raise ValueError("query_start must be a positive integer")
    mutations, skipped = [], 0
    for index, (query_aa, ref_aa) in enumerate(zip(query, reference, strict=True)):
        if "-" in (query_aa, ref_aa):
            skipped += 1
        elif query_aa != ref_aa:
            mutations.append(f"{ref_aa}{query_start + index}{query_aa}")
    return {"success": True, "mutations": mutations, "alignment_columns": len(query),
            "skipped_gap_columns": skipped, "coordinate_system": "1-based alignment columns",
            "explanation": "Substitutions only; inputs must already be aligned. Gaps are not called as indels."}


def analyze_rna_secondary_structure_features(dot_bracket_structure: str, sequence: str | None = None) -> dict:
    """Count base pairs, stems and hairpins in a supplied nested dot-bracket RNA structure.

    Accept at most 2000 symbols using dots and matching (), [] or {} brackets.
    An optional A/C/G/U/N RNA sequence must have the same length. This analyzes
    a provided structure; it does not predict folding, pseudoknots or free energy.
    All output positions are 0-based. No energy estimate is reported.
    """
    structure = dot_bracket_structure.strip()
    if not 1 <= len(structure) <= 2000 or any(char not in "().[]{}" for char in structure):
        raise ValueError("Provide 1 to 2000 dot-bracket symbols without internal whitespace")
    if sequence is not None:
        if len(sequence) > 4000:
            raise ValueError("RNA sequence exceeds the local input limit")
        sequence = "".join(sequence.split()).upper()
        if len(sequence) != len(structure) or any(char not in "ACGUN" for char in sequence):
            raise ValueError("Provide a same-length RNA sequence using A/C/G/U/N")
    stack, pairs = [], []
    matching = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(structure):
        if char in "([{":
            stack.append((index, char))
        elif char in matching:
            if not stack or stack[-1][1] != matching[char]:
                raise ValueError("Brackets must be balanced and nested; pseudoknots are not supported")
            start, _ = stack.pop()
            pairs.append((start, index))
    if stack:
        raise ValueError("Brackets must be balanced and nested")
    pairs.sort()
    pair_set = set(pairs)
    stems = []
    for start, end in pairs:
        if (start - 1, end + 1) in pair_set:
            continue
        size = 1
        while (start + size, end - size) in pair_set:
            size += 1
        stems.append({"outer_pair": [start, end], "base_pairs": size})
    hairpins = [{"closing_pair": [start, end], "unpaired_bases": end - start - 1}
                for start, end in pairs if end > start + 1
                and all(char == "." for char in structure[start + 1:end])]
    paired = 2 * len(pairs)
    return {"length": len(structure), "total_base_pairs": len(pairs), "paired_bases": paired,
            "unpaired_bases": len(structure) - paired, "paired_fraction": paired / len(structure),
            "stem_count": len(stems), "longest_stem": max((item["base_pairs"] for item in stems), default=0),
            "stems": stems, "hairpin_count": len(hairpins), "hairpins": hairpins,
            "coordinate_system": "0-based", "energy_estimated": False,
            "limitations": "Provided nested structure only; no folding prediction, pseudoknots or thermodynamic inference."}


def get_oligo_annealing_protocol() -> dict:
    """Read BIOMNI's standard unphosphorylated oligonucleotide annealing protocol.

    This returns reference instructions only. It performs no experiment and does
    not determine whether a particular oligo pair or downstream ligation is suitable.
    """
    return {
        "title": "Oligo Annealing Protocol",
        "description": "Standard protocol for annealing complementary oligonucleotides",
        "steps": [
            {"step_number": 1, "title": "Prepare annealing reaction",
             "description": "Mix the following components in a PCR tube:",
             "components": [
                 {"name": "Forward oligo (100 μM)", "volume": "1 μl"},
                 {"name": "Reverse oligo (100 μM)", "volume": "1 μl"},
                 {"name": "Nuclease-free water", "volume": "8 μl"}], "total_volume": "10 μl"},
            {"step_number": 2, "title": "Anneal in thermocycler",
             "description": "Run the following program on a thermocycler:",
             "program": [
                 {"temperature": "95°C", "time": "5 minutes", "description": "Initial denaturation"},
                 {"temperature": "Ramp down to 25°C", "rate": "5°C/minute",
                  "description": "Slow cooling for proper annealing"}]},
            {"step_number": 3, "title": "Dilute annealed oligos",
             "description": "Dilute the annealed oligos 1:200 in nuclease-free water",
             "details": "Add 1 μl of annealed oligos to 199 μl of nuclease-free water"}],
        "notes": ["Store annealed and diluted oligos at -20°C for long-term storage",
                  "Confirm whether downstream ligation requires 5′ phosphorylation; this annealing protocol does not include it"],
    }


TOOL_FUNCTIONS = (find_sequence_mutations, analyze_rna_secondary_structure_features, get_oligo_annealing_protocol)


def create_mcp():
    """Optional real MCP transport for the same functions; do not bind it to an LLM."""
    from fastmcp import FastMCP

    service = FastMCP("BIOMNI offline biology", list_page_size=1)
    annotations = {"readOnlyHint": True, "destructiveHint": False,
                   "idempotentHint": True, "openWorldHint": False}
    for function in TOOL_FUNCTIONS:
        service.tool(function, annotations=annotations)
    return service


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optional offline biology MCP; no network requests or downloads")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if args.transport == "http":
        create_mcp().run(transport="streamable-http", host="127.0.0.1", port=args.port, path="/mcp")
    else:
        create_mcp().run(transport="stdio")
