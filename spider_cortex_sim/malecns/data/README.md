# Bundled MaleCNS retained graph

`retained_subgraph.json` is a compact selection of public MaleCNS v1.0 data.
A fresh checkout can run the real retained graph without downloading the
full connection tables. A graph in `artifacts/malecns/retained_subgraph.json`
still takes precedence, and explicitly requested graph paths remain supported.

The bundled selection contains 80 neurons with soma coordinates and 1891
directed connections, representing 51044 published synapses. It retains the
16 mapped cells and 64 relay cells selected by
`python -m spider_cortex_sim.malecns.fetch --public --intermediates 64`.
Each edge preserves its published `raw_weight`; modeled weights normalize
each target's retained incoming synapse counts. Cell selection, normalization,
sensory stimulation, and action mappings are engineered transformations.
The original neurotransmitter signs and physiological dynamics are not
reconstructed by these weights.

The JSON includes the source URLs, source sizes, SHA-256 hashes, MD5 values,
download verification status, selection method, normalization rule, license,
and citation. Before bundling, all three local source files were rehashed
and matched those recorded values. The JSON is byte-identical to the verified
public-data cache used for this implementation; the large raw downloads are
not bundled.

- Dataset: `male-cns:v1.0`
- Data license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Release: [MaleCNS downloads](https://male-cns.janelia.org/download/)
- Retained JSON SHA-256:
  `9c0dbef528c24f27fcd2b4dc07a34a9d57c87635d866a00aa10a2edd5e7873e1`

Attribution: Berg et al., *Sexual dimorphism in the complete connectome of the
Drosophila male central nervous system*, bioRxiv (2025),
[doi:10.1101/2025.10.09.680999](https://doi.org/10.1101/2025.10.09.680999).
The DN/AN function annotations are from the
[flyconnectome/2025malecns supplemental table](https://github.com/flyconnectome/2025malecns/blob/main/supplemental_data/dnan_cluster_function_20260509.csv),
whose source digest is recorded in the JSON.

The separate fixture at `tests/fixtures/malecns/retained_subgraph.json` retains
its engineered edges for explicit offline tests. It is the last fallback
only if neither a cached nor the bundled public graph is present.
