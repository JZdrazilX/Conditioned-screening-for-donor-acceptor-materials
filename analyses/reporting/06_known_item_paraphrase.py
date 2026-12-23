"""Known-item retrieval, paraphrased questions written with an AI assistant (Claude, Anthropic) after reading a random passage of the chunk (seed 123; author lists, acknowledgements and reference lists skipped)."""
from retr import *; import csv
Q = {6: "How are molecules with different numbers of atoms turned into vectors of equal length by computing statistics of the node features?",
55: "What band and Fermi level alignment is needed between oxidation and reduction semiconductors in a step-scheme heterojunction?",
142: "Why do very long excited-state lifetimes allow photocatalytic reactions that are still uphill after light absorption?",
190: "How does biphenyl act as a co-oxidant with dicyanoanthracene to make alpha-oxy radicals from silyl ethers that add to electron-poor alkenes?",
161: "Does the emission colour of carbon nanocolloids depend on particle size, and at what degree of carbonization?",
71: "How does combining pyrene aggregates with other nanomaterials change fluorescence, plasmon effects and Raman enhancement?",
309: "What is the apparent quantum efficiency of the perylene tetracarboxylic acid nanosheets at different wavelengths and does it follow the surface photovoltage?",
180: "Table of ground and excited state redox potentials and triplet energies of common organic photoredox catalysts",
281: "How do charge recombination and electron transfer times change with graphene quantum dot size in hybrids with molybdenum disulfide?",
292: "Comparison of stacked dimers of linear acenes with their saturated perhydro analogues as the number of rings grows",
321: "Using linear free energy relationships to estimate reaction barriers from thermodynamics on catalyst surfaces",
270: "Overview of how size, shape and heteroatoms tune electronic transitions of nanographenes, and outline of the review sections",
187: "Photochemical generation of azomethine ylides from silyl amines with dicyanoanthracene and their cycloaddition to alkenes",
148: "Why is endergonic photoinduced electron transfer productive when back electron transfer lies in the Marcus inverted region?",
122: "Excited states of the stacked pair of tetraaminopyrene and dicyanopyrene and the effect of dichloromethane solvent",
121: "Which stacking preference between like and unlike monomers leaves the oxidizing or reducing site on the surface of a four-molecule stack?",
188: "Light-driven polyene cyclization in water with a surfactant giving polycyclic terpenoid skeletons",
120: "How do fluorine and other substituents shift the frontier orbital energies of pyrene?",
34: "Transient absorption signals of protonated excited phenazine and their dependence on pH",
166: "Detection of dark triplet states in carbon nanodots by time-resolved EPR",
25: "Why should photocatalysis papers report apparent quantum efficiency instead of only the hydrogen production rate?",
44: "Effect of synthesis temperature on the band gap, absorption and thermal stability of graphitic carbon nitride",
217: "Making butyrolactams and pyrrolidines by polar radical crossover cycloaddition with acridinium photocatalyst",
248: "Reduction of aryl halides to aryl radicals by a strongly reducing excited organic photocatalyst and trapping by cyclization",
32: "How much more dispersible is phenazine when it is embedded in a polycitric acid matrix, and is the dispersion stable over months?",
31: "Thermal stability and sublimation of phenazine under nitrogen and oxygen during carbon dot synthesis"}
r = retriever(); rows = []
for i, q in Q.items(): rows.append(dict(chunk=short(r.rows[i].chunk_id), query=q, **ranks(r, q, i)))
K = ("bm25", "dense", "hybrid_8_8", "hybrid_10_10"); S2 = [dict(method=k, **summary(rows, k)) for k in K]; [print(s) for s in S2]
for x in rows: x.update({k: ("not found" if x[k] == 10**6 else x[k]) for k in K})
for n, d in (("06_known_item_paraphrase_queries.csv", rows), ("06_known_item_paraphrase.csv", S2)):
    with open(OUT / n, "w", newline="") as f: w = csv.DictWriter(f, d[0]); w.writeheader(); w.writerows(d)
