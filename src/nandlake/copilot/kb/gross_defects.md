# Gross defects and wafer spatial signatures

## Signature
- CONT_OPEN_SHORT failures (bin 2), often with high ICC_READ and BAD_BLOCKS.
- The wafer map shows a spatial pattern. Names follow WM-811K: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch.

## Pattern to likely cause
- Scratch: wafer handling or CMP scratch. Check the handling robot and CMP pad.
- Center: deposition or CMP centre non-uniformity, chuck contamination.
- Donut: CMP or spin process ring effect.
- Edge-Ring / Edge-Loc: edge bead, clamp ring, or edge-exclusion problems.
- Loc: local contamination, a particle burst from one chamber.
- Random: background particle level; check cleanroom and chamber particle counts.
- Near-full: gross process failure; stop the line and review the whole lot.

## Investigation steps
1. Classify the wafer map.
2. Pull inspection images of failing dies and search for similar past defects.
3. Match the defect type (particle, scratch, bridge, missing pattern, stain) to the tool that adds it.
