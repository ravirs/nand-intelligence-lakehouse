# Data retention failure (charge loss)

## Signature
- Fails RETENTION_RBER at the post-bake wafer sort (WS2, bin 6 RETENTION_DISTURB).
- Often passes every WS1 test; VT_SIGMA may sit slightly high because the threshold-voltage distribution is wider.
- Spatial pattern: concentrated at the wafer edge when the cause is an etch or oxidation non-uniformity.

## Physics
Electrons stored in the charge-trap or floating gate leak through a thinned or damaged tunnel oxide. A high-temperature bake accelerates the loss (Arrhenius), so a bake followed by a read exposes weak cells in hours instead of years.

## Typical root causes
- Plasma etch chamber drift that damages the tunnel oxide near the wafer edge.
- Tunnel oxide thickness out of target at the edge.
- Contamination introduced at oxidation.

## Investigation steps
1. Compare RETENTION_RBER fail rate by etch chamber and by oxidation tool (commonality).
2. Plot fail rate against die radius. Edge-weighted loss points to a chamber uniformity problem.
3. Check whether marginal dies (just inside the limit) shipped from the suspect chamber; they carry the highest field risk.
4. Physical FA: cross-section of the tunnel oxide (TEM) on failing and passing dies from the same wafer.

## Containment
Tighten the WS2 retention limit or add a second bake for lots from the suspect chamber; hold shipped units from those lots for extra screening.
