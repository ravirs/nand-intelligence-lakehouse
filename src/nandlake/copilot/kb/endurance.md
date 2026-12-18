# Endurance (program/erase wear-out)

## Signature
- Fails ENDURANCE_RBER at final test after program/erase cycling (bin 7).
- Passes wafer sort. Failures cluster by lot rather than by wafer position.

## Physics
Each program/erase cycle creates traps in the tunnel oxide. A poor anneal leaves more precursor defects, so the bit error rate climbs faster with cycles.

## Typical root causes
- Anneal temperature or time excursion on a lot.
- Hydrogen or nitrogen content out of target in the oxide.

## Investigation steps
1. Rank lots by FT endurance fail rate; look for a few lots far above the rest.
2. Pull the anneal furnace log for those lots.
3. Extended cycling on retained samples to confirm the wear-out slope.
