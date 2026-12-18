# Read disturb

## Signature
- Fails READ_DISTURB_RBER at WS2 (bin 6).
- Little or no WS1 signal.

## Physics
Repeated reads apply a pass voltage to unselected word lines, which slowly programs erased cells in the same block. Susceptibility rises with weak inter-poly or blocking dielectric and with tight cell-to-cell spacing.

## Typical root causes
- Dielectric deposition tool out of target (thickness or composition).
- Word-line spacing variation.

## Investigation steps
1. Commonality of READ_DISTURB_RBER by deposition tool.
2. Correlate with VT_SIGMA and fresh RBER: read disturb usually does not move them.
3. Firmware view: is the read-refresh threshold for this product adequate for the observed disturb rate?
