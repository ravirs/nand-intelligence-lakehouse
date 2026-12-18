# Word-line leakage and tester correlation

## Signature
- Fails ICC_STANDBY or ICC_READ at WS1, or ICC_STANDBY_HOT at FT (bin 3 LEAKAGE).
- Real leakage usually comes with more BAD_BLOCKS and longer TBERS.

## Physics
A resistive path between word lines (residue, particle, thin spacer) draws current and can make blocks unusable.

## Tester correlation check (rule out overkill first)
A tester with an offset or a bad probe card produces leakage fails that are not real.
1. Compare the leakage fail rate by tester. One tester far above the others is suspect.
2. For dies that failed leakage on the suspect tester, check BAD_BLOCKS and TBERS. If they look normal, the fails are likely artefacts.
3. Retest a sample on another tester; real leakage reproduces.
4. Golden-unit correlation and calibration of the suspect tester.
